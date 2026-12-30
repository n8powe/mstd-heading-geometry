#!/usr/bin/env python3
"""Movie-driven, one-scale port of the authors' released Simoncelli-Heeger model.

The original MATLAB sources and default filter/population arrays are preserved in
vendor/simoncelli_heeger_1998. This implements their default v1complex/mtpattern
path, not a Gabor substitute or a model that receives ground-truth optic flow.
Arrays use [y, x, time, channel]; motion directions are right=0, up=pi/2.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import factorial
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import svd
from scipy.ndimage import correlate1d, gaussian_filter
from scipy.spatial.transform import Rotation

REFERENCE = Path(__file__).resolve().parent / "vendor/simoncelli_heeger_1998/MTmodel"


def valid_correlation(array, weights, axis):
    """Match validCorrDn3: correlation, not convolution, without padded edges."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or len(weights) % 2 != 1:
        raise ValueError("Expected an odd-length one-dimensional filter")
    radius = len(weights) // 2
    if array.shape[axis] < len(weights):
        raise ValueError("Movie too small for the reference model's valid filtering")
    out = correlate1d(array, weights, axis=axis, mode="constant", cval=0)
    slices = [slice(None)] * out.ndim
    slices[axis] = slice(radius, -radius) if radius else slice(None)
    return out[tuple(slices)]


def gaussian_kernel(sigma):
    radius = int(np.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1)
    kernel = np.exp(-x*x/(2*sigma*sigma))
    return kernel / kernel.sum()


def spatial_pool(array, sigma):
    kernel = gaussian_kernel(sigma)
    return valid_correlation(valid_correlation(array, kernel, 1), kernel, 0)


def mix_channels(array, weights):
    return np.einsum("...i,ji->...j", array, weights, optimize=False)


def orders(degree):
    return [(degree-t-x, x, t) for t in range(degree+1) for x in range(degree-t+1)]


def steering_weights(directions, degree):
    directions = np.asarray(directions, dtype=float).reshape(-1, 2)
    az, ratio = directions.T
    vectors = np.column_stack([np.sin(az), np.cos(az), ratio])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.array([factorial(degree) / (factorial(y)*factorial(x)*factorial(t))
                     * vectors[:, 0]**y * vectors[:, 1]**x * vectors[:, 2]**t
                     for y, x, t in orders(degree)]).T


def mt_components(velocity):
    """Port shMtV1Components: four V1 orientations on a constant-velocity plane."""
    angle, speed = velocity
    vy, vx = speed*np.sin(angle), speed*np.cos(angle)
    if speed*speed > 10*np.finfo(float).eps:
        d1 = np.array([-vy, -vx, speed*speed])
        d2 = np.array([-vx, vy, 0.])
        d1 /= np.linalg.norm(d1)
        d2 /= np.linalg.norm(d2)
    else:
        d1, d2 = np.array([1., 0., 0.]), np.array([0., 1., 0.])
    angles = np.arange(4)*np.pi/4
    vectors = np.cos(angles[:, None])*d1 + np.sin(angles[:, None])*d2
    az = (np.arctan2(vectors[:, 0], vectors[:, 1]) + np.pi) % (2*np.pi)
    ratio = vectors[:, 2] / np.linalg.norm(vectors[:, :2], axis=1)
    return np.column_stack([az, ratio])


def drifting_grating(shape, direction=0., speed=1., contrast=1., phase=0., sf=None):
    """Luminance in [0,1]; direction in radians, speed in pixels per frame."""
    h, w, frames = shape
    y, x, time = np.meshgrid(np.arange(h)-h//2, np.arange(w)-w//2,
                              np.arange(frames), indexing="ij")
    if sf is None:
        sf = .2173 / np.sqrt(1+speed*speed)
    phase_array = 2*np.pi*(sf*(x*np.cos(direction)-y*np.sin(direction))-sf*speed*time+phase)
    return .5 + .5*contrast*np.cos(phase_array)


class SimoncelliHeegerMovieMT:
    """The released default one-scale V1-complex to MT-pattern processing path.

    Default normalization weights are all ones in the authors' code, despite the
    setting's 'tuned' name. Both normalizations are local in position and time;
    they are NOT the extra global MT-vector L2 normalization used before NMF.
    """

    def __init__(self):
        parameters = loadmat(REFERENCE / "pars/defaultParameters.mat")
        self.spatial_filters = parameters["v1SpatialFilters"].astype(float)
        self.temporal_filters = parameters["v1TemporalFilters"].astype(float)
        self.v1_directions = parameters["v1PopulationDirections"].astype(float)
        self.mt_velocities = parameters["mtPopulationVelocities"].astype(float)
        self.linear_weights = steering_weights(self.v1_directions, 3)
        square_weights = steering_weights(self.v1_directions, 6)
        u, singular, vh = svd(square_weights, full_matrices=False)
        keep = singular > max(square_weights.shape)*np.finfo(float).eps*singular[0]
        self.square_weights_inverse = np.einsum("ki,k,jk->ij", vh[keep], 1/singular[keep], u[:, keep])
        weights = np.array([np.sum(mix_channels(steering_weights(mt_components(v), 6),
                                               self.square_weights_inverse.T), axis=0)
                            for v in self.mt_velocities])
        self.mt_weights = weights - weights.mean(axis=1, keepdims=True)
        self.v1_c50 = self.mt_c50 = .1
        self.mt_baseline = .1
        self.scale = dict(linear=1., square=1., blur=1., norm_pool=1.,
                          v1_numerator=1., v1_denominator=1., mt_linear=1.,
                          mt_half=1., mt_numerator=1., mt_denominator=1., alpha=0.)
        self._calibrate()

    def separable_responses(self, movie):
        result = []
        for y_order, x_order, t_order in orders(3):
            r = valid_correlation(movie, self.temporal_filters[::-1, t_order], 2)
            r = valid_correlation(r, self.spatial_filters[::-1, y_order], 0)
            r = valid_correlation(r, self.spatial_filters[:, x_order], 1)
            result.append(r)
        return np.stack(result, axis=-1)

    def _v1(self, movie):
        linear = mix_channels(self.separable_responses(movie), self.linear_weights) * self.scale["linear"]
        square = linear**2 * self.scale["square"]
        energy = spatial_pool(square, 1.6) * self.scale["blur"]
        denominator = energy.sum(axis=-1, keepdims=True) * self.scale["norm_pool"]
        complex_response = self.scale["v1_numerator"] * energy / (
            self.scale["v1_denominator"] * denominator + self.v1_c50**2)
        return dict(v1_linear=linear, v1_energy=energy, v1_complex=complex_response)

    def _mt_linear(self, v1):
        return mix_channels(v1, self.mt_weights) * self.scale["mt_linear"]

    def transform(self, movie, return_stages=False):
        movie = np.asarray(movie, dtype=float)
        if movie.ndim != 3 or min(movie.shape[:2]) < 37 or movie.shape[2] < 9:
            raise ValueError("Expected a [y,x,time] luminance movie, at least 37x37x9")
        if not np.isfinite(movie).all() or movie.min() < 0 or movie.max() > 1:
            raise ValueError("Movie luminance must be finite and in [0,1]")
        stages = self._v1(movie)
        pooled = spatial_pool(self._mt_linear(stages["v1_complex"]), 3.)
        threshold = np.maximum(pooled+self.scale["alpha"], 0)**2 * self.scale["mt_half"]
        response = self.scale["mt_numerator"] * threshold / (
            self.scale["mt_denominator"] * threshold.sum(axis=-1, keepdims=True) + self.mt_c50**2)
        if return_stages:
            stages.update(mt_linear_pooled=pooled, mt_half_squared=threshold, mt_pattern=response)
            return stages
        return response

    @staticmethod
    def center(array):
        return array[array.shape[0]//2, array.shape[1]//2]

    def _calibrate(self):
        # shParsScaleFactors additionally maps mkSin's [0,1] movie through (s+1)/2.
        movie = (drifting_grating((37, 37, 39)) + 1)/2
        reference = np.array([[0., 1.]])
        interpolation = mix_channels(steering_weights(reference, 6), self.square_weights_inverse.T)
        separable = self.separable_responses(movie)
        ref_linear = mix_channels(separable, steering_weights(reference, 3))
        self.scale["linear"] = 1/float(self.center(ref_linear).max())
        linear = mix_channels(separable, self.linear_weights) * self.scale["linear"]
        square = linear**2
        self.scale["square"] = 1/float(mix_channels(self.center(square), interpolation).mean())
        energy = spatial_pool(square*self.scale["square"], 1.6)
        self.scale["blur"] = 1/float(mix_channels(self.center(energy), interpolation).mean())
        energy *= self.scale["blur"]
        self.scale["norm_pool"] = 1/float(self.center(energy).sum(axis=-1).mean())
        self.scale["v1_denominator"] = 1-2*self.v1_c50**2
        self.scale["v1_numerator"] = 1-self.v1_c50**2
        v1 = self.scale["v1_numerator"]*energy / (
            self.scale["v1_denominator"]*energy.sum(axis=-1, keepdims=True)*self.scale["norm_pool"]
            + self.v1_c50**2)
        mt_linear = self._mt_linear(v1)
        self.scale["mt_linear"] = 1/float(self.center(mt_linear)[..., 1].mean())
        population = self.center(self._mt_linear(v1)).mean(axis=0)
        rho = np.linspace(.0001, 10, 10000)
        b, c = self.mt_baseline, self.mt_c50
        count = len(self.mt_velocities)
        total = np.maximum(population[None, :]+rho[:, None], 0.)**2
        total = total.sum(axis=1)
        m = b*rho**-2*c*c*(-total+count*rho**2) / (count*b*(1+rho)**2-total)
        n = rho**-2*c*c*(rho**2-b*(1+rho)**2) / (count*b*(1+rho)**2-total)
        v1_half_contrast = (1-self.v1_c50**2)*c*c / (
            (1-2*self.v1_c50**2)*c*c+self.v1_c50**2)
        total_half = np.maximum(population[None, :]*v1_half_contrast+rho[:, None], 0.)**2
        predicted = m*(v1_half_contrast+rho)**2/(n*total_half.sum(axis=1)+c*c)
        error = np.abs((1-b)/2+b-predicted)
        local = np.flatnonzero((error[1:-1] < error[:-2]) & (error[1:-1] < error[2:])
                               & (error[1:-1] < .01)) + 1
        if not len(local):
            raise ValueError("Reference-model contrast calibration failed")
        index = local[0]
        if m[index] <= 0 or n[index] <= 0:
            raise ValueError("Reference-model normalization scales are not positive")
        alpha = float(rho[index])
        half_scale = 1/(1+alpha)**2
        self.scale.update(alpha=alpha, mt_half=half_scale,
                          mt_numerator=float(m[index]/half_scale),
                          mt_denominator=float(n[index]/half_scale))
        self.calibration = dict(reference_movie_range=[float(movie.min()), float(movie.max())],
                                contrast_target_error=float(error[index]),
                                mt_population_on_reference_grating=population.tolist(),
                                scale_factors=self.scale.copy())


@dataclass(frozen=True)
class MovieConfig:
    size: int = 51
    frames: int = 24
    fps: float = 60.
    fov_deg: float = 90.
    n_dots: int = 6000
    dot_sigma_px: float = .65
    near_clip: float = .25
    depths: tuple = (2., 4., 8., 16., 32.)


def heading_vector(azimuth_deg, elevation_deg):
    az, el = np.deg2rad([azimuth_deg, elevation_deg])
    return np.array([np.cos(el)*np.cos(az), np.sin(el), np.cos(el)*np.sin(az)])


def world_points(config, seed):
    rng = np.random.default_rng(seed)
    z = rng.choice(config.depths, config.n_dots)
    tangent = np.tan(np.deg2rad(config.fov_deg/2))
    # Overscan supplies points that enter the view, without retinal edge wrapping.
    points = np.column_stack([rng.uniform(-3*tangent, 3*tangent, config.n_dots)*z,
                              rng.uniform(-3*tangent, 3*tangent, config.n_dots)*z, z])
    return points, rng.choice([-1., 1.], config.n_dots)


def project_points(points, time, azimuth_deg, elevation_deg, speed, rotation, config):
    translation = heading_vector(azimuth_deg, elevation_deg)*speed*time
    camera = np.einsum("ni,ij->nj", points-translation,
                       Rotation.from_rotvec(np.asarray(rotation)*time).as_matrix(), optimize=False)
    focal = (config.size-1)/(2*np.tan(np.deg2rad(config.fov_deg/2)))
    good = camera[:, 2] > config.near_clip
    xy = np.full((len(points), 2), np.nan)
    xy[good, 0] = focal*camera[good, 0]/camera[good, 2]+(config.size-1)/2
    xy[good, 1] = (config.size-1)/2-focal*camera[good, 1]/camera[good, 2]
    return xy, good


def self_motion_movie(azimuth_deg, elevation_deg, speed=4., rotation=(0., 0., 0.),
                      seed=0, config=MovieConfig()):
    """Project a fixed signed-dot 3D scene through a moving perspective camera.

    Input to the front end is luminance only. No analytic velocity, heading or
    depth labels are passed to V1/MT. Screen dots have fixed angular size.
    """
    if config.fov_deg <= 0 or config.fov_deg >= 180 or config.fps <= 0:
        raise ValueError("Need 0 < field of view < 180 and positive frame rate")
    points, signs = world_points(config, seed)
    movie = np.empty((config.size, config.size, config.frames))
    peak = 2*np.pi*config.dot_sigma_px**2
    for frame in range(config.frames):
        xy, visible = project_points(points, frame/config.fps, azimuth_deg, elevation_deg,
                                      speed, rotation, config)
        visible &= (xy[:, 0] > -1) & (xy[:, 0] < config.size) & (xy[:, 1] > -1) & (xy[:, 1] < config.size)
        pos, values = xy[visible], signs[visible]
        floor = np.floor(pos).astype(int)
        fraction = pos-floor
        image = np.zeros((config.size, config.size))
        for dx, dy in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            xx, yy = floor[:, 0]+dx, floor[:, 1]+dy
            weight = (fraction[:, 0] if dx else 1-fraction[:, 0]) * (fraction[:, 1] if dy else 1-fraction[:, 1])
            keep = (xx >= 0) & (xx < config.size) & (yy >= 0) & (yy < config.size)
            np.add.at(image, (yy[keep], xx[keep]), values[keep]*weight[keep])
        image = gaussian_filter(image, config.dot_sigma_px, mode="constant")*peak
        movie[:, :, frame] = np.clip(.5+.35*image, 0, 1)
    return movie


def mt_feature_vector(model, movie, global_l2=True):
    response = model.transform(movie).mean(axis=2)
    vector = response.reshape(-1)
    if global_l2:
        vector = vector/(np.linalg.norm(vector)+1e-12)
    return vector
