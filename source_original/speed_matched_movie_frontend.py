"""Stimulus-speed calibration for the released SH filters, without editing the port."""
from __future__ import annotations

import numpy as np

import simoncelli_heeger_movie_frontend as sh


def calibrate(model, reference_speed=.25, reference_index=1):
    model.scale = dict(linear=1., square=1., blur=1., norm_pool=1.,
                       v1_numerator=1., v1_denominator=1., mt_linear=1.,
                       mt_half=1., mt_numerator=1., mt_denominator=1., alpha=0.)
    movie = (sh.drifting_grating((37, 37, 39), speed=reference_speed)+1)/2
    direction = np.array([[0., reference_speed]])
    interpolation = sh.mix_channels(sh.steering_weights(direction, 6), model.square_weights_inverse.T)
    basis = model.separable_responses(movie)
    linear = sh.mix_channels(basis, sh.steering_weights(direction, 3))
    model.scale["linear"] = 1/float(model.center(linear).max())
    linear = sh.mix_channels(basis, model.linear_weights)*model.scale["linear"]
    square = linear**2
    model.scale["square"] = 1/float(sh.mix_channels(model.center(square), interpolation).mean())
    energy = sh.spatial_pool(square*model.scale["square"], 1.6)
    model.scale["blur"] = 1/float(sh.mix_channels(model.center(energy), interpolation).mean())
    energy *= model.scale["blur"]
    model.scale["norm_pool"] = 1/float(model.center(energy).sum(axis=-1).mean())
    model.scale["v1_denominator"] = 1-2*model.v1_c50**2
    model.scale["v1_numerator"] = 1-model.v1_c50**2
    v1 = model.scale["v1_numerator"]*energy / (
        model.scale["v1_denominator"]*energy.sum(axis=-1, keepdims=True)*model.scale["norm_pool"]+model.v1_c50**2)
    model.scale["mt_linear"] = 1/float(model.center(model._mt_linear(v1))[..., reference_index].mean())
    population = model.center(model._mt_linear(v1)).mean(axis=0)
    rho = np.linspace(.0001, 10, 10000)
    b, c = model.mt_baseline, model.mt_c50
    count = len(model.mt_velocities)
    total = np.maximum(population[None]+rho[:, None], 0)**2
    total = total.sum(axis=1)
    m = b*rho**-2*c*c*(-total+count*rho**2)/(count*b*(1+rho)**2-total)
    n = rho**-2*c*c*(rho**2-b*(1+rho)**2)/(count*b*(1+rho)**2-total)
    half = (1-model.v1_c50**2)*c*c/((1-2*model.v1_c50**2)*c*c+model.v1_c50**2)
    half_total = np.maximum(population[None]*half+rho[:, None], 0)**2
    predicted = m*(half+rho)**2/(n*half_total.sum(axis=1)+c*c)
    error = np.abs((1-b)/2+b-predicted)
    indices = np.flatnonzero((error[1:-1] < error[:-2]) & (error[1:-1] < error[2:]) &
                             (error[1:-1] < .01) & (m[1:-1] > 0) & (n[1:-1] > 0))+1
    if not len(indices):
        raise ValueError("No admissible contrast/baseline calibration for this speed bank")
    i = indices[0]
    scale = 1/(1+rho[i])**2
    model.scale.update(alpha=float(rho[i]), mt_half=float(scale), mt_numerator=float(m[i]/scale),
                        mt_denominator=float(n[i]/scale))
    model.calibration = dict(reference_speed_px_frame=reference_speed,
        reference_channel=reference_index, contrast_target_error=float(error[i]),
        mt_population_on_reference_grating=population.tolist(), scale_factors=model.scale.copy())
    return model


def make_model(speeds=(.25, .5, 1.), n_directions=8):
    model = sh.SimoncelliHeegerMovieMT()
    model.mt_velocities = np.array([[0., 0.]]+[[a, s] for s in speeds
        for a in np.linspace(0, 2*np.pi, n_directions, endpoint=False)])
    weights = np.array([np.sum(sh.mix_channels(sh.steering_weights(sh.mt_components(v), 6),
        model.square_weights_inverse.T), axis=0) for v in model.mt_velocities])
    model.mt_weights = weights-weights.mean(axis=1, keepdims=True)
    return calibrate(model, reference_speed=float(speeds[0]))


def centered_movie(azimuth, elevation, speed=4., rotation=(0., 0., 0.), seed=0, config=sh.MovieConfig()):
    """Persistent signed-dot field, with camera poses centered around time zero."""
    points, signs = sh.world_points(config, seed)
    movie = np.empty((config.size, config.size, config.frames))
    times = (np.arange(config.frames)-(config.frames-1)/2)/config.fps
    for frame, t in enumerate(times):
        xy, good = sh.project_points(points, t, azimuth, elevation, speed, rotation, config)
        good &= (xy[:, 0] > -1) & (xy[:, 0] < config.size) & (xy[:, 1] > -1) & (xy[:, 1] < config.size)
        pos, values = xy[good], signs[good]
        floor = np.floor(pos).astype(int)
        fraction = pos-floor
        image = np.zeros((config.size, config.size))
        for dx, dy in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            xx, yy = floor[:, 0]+dx, floor[:, 1]+dy
            weight = (fraction[:, 0] if dx else 1-fraction[:, 0])*(fraction[:, 1] if dy else 1-fraction[:, 1])
            keep = (xx >= 0) & (xx < config.size) & (yy >= 0) & (yy < config.size)
            np.add.at(image, (yy[keep], xx[keep]), values[keep]*weight[keep])
        image = sh.gaussian_filter(image, config.dot_sigma_px, mode="constant")*2*np.pi*config.dot_sigma_px**2
        movie[:, :, frame] = np.clip(.5+.35*image, 0, 1)
    return movie
