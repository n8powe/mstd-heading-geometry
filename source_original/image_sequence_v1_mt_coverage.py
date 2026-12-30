#!/usr/bin/env python3
"""Sample unchanged movie-driven MT filters across a 90-degree stimulus aperture."""
from __future__ import annotations

import numpy as np

import simoncelli_heeger_movie_frontend as sh


class FullStimulusCoverageMT:
    """Gray surround + unchanged valid filters + 15x15 retained retinal positions.

    The original renderer, focal length, input movie pixels, filter widths and
    normalization/calibration are untouched. Wider coverage at fixed feature
    count also means sparser sampling and exposure to the aperture boundary.
    """

    def __init__(self, model=None, image_size=51, sites_per_axis=15):
        self.original = model or sh.SimoncelliHeegerMovieMT()
        self.image_size = int(image_size)
        self.sites_per_axis = int(sites_per_axis)
        self.padding = len(self.original.spatial_filters)//2 + len(sh.gaussian_kernel(1.6))//2 + len(sh.gaussian_kernel(3.))//2
        self.positions = np.rint(np.linspace(0, self.image_size-1, self.sites_per_axis)).astype(int)
        if len(np.unique(self.positions)) != self.sites_per_axis:
            raise ValueError("Retained retinal positions must be unique")

    def pad_movie(self, movie):
        if movie.ndim != 3 or movie.shape[:2] != (self.image_size, self.image_size):
            raise ValueError("Coverage control requires the configured square movie size")
        return np.pad(movie, ((self.padding, self.padding), (self.padding, self.padding), (0, 0)),
                       mode="constant", constant_values=.5)

    def select_positions(self, array):
        if array.shape[:2] != (self.image_size, self.image_size):
            raise ValueError("Unexpected dense MT output dimensions")
        return array[self.positions][:, self.positions]

    def transform(self, movie, return_stages=False):
        padded = self.pad_movie(np.asarray(movie))
        if not return_stages:
            return self.select_positions(self.original.transform(padded))
        stages = self.original.transform(padded, return_stages=True)
        stages["mt_dense_pattern"] = stages["mt_pattern"]
        stages["mt_pattern"] = self.select_positions(stages["mt_pattern"])
        stages["mt_selected_half_squared"] = self.select_positions(stages["mt_half_squared"])
        stages["padded_movie"] = padded
        return stages

    def geometry(self, movie_config):
        focal = (self.image_size-1)/(2*np.tan(np.deg2rad(movie_config.fov_deg/2)))
        offset = self.positions-(self.image_size-1)/2
        angles = np.rad2deg(np.arctan(offset/focal))
        return dict(stimulus_fov_deg=movie_config.fov_deg, mt_center_span_deg=float(angles[-1]-angles[0]),
                    original_center_span_deg=float(np.rad2deg(2*np.arctan((self.image_size-2*self.padding-1)/(2*focal)))),
                    retinal_positions_pixels=self.positions.tolist(), retinal_angles_deg=angles.tolist(),
                    padding_pixels_each_edge=self.padding, padding_luminance=.5,
                    n_mt_features=self.sites_per_axis**2*len(self.original.mt_velocities),
                    sampling="Uniform pinhole-image coordinates rounded to pixel centers; not equal solid angle",
                    caveat="Wider sampling has lower density at fixed site count and includes gray-surround boundary effects")
