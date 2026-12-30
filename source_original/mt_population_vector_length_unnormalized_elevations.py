#!/usr/bin/env python3
"""Unnormalized manuscript MT population length at 0 and 45 deg elevation."""
from __future__ import annotations

import hashlib
import json
import argparse
from pathlib import Path

import mt_population_vector_length_supplement as original
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = original.OUT
STEM = original.STEM + "_unnormalized_elevations_0_45"
ELEVATIONS = np.array([0., 45.])


def calculate():
    azimuth = np.arange(0., 360., 1.)
    model = original.BeyelerMTModel(num_dirs=8, speeds=[2, 4, 8, 16, 32], norm_mode="none")
    fields, responses = [], []
    for elevation in ELEVATIONS:
        ring_fields, ring_responses = [], []
        for az in azimuth:
            flow = original.generate_optic_flow(
                v=original.az_el_to_vector(az, elevation, magnitude=4.), w=np.zeros(3),
                grid_size=(15, 15), focal_length=16, depth_planes=[2, 4, 8, 16, 32],
                add_noise=False)
            ring_fields.append(flow)
            ring_responses.append(model(flow).reshape(-1))
        fields.append(ring_fields)
        responses.append(ring_responses)
    fields, responses = np.asarray(fields), np.asarray(responses)
    assert responses.shape == (2, 360, 9000)
    assert np.isfinite(responses).all() and np.min(responses) >= 0
    lengths = np.linalg.norm(responses, axis=2)
    reference = OUT / f"{original.STEM}_source_data.csv"
    if reference.exists():
        previous = pd.read_csv(reference)
        np.testing.assert_allclose(azimuth, previous.azimuth_deg)
        np.testing.assert_allclose(lengths[0], previous.mt_unnormalized_l2_length, rtol=1e-12)
    yy, xx = np.meshgrid(np.arange(15), np.arange(15), indexing="ij")
    radial = np.stack([xx-7.5, yy-7.5], axis=-1)
    expansion = np.sum(fields[0]*radial[None], axis=(1, 2, 3))
    assert expansion[90] > 0 and expansion[270] < 0
    return azimuth, fields, responses, lengths


def make_figure(azimuth, lengths, zscored=False, output_stem=None, title="Unnormalized MT population"):
    original.setup_style()
    font_path = font_manager.findfont(font_manager.FontProperties(family="Helvetica"),
                                      fallback_to_default=False)
    plt.rcParams.update({"font.family": "Helvetica", "font.sans-serif": ["Helvetica"],
        "font.size": 18, "axes.titlesize": 21, "axes.labelsize": 19,
        "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 17})
    fig, ax = plt.subplots(figsize=(8.8, 6.2))
    fig.subplots_adjust(left=.19, right=.97, bottom=.24, top=.87)
    for elevation, values, color in zip(ELEVATIONS, lengths, ["#222222", "#199E92"]):
        ax.plot(np.r_[azimuth, 360.], np.r_[values, values[0]], lw=3.3,
                color=color, label=f"{elevation:g} deg elevation")
        sample = np.arange(0, 360, 45)
        ax.scatter(azimuth[sample], values[sample], s=56, color=color,
                   edgecolors="white", linewidths=.8, zorder=3)
    span = float(np.ptp(lengths))
    limits = ((float(lengths.min())-.1*span, float(lengths.max())+.35*span)
              if zscored else (0, float(lengths.max())*1.32))
    ax.set(title=title, xlim=(0, 360),
           ylim=limits, xticks=[0, 90, 180, 270, 360],
           xlabel="Heading azimuth (deg)",
           ylabel="MT population-vector length\n" + ("(z-score)" if zscored else "(model units)"))
    ax.set_xticklabels(["0\nRight", "90\nForward", "180\nLeft", "270\nBackward", "360\nRight"])
    original.style_axis(ax)
    ax.legend(frameon=False, loc="upper center", ncol=2, columnspacing=1.2, handlelength=1.5)
    stem = output_stem or STEM + ("_zscored" if zscored else "")
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    return font_path


def make_zscored_version(joint=False):
    source = OUT / f"{STEM}_source_data.npz"
    with np.load(source) as data:
        azimuth = data["azimuth_deg"]
        elevations = data["elevation_deg"]
        raw = data["unnormalized_vector_length"]
    np.testing.assert_array_equal(elevations, ELEVATIONS)
    np.testing.assert_array_equal(azimuth, np.arange(360.))
    assert raw.shape == (2, 360) and np.isfinite(raw).all()
    # Standardize the scalar lengths, not individual MT responses. Do not count 360 twice.
    axis = None if joint else 1
    mean = raw.mean(axis=axis, keepdims=True)
    std = raw.std(axis=axis, keepdims=True, ddof=0)
    if np.any(std <= 0):
        raise ValueError("Cannot z-score a constant population-length profile")
    standardized = (raw-mean)/std
    np.testing.assert_allclose(standardized.mean(axis=axis), 0, atol=1e-12)
    np.testing.assert_allclose(standardized.std(axis=axis), 1, atol=1e-12)
    np.testing.assert_allclose(standardized*std+mean, raw, rtol=1e-14)
    if joint:
        np.testing.assert_allclose(standardized[1]-standardized[0], (raw[1]-raw[0])/std.item(),
                                   atol=1e-14)
    stem = STEM + ("_zscored_joint" if joint else "_zscored")
    font_path = make_figure(azimuth, standardized, zscored=True, output_stem=stem,
                            title="MT Population" if joint else "Unnormalized MT population")
    pd.DataFrame({"azimuth_deg": np.tile(azimuth, 2),
        "elevation_deg": np.repeat(elevations, len(azimuth)),
        "mt_unnormalized_l2_length": raw.ravel(),
        "population_length_zscore": standardized.ravel(),
        "standardization_mean": np.broadcast_to(mean, raw.shape).ravel(),
        "standardization_std_ddof0": np.broadcast_to(std, raw.shape).ravel()}).to_csv(
            OUT / f"{stem}_source_data.csv", index=False)
    np.savez_compressed(OUT / f"{stem}_source_data.npz", azimuth_deg=azimuth,
        elevation_deg=elevations, unnormalized_vector_length=raw,
        population_length_zscore=standardized,
        standardization_mean=mean.ravel(), standardization_std=std.ravel())
    metadata = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        transformation=("(L-mean(L across both elevations))/std(L across both elevations); ddof=0"
                        if joint else "(L(theta, elevation)-mean_theta L)/std_theta L; ddof=0; separately per elevation"),
        standardization_scope="joint across both elevations" if joint else "separately per elevation",
        total_unique_elevation_azimuth_pairs=raw.size,
        n_unique_headings_per_elevation=len(azimuth),
        model_responses="Unnormalized MT; scalar lengths standardized only after norm calculation",
        means=mean.ravel().tolist(), standard_deviations=std.ravel().tolist(),
        resolved_font_file=font_path, source_data_reused=True, raw_figure_preserved=True)
    (OUT / f"{stem}_summary.json").write_text(json.dumps(metadata, indent=2)+"\n")
    caption = (
        "Heading dependence of unnormalized MT population-vector length after z-scoring. "
        "The Euclidean length of the 9,000-dimensional unnormalized MT response vector was "
        "calculated first, then " + (
        "standardized using one shared mean and population standard deviation across both "
        "elevations (720 values: 360 unique azimuths at each elevation, equally weighted). "
        if joint else "standardized separately at each elevation using its mean and population "
        "standard deviation across 360 unique azimuths (0-359 deg). ") +
        "Black and teal indicate 0 and 45 deg elevation; dots mark 45-deg azimuth samples. "
        "The repeated 360-deg endpoint closes each curve but is excluded from standardization. "
        "MT responses themselves are unchanged. Negative values indicate below-average vector "
        "length, not negative firing rates. " + (
        "The common affine transformation preserves between-elevation differences and relative "
        "modulation amplitudes, expressed in pooled-standard-deviation units. " if joint else
        "This display compares profile shape rather than absolute length or modulation amplitude. ") +
        "No smoothing, interpolation or retraining "
        "was performed; the raw-scale version is retained separately.\n")
    (OUT / f"{stem}_caption.md").write_text(caption)
    print(json.dumps(dict(figure=str(OUT / f"{stem}.png"),
                          means=mean.ravel().tolist(), std=std.ravel().tolist()), indent=2))


def main(zscore=False, joint_zscore=False):
    OUT.mkdir(parents=True, exist_ok=True)
    if zscore or joint_zscore:
        make_zscored_version(joint=joint_zscore)
        return
    azimuth, fields, responses, lengths = calculate()
    font_path = make_figure(azimuth, lengths)
    pd.DataFrame({"azimuth_deg": np.tile(azimuth, 2),
        "elevation_deg": np.repeat(ELEVATIONS, len(azimuth)),
        "mt_unnormalized_l2_length": lengths.ravel(),
        "flow_sum_squared_velocity": np.sum(fields**2, axis=(2, 3, 4)).ravel()}).to_csv(
            OUT / f"{STEM}_source_data.csv", index=False)
    np.savez_compressed(OUT / f"{STEM}_source_data.npz", azimuth_deg=azimuth,
        elevation_deg=ELEVATIONS, optic_flow_xy=fields, mt_unnormalized=responses,
        unnormalized_vector_length=lengths)
    source = Path(__import__("mst_pipeline_beyeler_norm").__file__).resolve()
    ratios = {str(int(e)): float(v[[0, 180]].mean()/v[[90, 270]].mean())
              for e, v in zip(ELEVATIONS, lengths)}
    metadata = dict(model_source=str(source),
        model_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        original_generator=str(Path(original.__file__).resolve()),
        population_length_definition="sqrt(sum_i response_i(theta,elevation)^2)",
        normalization="none; no centering, per-neuron rescaling or per-curve normalization",
        azimuth_step_deg=1, elevation_deg=ELEVATIONS.tolist(), n_mt_features=9000,
        flow=dict(grid_size=[15, 15], focal_length=16, depth_planes=[2, 4, 8, 16, 32],
                  translation_speed=4, rotation=[0, 0, 0], noise=False),
        lateral_over_fore_aft_ratio_by_elevation=ratios,
        convention_check="90 deg expansion; 270 deg contraction at zero elevation",
        scope="Same manuscript legacy flow and Beyeler MT implementation as the original supplement",
        font_family="Helvetica", resolved_font_file=font_path,
        inference="Deterministic model evaluation; no interpolation, smoothing or statistical test")
    (OUT / f"{STEM}_summary.json").write_text(json.dumps(metadata, indent=2)+"\n")
    (OUT / f"{STEM}_caption.md").write_text(
        "MT population-vector length before normalization at two elevations. "
        "Euclidean lengths of the unnormalized 9,000-dimensional MT response vectors are "
        "shown for 0 deg (black) and 45 deg (teal) elevation on a common scale. "
        "Curves are direct evaluations at 1-deg azimuth increments; dots mark 45-deg samples. "
        "Translation speed, scene depths, retinal sampling and MT parameters match the "
        "original population-vector supplement. No interpolation, curve normalization, "
        "centering or per-neuron rescaling is applied. Length is the square root of the "
        "sum of squared MT responses, not mean activity or distance to a centroid. "
        "Forward and backward are azimuths 90 and 270 deg, respectively.\n")
    print(json.dumps(dict(figure=str(OUT / f"{STEM}.png"),
                          lateral_over_fore_aft_ratio_by_elevation=ratios), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--zscore", action="store_true",
                        help="Plot a separate per-elevation z-scored version of the saved raw lengths")
    display.add_argument("--zscore-joint", action="store_true",
                         help="Standardize both elevation curves using a single pooled mean and SD")
    args = parser.parse_args()
    main(zscore=args.zscore, joint_zscore=args.zscore_joint)
