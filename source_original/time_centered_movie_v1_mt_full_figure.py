#!/usr/bin/env python3
"""Full time-centered evaluation figure with V1, MT and MST centroid geometry."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import inspect
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mstd-movie-v1-mt-mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

import diagnose_movie_v1_mt_sampling as diagnostic
import run_image_sequence_v1_mt as base
import simoncelli_heeger_movie_frontend as sh
import image_sequence_v1_mt_coverage as coverage
from reworked_manuscript_figures import RDM_CMAP

OUT = base.OUT_BASE / "time_centered_full_results"
SOURCE = base.OUT_BASE / "coverage90_control"
N_TEXTURES = 32
ELEVATIONS = [(-45, "#7B61A8"), (0, "#222222"), (45, "#199E92")]


def extract_features(model, movie):
    """Use the same physical retinal centers for 28-channel V1 and 19-channel MT."""
    stages = model.transform(movie, return_stages=True)
    v1 = stages["v1_complex"].mean(axis=2)
    offset = (v1.shape[0]-model.image_size)//2
    indices = model.positions+offset
    v1 = v1[indices][:, indices].ravel()
    mt_raw = stages["mt_pattern"].mean(axis=2).ravel()
    mt_l2 = mt_raw/(np.linalg.norm(mt_raw)+1e-12)
    return v1, mt_raw, mt_l2, stages


def evaluate(model, config):
    arrays = {}
    for name, dimensions in [("v1", 6300), ("mt_raw", 4275), ("mt_l2", 4275)]:
        path = OUT / f"{name}_per_texture.npy"
        shape = (N_TEXTURES, len(base.plotting.STIM), dimensions)
        arrays[name] = (np.load(path, mmap_mode="r+") if path.exists() else
                        np.lib.format.open_memmap(path, mode="w+", dtype=float, shape=shape))
        assert arrays[name].shape == shape
    path = OUT / "evaluation_progress.json"
    completed = json.loads(path.read_text())["completed_textures"] if path.exists() else 0
    times = (np.arange(config.frames)-(config.frames-1)/2)/config.fps
    for texture in range(completed, N_TEXTURES):
        for index, (azimuth, elevation) in enumerate(base.plotting.STIM):
            movie = diagnostic.render_times(azimuth, elevation, 90000+texture, times, config)
            v1, raw, normalized, stages = extract_features(model, movie)
            arrays["v1"][texture, index] = v1
            arrays["mt_raw"][texture, index] = raw
            arrays["mt_l2"][texture, index] = normalized
            if texture == 0 and azimuth == 90 and elevation == 0:
                np.savez_compressed(OUT / "example_forward_stages.npz", movie=movie,
                    v1=v1, mt_raw=raw, mt_l2=normalized, mt_pattern=stages["mt_pattern"], times_s=times)
        for array in arrays.values():
            array.flush()
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(completed_textures=texture+1))+"\n")
        temporary.replace(path)
        print(f"Centered full-grid evaluation: {texture+1}/{N_TEXTURES} scenes", flush=True)
    previous = np.load(diagnostic.OUT / "centered_features.npy", mmap_mode="r")
    np.testing.assert_allclose(arrays["mt_l2"][:, diagnostic.NATIVE], previous, atol=2e-13, rtol=1e-12)
    for array in arrays.values():
        assert np.isfinite(array).all() and np.min(array) >= 0
    np.testing.assert_allclose(np.linalg.norm(arrays["mt_l2"], axis=2), 1., atol=1e-10)
    means = {name: np.mean(value, axis=0) for name, value in arrays.items()}
    np.savez_compressed(OUT / "evaluation_means.npz", **means, stimulus_grid=base.plotting.STIM,
                         azimuth_deg=base.plotting.AZ, elevation_deg=base.plotting.EL)
    return means


def centroid_curves(response):
    cube = response.reshape(len(base.plotting.EL), len(base.plotting.AZ), -1)
    centered = cube-cube.mean(axis=1, keepdims=True)
    raw = np.linalg.norm(centered, axis=2)
    mean = raw.mean(axis=1, keepdims=True)
    tolerance = 100*np.finfo(float).eps*np.maximum(np.linalg.norm(cube, axis=2).mean(axis=1, keepdims=True), 1.)
    relative = np.divide(raw, mean, out=np.full_like(raw, np.nan), where=mean > tolerance)
    return raw, relative


def model_results(features):
    results, responses, audit = {}, {}, []
    for condition, _, _ in base.plotting.SPECS:
        directory = OUT / condition
        directory.mkdir(exist_ok=True)
        per_run = []
        for index in range(1, 15):
            source = SOURCE / condition / f"nmf_run_{index:02d}.npz"
            with np.load(source) as z:
                weights = z["W"]
            response = sh.mix_channels(features, weights)
            assert response.shape == (120, 64) and np.isfinite(response).all() and np.min(response) >= 0
            per_run.append(response)
            audit.append(dict(population=condition, run=index, weights_file=str(source),
                              weights_sha256=base.digest(source), retrained=False))
        population = np.hstack(per_run)
        np.savez_compressed(directory / "population.npz", response=population,
                             stimulus_grid=base.plotting.STIM, run_id=np.repeat(np.arange(1, 15), 64))
        results[condition] = base.summaries(population, directory)
        responses[condition] = population
        reference = np.load(diagnostic.OUT / f"centered_{condition}_responses.npy").mean(axis=0)
        np.testing.assert_allclose(population[diagnostic.NATIVE], reference, atol=2e-12, rtol=2e-12)
    pd.DataFrame(audit).to_csv(OUT / "weight_provenance.csv", index=False)
    return results, responses


def centroid_limits(responses):
    values = np.concatenate([centroid_curves(response)[1][np.isin(base.plotting.EL, [-45, 0, 45])].ravel()
                             for response in responses])
    minimum, maximum = float(np.min(values)), float(np.max(values))
    span = max(maximum-minimum, .05)
    return max(0., minimum-.1*span), maximum+.35*span


def plot_centroid(ax, response, title, letter, ylim=None):
    _, relative = centroid_curves(response)
    for elevation, color in ELEVATIONS:
        index = int(np.flatnonzero(base.plotting.EL == elevation)[0])
        ax.plot(*base.plotting.style.closed_curve(base.plotting.AZ, relative[index]),
                color=color, lw=2.8, label=f"{elevation:g} deg")
    ax.set(title=title, xlabel="Azimuth (deg)", ylabel="Centroid distance / ring mean",
           xlim=(0, 360), xticks=[0, 90, 180, 270, 360],
           ylim=centroid_limits([response]) if ylim is None else ylim)
    ax.legend(frameon=False, ncol=3, fontsize=10.5, loc="upper center", handlelength=1.2, columnspacing=.8)
    base.plotting.style.style_axis(ax)
    base.plotting.style.panel(ax, letter, x=-.16, y=1.14)


def draw_schematic(fig, config, lefts):
    with np.load(OUT / "example_forward_stages.npz") as z:
        movie, times = z["movie"], z["times_s"]
        mt = z["mt_pattern"].mean(axis=2).reshape(225, 19).T
    with np.load(SOURCE / "Uniform-L2/nmf_run_01.npz") as z:
        basis = z["W"][0].reshape(225, 19).T
    model = sh.SimoncelliHeegerMovieMT()
    kernel = np.zeros((9, 9, 9))
    for weight, (y, x, t) in zip(sh.steering_weights([[0., 1.]], 3)[0], sh.orders(3)):
        kernel += weight*np.einsum("i,j,k->ijk", model.spatial_filters[::-1, y],
                                   model.spatial_filters[:, x], model.temporal_filters[::-1, t])
    titles = ["Time-centered self-motion movie", "V1 motion energy", "Velocity-selective MT", "Nonnegative readout"]
    for left, letter, title in zip(lefts, "abcd", titles):
        fig.text(left-.012, .962, letter, fontsize=18)
        fig.text(left+.012, .962, title, fontsize=16)
    for j, frame in enumerate([0, 12, 23]):
        ax = fig.add_axes([lefts[0]+j*.057, .846, .054, .083])
        ax.imshow(movie[:, :, frame], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{1000*times[frame]:+.0f} ms", fontsize=11)
        ax.set_axis_off()
    fig.text(lefts[0]+.082, .805, "Forward heading; 90 deg field of view", ha="center", fontsize=12)
    fig.text(lefts[0]+.082, .782, "Luminance input only", ha="center", fontsize=12)
    ax = fig.add_axes([lefts[1]+.037, .846, .10, .083])
    vmax = float(np.max(np.abs(kernel[4])))
    ax.imshow(kernel[4], origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
               extent=(-4.5, 4.5, -4.5, 4.5), aspect="auto")
    ax.set(xlabel="Frame offset", ylabel="Pixel offset", xticks=[-4, 0, 4], yticks=[-4, 0, 4])
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)
    ax.tick_params(labelsize=10)
    base.plotting.style.style_axis(ax)
    fig.text(lefts[1]+.087, .805, "Steerable space-time filters", ha="center", fontsize=12)
    fig.text(lefts[1]+.087, .782, "Square, pool, divisively normalize", ha="center", fontsize=12)
    for left, matrix in [(lefts[2], mt), (lefts[3], basis)]:
        ax = fig.add_axes([left+.008, .852, .15, .076])
        image = ax.imshow(matrix, origin="lower", aspect="auto", cmap=RDM_CMAP, vmin=0)
        ax.set(xlabel="Retinal location", ylabel="MT channel", xticks=[0, 224], yticks=[0, 18])
        ax.xaxis.label.set_size(11)
        ax.yaxis.label.set_size(11)
        ax.tick_params(labelsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
        cax = fig.add_axes([left+.165, .852, .005, .076])
        colorbar = fig.colorbar(image, cax=cax, ticks=[0, float(matrix.max())])
        colorbar.ax.set_yticklabels(["0", f"{matrix.max():.2f}"])
        colorbar.ax.tick_params(labelsize=10, length=3)
        colorbar.outline.set_visible(False)
    fig.text(lefts[2]+.083, .805, "V1 pooling and rectification", ha="center", fontsize=12)
    fig.text(lefts[2]+.083, .782, "Local division, then global L2", ha="center", fontsize=12)
    fig.text(lefts[3]+.083, .805, r"NMF: $\mathbf{X}_{\rm MT}\approx\mathbf{H}\mathbf{W}$", ha="center", fontsize=14)
    fig.text(lefts[3]+.083, .782, r"$\mathbf{R}=\mathbf{X}_{\rm MT}\mathbf{W}^{\mathsf{T}}$", ha="center", fontsize=14)
    for i in range(3):
        fig.add_artist(FancyArrowPatch((lefts[i]+.186, .886), (lefts[i+1]-.018, .886),
            transform=fig.transFigure, arrowstyle="-|>", mutation_scale=20, linewidth=2.2, color=".2"))
    np.savez_compressed(OUT / "schematic_source.npz", movie=movie, times_s=times,
                         v1_filter_yxt=kernel, mt_response=mt, first_basis_vector=basis)


def figure(results, responses, means, config):
    base.plotting.style.setup_style()
    fig = plt.figure(figsize=(30, 23))
    draw_schematic(fig, config, [.065, .305, .545, .785])
    grid = fig.add_gridspec(2, 5, left=.065, right=.965, bottom=.29, top=.705, wspace=.65, hspace=.65)
    for row, (condition, label, color) in enumerate(base.plotting.SPECS):
        axes = [fig.add_subplot(grid[row, col]) for col in range(5)]
        base.plotting.panels(axes[:4], results[condition], "", color)
        position = axes[0].get_position()
        fig.text(.014, position.y0+position.height/2, label, rotation=90, ha="center", va="center", fontsize=18)
        axes[3].images[0].set_cmap(RDM_CMAP)
        colorbar = axes[3].images[0].colorbar
        maximum = float(results[condition]["rdms"][2].max())
        colorbar.set_ticks([0, maximum/2, maximum])
        colorbar.set_ticklabels(["0", f"{maximum/2:.2g}", f"{maximum:.2g}"])
        for col in range(4):
            base.plotting.style.panel(axes[col], chr(ord("e")+5*row+col), x=-.16, y=1.14)
        plot_centroid(axes[4], responses[condition], "MST centroid distance", chr(ord("e")+5*row+4))
    bottom = fig.add_gridspec(1, 2, left=.18, right=.85, bottom=.055, top=.195, wspace=.40)
    frontend_limits = centroid_limits([means[name] for name in ["v1", "mt_raw", "mt_l2"]])
    plot_centroid(fig.add_subplot(bottom[0]), means["v1"], "V1 centroid distance", "o", ylim=frontend_limits)
    plot_centroid(fig.add_subplot(bottom[1]), means["mt_l2"], "MT centroid distance (L2 input)", "p", ylim=frontend_limits)
    base.savefig(fig, OUT, "image_sequence_v1_mt_nmf_time_centered_full_results_with_centroids")
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    fig.subplots_adjust(left=.075, right=.97, bottom=.18, top=.85, wspace=.42)
    for ax, name, title, letter in zip(axes, ["v1", "mt_raw", "mt_l2"],
        ["V1: local normalization", "MT: local normalization", "MT: local and global L2"], "abc"):
        plot_centroid(ax, means[name], title, letter, ylim=frontend_limits)
    base.savefig(fig, OUT, "time_centered_v1_mt_centroid_geometry")


def save_geometry(means, responses):
    rows, arrays = [], {}
    for name, response in {**means, **responses}.items():
        raw, relative = centroid_curves(response)
        arrays[name+"_distance"] = raw
        arrays[name+"_relative_distance"] = relative
        for i, elevation in enumerate(base.plotting.EL):
            for j, azimuth in enumerate(base.plotting.AZ):
                rows.append(dict(population=name, elevation_deg=elevation, azimuth_deg=azimuth,
                                 centroid_distance=raw[i, j], distance_over_ring_mean=relative[i, j],
                                 centroid_scope="within_elevation_ring"))
    pd.DataFrame(rows).to_csv(OUT / "centroid_distances.csv", index=False)
    np.savez_compressed(OUT / "centroid_source.npz", **arrays,
                         azimuth_deg=base.plotting.AZ, elevation_deg=base.plotting.EL)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    config = sh.MovieConfig()
    model = coverage.FullStimulusCoverageMT()
    parameters = dict(movie_config=asdict(config), n_textures=N_TEXTURES,
        scene_seed_start=90000, translation_speed=4., rotation=[0, 0, 0],
        time_centered=True, stimulus_grid=base.plotting.STIM.tolist(),
        frontend_sha256=base.digest(Path(sh.__file__)), coverage_sha256=base.digest(Path(coverage.__file__)),
        renderer_sha256=hashlib.sha256(inspect.getsource(diagnostic.render_times).encode()).hexdigest(),
        trained_source=str(SOURCE), source_configuration_sha256=base.digest(SOURCE / "configuration.json"),
        retrained=False, v1_sampling="Same 225 retinal positions as MT; 28 channels; local normalization only",
        mt_sampling="225 positions x 19 channels; local normalization followed by per-movie global L2",
        centroid="Euclidean distance after scene averaging; separate centroid for each 24-heading ring",
        display="Distance divided by mean distance within its elevation ring; no MDS or curve fitting",
        rdm="Cosine distance, no z-scoring; paper RDM_CMAP", rdm_cmap=RDM_CMAP)
    parameters = json.loads(json.dumps(parameters))
    path = OUT / "configuration.json"
    if path.exists() and json.loads(path.read_text()) != parameters:
        raise ValueError("Cached centered evaluation configuration differs")
    path.write_text(json.dumps(parameters, indent=2)+"\n")
    means = evaluate(model, config)
    results, responses = model_results(means["mt_l2"])
    save_geometry(means, responses)
    figure(results, responses, means, config)
    caption = (
        "Time-centered visual heading evaluation through V1, MT and learned MST readouts. "
        "(a-d) Example centered movie, V1 space-time filter, MT response and a fixed-index "
        "Uniform-L2 NMF basis vector. Movies cover 90 x 90 degrees and sample a persistent random "
        "3D dot field at camera times -191.7 to +191.7 ms. "
        "(e-i) Uniform-L2 and (j-n) macaque-statistics readouts: preferred-heading distribution, "
        "tuning widths, Fisher metric, zero-elevation cosine RDM and distance to the MST population "
        "centroid. Responses average 32 matched independent scenes per heading before projection "
        "through the existing weights (14 fits x 64 units per prior). Preferred directions use "
        "the native 26-heading vector sum with the established pole correction. Widths are circular "
        "FWHM on the zero-elevation slice; black curves are 27-degree running means. Fisher metrics "
        "retain the shared constant-variance implementation and 7.5-degree circular smoothing, "
        "with a common maximum across the displayed elevations within each population. "
        "RDMs use uncentered cosine distance without z-scoring and the manuscript's viridis palette; "
        "each RDM has its own numeric colorbar. (o-p) V1 and MT centroid-distance curves. All "
        "centroid measurements are Euclidean distances in the high-dimensional, scene-averaged "
        "response representation; the centroid is computed separately over the 24 azimuths of "
        "each elevation ring. Curves are divided by their own ring mean to compare shape, not "
        "absolute response scale. V1 includes 28 locally normalized channels at the same 225 "
        "retinal centers as MT, without an added global L2; MT uses the actual per-movie "
        "globally L2-normalized input to NMF. No MDS or fitted/interpolated centroid curves are used. "
        "Important: the weights were trained on the original one-sided movies, not retrained on "
        "centered movies. This is a centered-evaluation sensitivity figure, not an independently "
        "trained centered-stimulus model. The gray-surround spatial-coverage and motion-speed "
        "calibration limitations remain, and the original fits reached their 800-iteration cap.\n")
    (OUT / "caption.md").write_text(caption)
    (OUT / "README.md").write_text(
        "# Time-Centered Full Evaluation\n\n"+caption+"\n"
        "Run from the project root:\n\n"
        "`env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 "
        "python3 common_run_scripts/time_centered_movie_v1_mt_full_figure.py`\n\n"
        "Figures are saved as PNG/PDF/SVG. Numerical source data include all per-scene V1/MT "
        "arrays, model responses and tuning summaries, centroid values, source weights' hashes, "
        "and configuration. The companion three-panel figure additionally shows MT before "
        "global L2. Original outputs and model weights are unchanged.\n")
    (OUT / "validation.json").write_text(json.dumps(dict(
        full_grid_matches_previous_native_centered_features=True,
        model_native_responses_match_previous_centered_diagnostic=True,
        all_features_finite_nonnegative=True, n_textures=N_TEXTURES, n_headings=120,
        n_units_per_prior=896, source_script_sha256=base.digest(Path(__file__))), indent=2)+"\n")
    print("Saved time-centered full figure:", OUT, flush=True)


if __name__ == "__main__":
    main()
