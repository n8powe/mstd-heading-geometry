#!/usr/bin/env python3
"""Render calibrated, retrained movie models with actual population activity."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch
from matplotlib.text import Text
import numpy as np
import pandas as pd

import run_image_sequence_v1_mt as base
from reworked_manuscript_figures import RDM_CMAP
from time_centered_movie_v1_mt_full_figure import centroid_curves, centroid_limits, plot_centroid


def activity_image(fig, bounds, matrix, xlabel, ylabel, ticks_x, ticks_y):
    ax = fig.add_axes(bounds)
    image = ax.imshow(matrix, origin="lower", aspect="auto", cmap=RDM_CMAP, vmin=0)
    ax.set(xlabel=xlabel, ylabel=ylabel, xticks=ticks_x, yticks=ticks_y)
    ax.tick_params(labelsize=10)
    ax.xaxis.label.set_size(11)
    ax.yaxis.label.set_size(11)
    for spine in ax.spines.values():
        spine.set_visible(False)
    x, y, width, height = bounds
    colorbar = fig.colorbar(image, cax=fig.add_axes([x+width+.007, y, .005, height]), ticks=[0, float(matrix.max())])
    colorbar.set_ticklabels(["0", f"{matrix.max():.2g}"])
    colorbar.ax.tick_params(labelsize=10)
    colorbar.outline.set_visible(False)
    return ax


def schematic(fig, directory, data, configuration, save_source=True):
    with np.load(directory / "example_forward_stages.npz") as z:
        movie, times = z["movie"], z["times_s"]
        v1 = z["v1"].reshape(225, 28).T
        mt = z["mt_raw"].reshape(225, 25).T
    response = data["Uniform-L2"]["response"].reshape(5, 24, -1)[2, :, :64]
    preference = data["Uniform-L2"]["frame"].PD_az_plot_deg.to_numpy()[:64]
    order = np.argsort(preference)
    population = response[:, order].T
    lefts = [.065, .305, .545, .785]
    for left, letter, title in zip(lefts, "abcd", ["Time-centered self-motion", "V1 population activity",
                                                 "MT population activity", "MST model activity"]):
        fig.text(left-.012, .962, letter, fontsize=18)
        fig.text(left+.012, .962, title, fontsize=16)
    for j, frame in enumerate([0, 12, 23]):
        ax = fig.add_axes([lefts[0]+j*.057, .846, .054, .083])
        ax.imshow(movie[:, :, frame], cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{times[frame]*1000:+.0f} ms", fontsize=11)
        ax.set_axis_off()
    activity_image(fig, [lefts[1]+.008, .852, .15, .076], v1, "Retinal location", "V1 channel", [0, 224], [0, 27])
    activity_image(fig, [lefts[2]+.008, .852, .15, .076], mt, "Retinal location", "MT channel", [0, 224], [0, 24])
    model_axis = activity_image(fig, [lefts[3]+.008, .852, .15, .076], population, "Azimuth (deg)",
                               "Example model unit", [0, 6, 12, 18, 23], [0, 31, 63])
    # Convert only the heading labels: plotted columns retain the 15-degree native order.
    model_axis.set_xticklabels(["0", "90", "180", "270", "345"])
    labels = [
        ("Forward heading; 90 deg field of view", "Independent persistent-dot scenes"),
        ("Steerable motion energy, 28 channels", "Local normalization; matched gain calibration"),
        ("Eight directions at each of three speeds", "0.25, 0.5, 1 pixels/frame; global L2"),
        ("Raw projected responses", r"$\mathbf{R}=\mathbf{X}_{\rm MT}\mathbf{W}^{\mathsf{T}}$"),
    ]
    for left, (first, second) in zip(lefts, labels):
        fig.text(left+.083, .805, first, ha="center", fontsize=12)
        fig.text(left+.083, .782, second, ha="center", fontsize=12)
    for j in range(3):
        fig.add_artist(FancyArrowPatch((lefts[j]+.186, .886), (lefts[j+1]-.018, .886),
            transform=fig.transFigure, arrowstyle="-|>", mutation_scale=20, linewidth=2.2, color=".2"))
    fig.text(.75, .908, "NMF", ha="center", fontsize=11)
    if save_source:
        np.savez_compressed(directory / "schematic_activity_source.npz", movie=movie, times_s=times,
            v1_activity=v1, mt_activity=mt, example_mst_tuning=population, example_unit_indices=order)


def summary_figure(directory, data, means, configuration, larger_text=False, text_scale=1.3):
    base.plotting.style.setup_style()
    if larger_text:
        font_path = font_manager.findfont(font_manager.FontProperties(family="Helvetica"),
                                          fallback_to_default=False)
        plt.rcParams.update({"font.family": "Helvetica", "font.sans-serif": ["Helvetica"],
            "mathtext.fontset": "custom", "mathtext.rm": "Helvetica",
            "mathtext.it": "Helvetica:style=italic", "mathtext.bf": "Helvetica:weight=bold"})
    fig = plt.figure(figsize=(30, 23))
    schematic(fig, directory, data, configuration, save_source=not larger_text)
    grid = fig.add_gridspec(2, 5, left=.065, right=.965, bottom=.29, top=.705, wspace=.65, hspace=.65)
    for row, (condition, label, color) in enumerate(base.plotting.SPECS):
        axes = [fig.add_subplot(grid[row, col]) for col in range(5)]
        base.plotting.panels(axes[:4], data[condition], "", color)
        bounds = axes[0].get_position()
        fig.text(.014, bounds.y0+bounds.height/2, label, rotation=90, ha="center", va="center", fontsize=18)
        image = axes[3].images[0]
        image.set_cmap(RDM_CMAP)
        maximum = float(data[condition]["rdms"][2].max())
        image.colorbar.set_ticks([0, maximum/2, maximum])
        image.colorbar.set_ticklabels(["0", f"{maximum/2:.2g}", f"{maximum:.2g}"])
        for column in range(4):
            base.plotting.style.panel(axes[column], chr(ord("e")+5*row+column), x=-.16, y=1.14)
        plot_centroid(axes[4], data[condition]["response"], "MST centroid distance", chr(ord("i")+5*row))
    limits = centroid_limits([means[key] for key in ["v1", "mt_raw", "mt_l2"]])
    bottom = fig.add_gridspec(1, 2, left=.18, right=.85, bottom=.055, top=.195, wspace=.40)
    plot_centroid(fig.add_subplot(bottom[0]), means["v1"], "V1 centroid distance", "o", ylim=limits)
    plot_centroid(fig.add_subplot(bottom[1]), means["mt_l2"], "MT centroid distance (L2 input)", "p", ylim=limits)
    stem = "image_sequence_v1_mt_speed_matched_centered_retrained_full_figure"
    if larger_text:
        if text_scale >= 1.6:
            for ax in fig.axes:
                if ax.get_title() == "MST centroid distance":
                    bounds = ax.get_position()
                    ax.set_position([bounds.x0+.018, bounds.y0, bounds.width, bounds.height])
                for artist in ax.texts:
                    if artist.get_text() in tuple("efghijklmnop"):
                        artist.set_y(1.30)
                    if artist.get_text() in ("e", "i"):
                        artist.set_x(-.24)
        # Include explicitly sized legends, inset colorbars and schematic text.
        fig.canvas.draw()
        for artist in fig.findobj(Text):
            artist.set_fontfamily("Helvetica")
            artist.set_fontsize(artist.get_fontsize()*text_scale)
        fig.canvas.draw()
        visible_text = [artist for artist in fig.findobj(Text)
                        if artist.get_visible() and artist.get_text()]
        resolved_families = sorted({font_manager.get_font(font_manager.findfont(
            artist.get_fontproperties(), fallback_to_default=False)).family_name
            for artist in visible_text})
        if resolved_families != ["Helvetica"]:
            raise ValueError(f"Unexpected figure fonts: {resolved_families}")
        stem += ("_larger_text_helvetica" if np.isclose(text_scale, 1.3)
                 else f"_text{round(100*text_scale)}_helvetica")
        (directory / f"{stem}_style.json").write_text(json.dumps(dict(
            font_family="Helvetica", resolved_font_file=font_path,
            all_visible_text_helvetica=True, text_size_multiplier=text_scale,
            visible_text_count=len(visible_text), source_data_reused=True,
            original_figure_preserved=True), indent=2)+"\n")
    base.savefig(fig, directory, stem)


def protocol_figure(directory):
    with np.load(directory / "frontend_protocol_source.npz") as z:
        angle, speed = z["angles_deg"], z["tested_speeds_px_frame"]
        v1 = z["v1_direction_response"]
        mt_direction, mt_speed = z["mt_direction_response"], z["mt_speed_response"]
    base.plotting.style.setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    fig.subplots_adjust(left=.075, right=.97, bottom=.18, top=.85, wspace=.42)
    for i, (target, color) in enumerate(zip([.25, .5, 1.], ["#222222", "#1B9E77", "#7570B3"])):
        # Example V1 cells are fixed by channel index, not chosen for favorable tuning.
        if i < 3:
            axes[0].plot(*base.plotting.style.closed_curve(angle, v1[0, :, i]), color=color, lw=2.5, label=f"Channel {i}")
        axes[1].plot(*base.plotting.style.closed_curve(angle, mt_direction[i, :, 1+8*i]), color=color,
                      lw=2.5, label=f"{target:g} px/frame")
        axes[2].plot(speed, mt_speed[i, :, 1+8*i], color=color, lw=2.5, label=f"{target:g} px/frame")
    axes[0].set(title="V1 responses to moving gratings", xlabel="Image-motion direction (deg)", ylabel="Response (a.u.)")
    axes[1].set(title="MT direction tuning", xlabel="Image-motion direction (deg)", ylabel="Response (a.u.)")
    axes[2].set(title="MT speed tuning", xlabel="Retinal speed (pixels/frame)", ylabel="Response (a.u.)", xscale="log")
    for letter, ax in zip("abc", axes):
        ax.set_ylim(0, ax.get_ylim()[1]*1.25)
        ax.legend(frameon=False, fontsize=10, loc="upper right")
        base.plotting.style.style_axis(ax)
        base.plotting.style.panel(ax, letter, x=-.15, y=1.13)
    base.savefig(fig, directory, "speed_matched_v1_mt_tuning_validation")


def geometry_source(directory, data, means):
    arrays, rows = {}, []
    for name, response in {**means, **{key: value["response"] for key, value in data.items()}}.items():
        raw, relative = centroid_curves(response)
        arrays[name+"_distance"], arrays[name+"_relative_distance"] = raw, relative
        for i, elevation in enumerate(base.plotting.EL):
            for j, azimuth in enumerate(base.plotting.AZ):
                rows.append(dict(population=name, elevation_deg=elevation, azimuth_deg=azimuth,
                    centroid_distance=raw[i, j], distance_over_ring_mean=relative[i, j]))
    np.savez_compressed(directory / "centroid_source.npz", **arrays,
        azimuth_deg=base.plotting.AZ, elevation_deg=base.plotting.EL)
    pd.DataFrame(rows).to_csv(directory / "centroid_distances.csv", index=False)


def frontend_geometry_figure(directory, means):
    base.plotting.style.setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    fig.subplots_adjust(left=.075, right=.97, bottom=.18, top=.85, wspace=.42)
    limits = centroid_limits([means[key] for key in ["v1", "mt_raw", "mt_l2"]])
    for ax, key, title, letter in zip(axes, ["v1", "mt_raw", "mt_l2"],
        ["V1: local normalization", "MT: local normalization", "MT: local and global L2"], "abc"):
        plot_centroid(ax, means[key], title, letter, ylim=limits)
    base.savefig(fig, directory, "motion_tuned_v1_mt_centroid_geometry")


def activity_audit(directory):
    rows = []
    original = base.OUT_BASE / "time_centered_full_results" / "example_forward_stages.npz"
    sources = [("Retuned", directory / "example_forward_stages.npz")]
    if original.exists():
        sources.insert(0, ("Previous", original))
    for label, source in sources:
        with np.load(source) as z:
            mt = z["mt_pattern"].mean(axis=2)
            v1 = z["v1"]
        energy = (mt**2).sum(axis=(0, 1))
        rows.append(dict(model=label, mt_channels=mt.shape[-1],
            motion_response_median=float(np.median(mt[:, :, 1:])),
            motion_response_mean=float(mt[:, :, 1:].mean()),
            fraction_motion_responses_above_blank=float(np.mean(mt[:, :, 1:] > .1)),
            motion_squared_response_fraction=float(energy[1:].sum()/energy.sum()),
            mean_v1_response=float(v1.mean()), source=str(source)))
    table = pd.DataFrame(rows)
    table.to_csv(directory / "activity_before_after.csv", index=False)
    return table


def main(directory=None, larger_text=False, text_scale=1.3):
    if not np.isfinite(text_scale) or text_scale <= 0:
        raise ValueError("Text scale must be positive and finite")
    directory = directory or base.OUT_BASE / "motion_tuned_centered_retrained"
    configuration = json.loads((directory / "configuration.json").read_text())
    if configuration.get("nominal_speeds_px_frame") != [.25, .5, 1.]:
        raise ValueError("This figure expects the direction-validated 0.25/0.5/1 speed bank")
    data = {}
    for condition, _, _ in base.plotting.SPECS:
        with np.load(directory / condition / "analysis_source.npz") as z:
            data[condition] = dict(response=z["response"], fisher=z["fisher_constant_variance"],
                rdms=z["cosine_rdms"], frame=pd.read_csv(directory / condition / "tuning_summary.csv"))
    with np.load(directory / "evaluation_means.npz") as z:
        means = {key: z[key] for key in ["v1", "mt_raw", "mt_l2"]}
    if larger_text:
        summary_figure(directory, data, means, configuration, larger_text=True, text_scale=text_scale)
        print("Saved larger-text Helvetica figure:", directory, flush=True)
        return
    summary_figure(directory, data, means, configuration)
    protocol_figure(directory)
    geometry_source(directory, data, means)
    frontend_geometry_figure(directory, means)
    activity_comparison = activity_audit(directory)
    audit = pd.read_csv(directory / "independent_fit_audit.csv")
    unit_checks = []
    for name, result in data.items():
        for unit in range(result["response"].shape[1]):
            values = result["response"][:, unit]
            unit_checks.append(dict(population=name, unit=unit,
                mean_response=float(values.mean()), minimum_response=float(values.min()),
                maximum_response=float(values.max()), response_range=float(np.ptp(values)),
                flat_response=bool(np.ptp(values) < 1e-12)))
    pd.DataFrame(unit_checks).to_csv(directory / "model_unit_response_checks.csv", index=False)
    caption = (
        "Stimulus-speed-matched V1-MT processing and newly learned MST populations. "
        "(a) Frames of a 90 x 90 degree, time-centered persistent-dot movie. "
        "(b-c) Actual 28-channel V1 and 25-channel MT responses to that forward movie, averaged "
        "over valid filter times, at 225 matched retinal locations. Numeric colorbars show raw "
        "response values, not independently normalized rows. (d) Actual zero-elevation tuning "
        "responses for the first 64 Uniform-L2 units, selected by fit index and ordered by vector-sum "
        "preferred azimuth; these are responses, not basis weights. (e-i) Uniform-L2 and (j-n) "
        "macaque-statistics models: preferred-azimuth distribution, tuning widths, Fisher metric, "
        "cosine RDM and centroid distance. (o-p) V1 and globally L2-normalized MT centroid geometry. "
        "The released one-scale Simoncelli-Heeger spatial/temporal filters and 28-channel V1 steering "
        "basis are unchanged. V1/MT gain calibration uses a 0.25-pixel/frame reference instead of "
        "1 pixel/frame. The new MT bank contains one static channel plus eight evenly spaced motion "
        "directions at each of 0.25, 0.5 and 1 pixels/frame, covering measurable movie motion. "
        "A 0.0625-pixel/frame candidate was rejected for poor direction selectivity with these "
        "finite temporal filters; all retained motion channels exceed a preferred-versus-opposite "
        "response selectivity index of 0.4 in the fixed-frequency grating protocol. "
        "These choices preceded NMF and were not selected using MST preferred-direction outcomes. "
        "Local divisive normalization and per-movie global MT L2 are retained. "
        f"Both priors are newly trained on {configuration['training']['samples']:,} time-centered "
        f"movies, with {configuration['training']['runs']} fits of 64 units each. Training uses the "
        "same heading priors, scene seeds, translation speeds and small three-axis rotations as "
        "the earlier run, but camera times are now centered in training as well as evaluation. "
        f"Evaluation averages {configuration['training']['eval_textures']} independent scenes per heading, "
        "with zero rotation. Readouts are projections X_MT W^T, not reconstruction coefficients. "
        "Preferred directions use the native 26-heading vector sum and established pole correction. "
        "Widths use circular FWHM and a 27-degree running mean. Fisher metrics use the shared "
        "constant-variance and 7.5-degree circular-smoothing method, normalized jointly across "
        "displayed elevations per population. RDMs are raw cosine distances without z-scoring, "
        "using the manuscript viridis palette and numeric panel-specific colorbars. Euclidean "
        "centroid distances are computed directly in scene-averaged high-dimensional response "
        "space, relative to each elevation ring's 24-heading centroid; plotted curves are divided "
        "by their ring means. V1 has local normalization only, MT includes global L2. "
        "Gray-surround aperture effects remain; this is a reparameterized model, not a literal "
        "default-parameter replication.\n")
    (directory / "caption.md").write_text(caption)
    activity = pd.read_csv(directory / "mt_channel_activity_fraction.csv")
    report = ["# Speed-Matched, Time-Centered V1-MT-NMF", "", caption,
        "## Calibration And Validation", "",
        "The previous top-panel D was a single sparse basis vector; sparsity there was not zero "
        "neural activity. It is replaced by actual model responses. Weak default MT drive was "
        "addressed by matching its velocity bank and the shared V1/MT calibration reference to "
        "measured retinal motion. V1 filters and steering basis were retained, not arbitrarily "
        "retuned to obtain a desired heading distribution. See the separate fixed-spatial-frequency "
        "direction/speed protocol and all-channel validation CSV.", "",
        f"Static-channel squared-response fraction across evaluation: {activity.squared_response_fraction.iloc[0]:.4f}. "
        "This includes baseline and is not an information fraction.", "",
        "## Training", "",
        f"Independent fits audited: {len(audit)}. Iteration-capped fits: "
        f"{int(audit.iteration_capped.sum())}. Maximum iterations increased to "
        f"{configuration['training']['max_iter']}; capped fits are not certified converged. "
        "No fit was removed. Reconstruction errors were independently recomputed with direct sums. "
        "Saved projections were checked against saved evaluation vectors and weights. "
        "Six training examples were regenerated from their recorded scene/motion parameters.", "",
        "## Limits", "",
        "The front-end bank, calibration reference and training trajectory timing changed together; "
        "this is not an isolated causal ablation of any one change. The 51-pixel image and gray "
        "surround still have substantial RF support at the aperture. Agreement with a desired "
        "MSTd preferred distribution is not itself evidence of calibration validity or biological "
        "accuracy. More samples were not tested. Full MATLAB end-to-end parity remains unavailable.", ""]
    (directory / "REPORT.md").write_text("\n".join(report))
    with (directory / "REPORT.md").open("a") as handle:
        handle.write("\n## Actual Forward-Movie Responses\n\n"
            "Same centered scene seed and heading, raw model units. The MT banks have different "
            "channel composition, so these are descriptive population summaries, not paired "
            "single-neuron comparisons. Squared-response fractions are not information fractions.\n\n"
            "| Front end | MT channels | Mean moving-channel response | Median moving-channel response | Moving squared-response fraction |\n"
            "| --- | ---: | ---: | ---: | ---: |\n")
        for row in activity_comparison.itertuples():
            handle.write(f"| {row.model} | {row.mt_channels} | {row.motion_response_mean:.4f} | "
                         f"{row.motion_response_median:.4f} | {row.motion_squared_response_fraction:.4f} |\n")
        if len(activity_comparison) > 1:
            handle.write(f"\nV1 mean response in this same movie was "
                f"{activity_comparison.mean_v1_response.iloc[0]:.4f} before and "
                f"{activity_comparison.mean_v1_response.iloc[-1]:.4f} after recalibration. "
                "The V1 layer was already responding; the weak-drive diagnosis concerns mainly "
                "the default MT velocity bank.\n")
        handle.write(f"\nFlat-response model units (range below 1e-12 over the evaluation grid): "
            f"{sum(row['flat_response'] for row in unit_checks)}/{len(unit_checks)}. "
            "This is a reported diagnostic, not a post-hoc fit/unit selection step.\n")
    print("Saved calibrated full figure:", directory, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--larger-text-helvetica", action="store_true",
                        help="Save only a new full figure with 30 percent larger Helvetica text")
    parser.add_argument("--text-scale", type=float, default=1.3,
                        help="Font-size multiplier relative to the original figure (default: 1.3)")
    args = parser.parse_args()
    main(args.directory, larger_text=args.larger_text_helvetica, text_scale=args.text_scale)
