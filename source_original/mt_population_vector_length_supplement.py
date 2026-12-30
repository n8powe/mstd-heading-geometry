#!/usr/bin/env python3
"""Quantify the MT population-vector norm before/after manuscript normalization."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mstd-mt-vector-length-mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mst_pipeline_beyeler_norm import BeyelerMTModel, az_el_to_vector, generate_optic_flow
from mean_population_activity_with_mt_panels import setup_style, style_axis

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "final_figures_common_run_20260818/publication_quality_recent/reworked_manuscript_figures/lowercase_panel_labels_20261021"
STEM = "si_mt_population_vector_length_by_heading"


def calculate():
    azimuth = np.arange(0.0, 360.0, 1.0)
    raw_model = BeyelerMTModel(num_dirs=8, speeds=[2, 4, 8, 16, 32], norm_mode="none")
    normalized_model = BeyelerMTModel(num_dirs=8, speeds=[2, 4, 8, 16, 32], norm_mode="l2_global")
    flows, raw, normalized = [], [], []
    for az in azimuth:
        flow = generate_optic_flow(
            v=az_el_to_vector(az, 0.0, magnitude=4.0), w=np.zeros(3),
            grid_size=(15, 15), focal_length=16, depth_planes=[2, 4, 8, 16, 32],
            add_noise=False,
        )
        flows.append(flow)
        raw.append(raw_model(flow).reshape(-1))
        normalized.append(normalized_model(flow).reshape(-1))
    flows, raw, normalized = map(np.asarray, (flows, raw, normalized))
    raw_length = np.linalg.norm(raw, axis=1)
    normalized_length = np.linalg.norm(normalized, axis=1)
    assert raw.shape == normalized.shape == (360, 9000)
    np.testing.assert_allclose(normalized, raw / (raw_length[:, None] + 1e-12), rtol=1e-13)
    np.testing.assert_allclose(normalized_length, 1.0, atol=1e-12)
    # Check expansion/contraction using the generator's own image-plane coordinates.
    yy, xx = np.meshgrid(np.arange(15), np.arange(15), indexing="ij")
    radial = np.stack([xx - 7.5, yy - 7.5], axis=-1)
    radial_scores = np.sum(flows * radial[None, :, :, :], axis=(1, 2, 3))
    assert radial_scores[90] > 0 and radial_scores[270] < 0
    ratio = float(raw_length[[0, 180]].mean() / raw_length[[90, 270]].mean())
    return azimuth, flows, raw, normalized, raw_length, normalized_length, radial_scores, ratio


def make_figure(azimuth, raw_length, normalized_length, ratio):
    setup_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.83, bottom=0.25, wspace=0.38)
    ticks = [0, 90, 180, 270, 360]
    ticklabels = ["0\nRight", "90\nForward", "180\nLeft", "270\nBackward", "360\nRight"]
    for ax, values, title, color, letter in zip(
        axes, [raw_length, normalized_length], ["Unnormalized MT", "L2-normalized MT"],
        ["#7570B3", "#1B9E77"], ["a", "b"],
    ):
        ax.plot(np.r_[azimuth, 360.0], np.r_[values, values[0]], color=color, lw=3.2)
        sample = np.arange(0, 360, 45)
        ax.scatter(azimuth[sample], values[sample], s=42, color=color,
                   edgecolors="white", linewidths=0.7, zorder=3)
        ax.set(xlim=(0, 360), xticks=ticks, xlabel="Heading azimuth (deg)", title=title)
        ax.set_xticklabels(ticklabels)
        ax.set_ylabel("MT population-vector length\n" + ("(model units)" if letter == "a" else "(unit norm)"))
        style_axis(ax)
        ax.text(-0.15, 1.17, letter, transform=ax.transAxes,
                fontsize=17, fontweight="normal", va="top")
    axes[0].set_ylim(0, float(raw_length.max()) * 1.38)
    axes[0].text(0.5, 0.96, f"Lateral / forward–backward = {ratio:.2f}",
                 ha="center", va="top", transform=axes[0].transAxes, fontsize=11.5)
    axes[1].set_ylim(0, 1.38)
    axes[1].set_yticks([0, 0.5, 1.0])
    axes[1].text(0.5, 0.96, "Unit length by construction", ha="center", va="top",
                 transform=axes[1].transAxes, fontsize=11.5)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{STEM}.{ext}", dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    az, flow, raw, norm, raw_length, norm_length, radial_scores, ratio = calculate()
    make_figure(az, raw_length, norm_length, ratio)
    pd.DataFrame({"azimuth_deg": az, "elevation_deg": np.zeros_like(az),
                  "mt_unnormalized_l2_length": raw_length,
                  "mt_normalized_l2_length": norm_length,
                  "flow_sum_squared_velocity": np.sum(flow ** 2, axis=(1, 2, 3)),
                  "flow_radial_expansion_score": radial_scores}).to_csv(
                      OUT / f"{STEM}_source_data.csv", index=False)
    np.savez_compressed(OUT / f"{STEM}_source_data.npz", azimuth_deg=az,
                        elevation_deg=np.zeros_like(az), optic_flow_xy=flow,
                        mt_unnormalized=raw, mt_l2_normalized=norm,
                        unnormalized_vector_length=raw_length, normalized_vector_length=norm_length)
    source = Path(__import__("mst_pipeline_beyeler_norm").__file__).resolve()
    summary = {"model_source": str(source), "model_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
               "population_length_definition": "sqrt(sum_i response_i(theta)^2); no centering or per-neuron rescaling",
               "normalization": "raw_response / (L2(raw_response) + 1e-12)",
               "azimuth_step_deg": 1, "elevation_deg": 0, "n_mt_features": 9000,
               "flow": {"grid_size": [15, 15], "focal_length": 16, "depth_planes": [2, 4, 8, 16, 32],
                        "translation_speed": 4, "rotation": [0, 0, 0], "noise": False},
               "mt": {"n_directions": 8, "speeds": [2, 4, 8, 16, 32], "dir_gain": 4.5,
                      "sigma_log": 1.16, "s0": 0.33},
               "cardinal_lengths": {str(a): float(raw_length[a]) for a in [0, 90, 180, 270]},
               "lateral_over_fore_aft_ratio": ratio,
               "normalized_length_max_absolute_error_from_one": float(np.max(np.abs(norm_length - 1))),
               "convention_check": "90 deg produces expansion; 270 deg contraction; 0/180 are lateral",
               "inference": "Deterministic model calculation; no p-value, smoothing, interpolation, or model retraining.",
               "scope": "Uses the manuscript's legacy flow/MT implementation, not a new corrected-camera model."}
    (OUT / f"{STEM}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    caption = (
        "Supplementary Figure XX | MT population-vector length depends on heading before normalization. "
        "(a) Euclidean length of the unnormalized 9,000-dimensional MT response vector for "
        "translation at zero elevation. Lateral headings (0 and 180 degrees) produce larger population "
        f"vectors than forward and backward headings (90 and 270 degrees; ratio of cardinal-pair means, {ratio:.2f}). "
        "(b) Global L2 normalization divides each stimulus-evoked population vector by its own length, "
        "making the length one at every heading while retaining its direction in MT activity space. "
        "Curves are direct model evaluations at 1-degree increments; dots mark 45-degree samples. "
        "Speed, scene depths, retinal sampling, and MT tuning parameters are identical between panels; "
        "no interpolation or fitted curve is used. Population-vector length is not distance to the "
        "manifold centroid, summed activity, or mean activity. This figure quantifies the normalization "
        "step, not its downstream fit to neural data.\n"
    )
    (OUT / f"{STEM}_caption.md").write_text(caption)
    print(json.dumps({"figure": str(OUT / f"{STEM}.png"), "cardinal_lengths": summary["cardinal_lengths"],
                      "lateral_over_fore_aft_ratio": ratio}, indent=2))


if __name__ == "__main__":
    main()
