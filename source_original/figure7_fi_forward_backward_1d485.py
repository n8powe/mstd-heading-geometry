#!/usr/bin/env python3
"""Figure 7 variant using Gu 2010 1D MSTd Fisher information.

The original Figure 7 pools FI over -45, 0, and +45 deg elevation from the
Gu 2006 3D dataset. This variant uses the 485-neuron Gu 2010 azimuth-only
Vision Only dataset for the neural panel and compares it with 0-elevation
model FI curves.
"""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
OUT = PUB / "reworked_manuscript_figures"

sys.path.insert(0, str(SCRIPT_DIR))
import reworked_manuscript_figures as rw  # noqa: E402
from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix  # noqa: E402
from real_mstd_fi_forward_backward_stats import circular_distance_deg, fisher_unit_contributions  # noqa: E402
from real_mstd_forward_backward_by_elevation import signflip_and_bootstrap_batched  # noqa: E402


def save(fig: plt.Figure, stem: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            base.with_suffix(f".{ext}"),
            dpi=300 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.08,
        )
    plt.close(fig)
    return base


def p_text(p_value: float) -> str:
    if p_value < 0.001:
        return "p < 0.001"
    if p_value < 0.01:
        return f"p = {p_value:.3f}"
    return f"p = {p_value:.2f}"


def plot_curve_panel(
    ax: plt.Axes,
    azimuth: np.ndarray,
    curve: np.ndarray,
    title: str,
    panel_label: str,
    p_value: float,
    *,
    ylabel: str = "",
) -> None:
    ax.plot(azimuth, curve, color="#254E70", lw=3.0)
    ax.axvspan(45, 135, color="#1B9E77", alpha=0.10, lw=0)
    ax.axvspan(225, 315, color="#D95F02", alpha=0.10, lw=0)
    rw.mark_fb(ax)
    ax.set(
        xlim=(0, 360),
        ylim=(0, 1.06),
        xticks=[0, 90, 180, 270, 360],
        xlabel="Azimuth (deg)",
        ylabel=ylabel,
    )
    ax.set_title(title)
    rw.style_axis(ax)
    rw.panel(ax, panel_label, fontweight="normal")
    ax.text(
        0.50,
        0.94,
        p_text(float(p_value)),
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
    )


def load_1d_mstd_panel() -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    curve_path = PUB / "mstd_1d_azimuth_vision_only_pd_width_fi_interpolated_poisson_cardinal_only_fi_curve.csv"
    stats_path = PUB / "mstd_1d_azimuth_vision_only_pd_width_fi_interpolated_poisson_cardinal_only_statistics.csv"
    curve = pd.read_csv(curve_path)
    stats = pd.read_csv(stats_path).iloc[0].to_dict()
    return (
        curve["azimuth_deg"].to_numpy(float),
        curve["normalized_FI"].to_numpy(float),
        {
            "population": "MSTd population",
            "forward_mean": float(stats["forward_mean_sum"]),
            "backward_mean": float(stats["backward_mean_sum"]),
            "n_units": int(stats["n_units"]),
            "observed_diff": float(stats["observed_diff"]),
            "bootstrap_ci_low": float(stats["bootstrap_ci_low"]),
            "bootstrap_ci_high": float(stats["bootstrap_ci_high"]),
            "signflip_p_one_sided_forward_gt_backward": float(stats["signflip_p_one_sided_forward_gt_backward"]),
            "signflip_p_two_sided": float(stats["signflip_p_two_sided"]),
            "null_mean": float(stats["null_mean"]),
            "null_sd": float(stats["null_sd"]),
            "elevations": "0",
            "window_half_width_deg": float(stats["window_half_width_deg"]),
            "smoothing_sigma_deg": float(stats["smoothing_sigma_deg"]),
            "noise_model": str(stats["noise_model"]),
            "source_curve": str(curve_path),
            "source_statistics": str(stats_path),
        },
    )


def model_panel(key: str, label: str, seed: int, n_iter: int) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    z = np.load(PUB / f"model_real_combined__{key}_fisher.npz")
    az = np.asarray(z["az_vals"], float)
    els = np.asarray(z["el_vals"], float)
    X = np.asarray(z["X"], float)
    el_index = [int(np.argmin(np.abs(els - 0.0)))]
    kw = dict(
        noise_model="const",
        fano=1.0,
        rate_floor_abs=1e-9,
        rate_floor_frac=0.02,
        rectify_for_fi=False,
        tuning_smooth_sigma_deg=7.5,
    )
    maps = fisher_maps_from_matrix(X, az, els, **kw)
    units = fisher_unit_contributions(X, az, els, **kw)["F_azimuth"]
    raw_curve = np.nanmean(maps["F_azimuth"][el_index], axis=0)
    curve = raw_curve / max(float(np.nanmax(raw_curve)), 1e-12)
    forward = circular_distance_deg(az, 90) <= 45
    backward = circular_distance_deg(az, 270) <= 45
    unit_idx = np.arange(units.shape[2])
    per_forward = np.nanmean(units[np.ix_(el_index, forward, unit_idx)], axis=(0, 1))
    per_backward = np.nanmean(units[np.ix_(el_index, backward, unit_idx)], axis=(0, 1))
    stats = signflip_and_bootstrap_batched(per_forward - per_backward, n_iter, seed)
    return az, curve, {
        "population": label,
        "forward_mean": float(np.nansum(per_forward)),
        "backward_mean": float(np.nansum(per_backward)),
        **stats,
        "elevations": "0",
        "window_half_width_deg": 45.0,
        "smoothing_sigma_deg": 7.5,
        "noise_model": "constant variance",
        "source": str(PUB / f"model_real_combined__{key}_fisher.npz"),
    }


def make_figure(n_iter: int = 100000) -> Path:
    rw.setup_style()
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.45))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.82, wspace=0.34)

    panels = [
        (*load_1d_mstd_panel(), "A"),
        (*model_panel("Macaque", "Macaque-statistics model", 20260930, n_iter), "B"),
        (*model_panel("Uniform-L2", "Uniform-L2 model", 20260929, n_iter), "C"),
    ]

    curves = []
    summaries = []
    for i, (azimuth, curve, stats, panel_label) in enumerate(panels):
        plot_curve_panel(
            axes[i],
            azimuth,
            curve,
            stats["population"],
            panel_label,
            stats["signflip_p_one_sided_forward_gt_backward"],
            ylabel="FI at 0 elevation" if i == 0 else "",
        )
        summaries.append(stats)
        curves.extend(
            {
                "population": stats["population"],
                "azimuth_deg": float(az),
                "normalized_FI": float(val),
                "elevation_deg": 0.0,
            }
            for az, val in zip(azimuth, curve)
        )

    base = save(fig, "figure7_fi_forward_backward_1d485_0_elevation")
    pd.DataFrame(summaries).to_csv(base.with_name(base.name + "_statistics.csv"), index=False)
    pd.DataFrame(curves).to_csv(base.with_name(base.name + "_curves.csv"), index=False)
    return base


if __name__ == "__main__":
    path = make_figure()
    print(f"[saved] {path.with_suffix('.png')}")
