#!/usr/bin/env python3
"""Mean activity across azimuth with MT normalized/unnormalized comparison panels."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fullgrid_rdm_mds_models_flow_mt_allinone import build_mt_features, build_stim_grid
from rdm_activity_skewness_followup_figures import (
    load_response_npz,
    response_grid,
    unit_normalize_grid,
)


ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
OUT = PUB / "reworked_manuscript_figures"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "axes.titleweight": "normal",
        "axes.linewidth": 1.8,
        "xtick.labelsize": 12.5,
        "ytick.labelsize": 12.5,
        "legend.fontsize": 11.5,
        "lines.linewidth": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.8)
    ax.tick_params(direction="out", width=1.7, length=6, pad=4)


def panel(ax: plt.Axes, label: str, x: float = -0.15, y: float = 1.08) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=17, fontweight="normal", color="0.12")


def panel_inside(ax: plt.Axes, label: str) -> None:
    ax.text(0.035, 0.94, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=17, fontweight="normal", color="0.12",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.5})


def save_all(fig: plt.Figure, stem: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    for ext in ("png", "pdf", "svg"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return base


def closed_curve(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return np.r_[x, 360.0], np.r_[y, y[0]]


def model_mstd_curves() -> tuple[list[dict], pd.DataFrame]:
    datasets = [
        ("Uniform-L2", "Uniform-L2", "#1B9E77"),
        ("Macaque", "Macaque", "#E7298A"),
        ("Uniform", "Uniform", "#7570B3"),
        ("MSTd neurons", "Real_MSTd", "#D95F02"),
    ]
    rows = []
    curves = []
    for label, key, color in datasets:
        data = load_response_npz(PUB, key)
        normalized = unit_normalize_grid(response_grid(data))
        elevations = np.asarray(data["el_vals"], float)
        azimuths = np.asarray(data["az_vals"], float)
        elevation_index = int(np.argmin(np.abs(elevations)))
        curve = np.nanmean(normalized[elevation_index], axis=1)
        curve = curve / (np.nanmean(curve) + 1e-12)
        curves.append({
            "label": label,
            "key": key,
            "color": color,
            "azimuths": azimuths,
            "curve": curve,
            "elevation": float(elevations[elevation_index]),
        })
        rows.extend({
            "panel": "model_mstd",
            "population": label,
            "azimuth_deg": float(az),
            "elevation_deg": float(elevations[elevation_index]),
            "mean_activity_relative_to_azimuth_mean": float(value),
        } for az, value in zip(azimuths, curve))
    return curves, pd.DataFrame(rows)


def mt_mean_curve(norm_mode: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    stim_az, stim_el, az_vals, el_vals = build_stim_grid(
        az_step=15.0,
        el_step=45.0,
        el_min=-90.0,
        el_max=90.0,
    )
    X = build_mt_features(
        stim_az,
        stim_el,
        grid_size=(15, 15),
        focal_length=16.0,
        depth_planes=[2.0, 4.0, 8.0, 16.0, 32.0],
        speed=4.0,
        mt_num_dirs=8,
        mt_speeds=[2.0, 4.0, 8.0, 16.0, 32.0],
        mt_norm=norm_mode,
    )
    R = X.reshape(len(el_vals), len(az_vals), -1)
    elevation_index = int(np.argmin(np.abs(el_vals)))
    curve = np.nanmean(R[elevation_index], axis=1)
    rows = []
    for az, value in zip(az_vals, curve):
        rows.append({
            "panel": f"mt_{norm_mode}",
            "population": f"MT {norm_mode}",
            "azimuth_deg": float(az),
            "elevation_deg": float(el_vals[elevation_index]),
            "raw_mean_activity": float(value),
            "mean_activity_relative_to_azimuth_mean": float(value / (np.nanmean(curve) + 1e-12)),
            "n_features": int(R.shape[-1]),
        })
    return az_vals, curve, pd.DataFrame(rows)


def plot() -> Path:
    setup_style()
    model_curves, source_rows = model_mstd_curves()
    mt_norm_az, mt_norm_curve, mt_norm_rows = mt_mean_curve("l2_global")
    mt_raw_az, mt_raw_curve, mt_raw_rows = mt_mean_curve("none")

    fig = plt.figure(figsize=(12.2, 5.5))
    gs = fig.add_gridspec(
        2, 2,
        width_ratios=[1.65, 1.0],
        height_ratios=[1, 1],
        left=0.075,
        right=0.965,
        bottom=0.14,
        top=0.90,
        wspace=0.38,
        hspace=0.55,
    )
    ax_left = fig.add_subplot(gs[:, 0])
    ax_mt_norm = fig.add_subplot(gs[0, 1])
    ax_mt_raw = fig.add_subplot(gs[1, 1], sharex=ax_mt_norm)

    for item in model_curves:
        x, y = closed_curve(item["azimuths"], item["curve"])
        ax_left.plot(x, y, color=item["color"], lw=3.1, label=item["label"])
    ax_left.set(
        xlim=(0, 360),
        xticks=[0, 90, 180, 270, 360],
        xlabel="Azimuth at 0 elevation (deg)",
        ylabel="Mean activity (relative mean)",
        title="Mean population activity",
    )
    style_axis(ax_left)
    ax_left.legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5),
                   handlelength=2.4, labelspacing=0.65)
    panel(ax_left, "A", x=-0.11)

    for ax, az, curve, title, color in [
        (ax_mt_norm, mt_norm_az, mt_norm_curve, "Normalized MT model", "#4C78A8"),
        (ax_mt_raw, mt_raw_az, mt_raw_curve, "Unnormalized MT model", "#2C6DB2"),
    ]:
        x, y = closed_curve(az, curve)
        ax.plot(x, y, color=color, lw=3.1)
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_ylabel("Mean MT\nactivity")
        ax.set_title(title, pad=7)
        style_axis(ax)
        ypad = 0.08 * (np.nanmax(curve) - np.nanmin(curve) + 1e-12)
        ax.set_ylim(max(0.0, float(np.nanmin(curve) - ypad)), float(np.nanmax(curve) + ypad))
    ax_mt_norm.tick_params(labelbottom=False)
    ax_mt_raw.set_xlabel("Azimuth at 0 elevation (deg)")
    panel_inside(ax_mt_norm, "B")
    panel_inside(ax_mt_raw, "C")

    base = save_all(fig, "mean_population_activity_with_mt_normalized_unnormalized")
    pd.concat([source_rows, mt_norm_rows, mt_raw_rows], ignore_index=True).to_csv(
        base.with_name(base.name + "_source_data.csv"),
        index=False,
    )
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        mt_normalized_azimuth_deg=mt_norm_az,
        mt_normalized_raw_mean_activity=mt_norm_curve,
        mt_unnormalized_azimuth_deg=mt_raw_az,
        mt_unnormalized_raw_mean_activity=mt_raw_curve,
    )
    return base


if __name__ == "__main__":
    out = plot()
    print(f"[saved] {out.with_suffix('.png')}")
