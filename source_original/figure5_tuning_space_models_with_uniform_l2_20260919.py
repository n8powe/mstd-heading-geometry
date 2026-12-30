#!/usr/bin/env python3
"""Reproduce Figure 5 with Uniform-L2 included and explicit RDM color scales."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import pdist, squareform

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
OUT = PUB / "reworked_manuscript_figures"

sys.path.insert(0, str(SCRIPT_DIR))
import reworked_manuscript_figures as rw  # noqa: E402


MODEL_SPECS = [
    ("Macaque", "MacaqueFlow", "#D95F02"),
    ("Uniform-L2", "NormUniformFlow", "#1B9E77"),
    ("Uniform", "UnnormUniformFlow", "#7570B3"),
    ("Noise", "NoiseFlow", "#555555"),
]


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


def direct_response_rdm(rdm: dict[str, np.ndarray], metric: str) -> dict[str, np.ndarray]:
    X = np.asarray(rdm["X"], float)
    return {
        **rdm,
        "RDM": squareform(pdist(X, metric=metric)),
    }


def plot_preferred_heading_scatter(ax: plt.Axes, frame: pd.DataFrame, title: str, color: str) -> dict[str, float]:
    az = frame.PD_az_plot_deg.to_numpy(float) % 360.0
    el = frame.PD_el_plot_deg.to_numpy(float)
    ok = np.isfinite(az) & np.isfinite(el)
    ax.scatter(
        az[ok],
        el[ok],
        s=24,
        color=color,
        alpha=0.48,
        edgecolor="white",
        linewidth=0.35,
        rasterized=True,
    )
    ax.axhline(0, color="0.55", lw=1.1, ls=":")
    ax.axvline(90, color="0.55", lw=1.1, ls=":")
    ax.axvline(270, color="0.55", lw=1.1, ls=":")
    ax.set(
        xlim=(0, 360),
        ylim=(-90, 90),
        xticks=[0, 90, 180, 270, 360],
        yticks=[-90, -45, 0, 45, 90],
        xlabel="Preferred azimuth (deg)",
        ylabel="Preferred elevation (deg)",
    )
    ax.set_title(title)
    rw.style_axis(ax)
    return {
        "n_preferred_heading_scatter": int(np.sum(ok)),
        "preferred_elevation_mean": float(np.nanmean(el[ok])) if np.any(ok) else np.nan,
        "preferred_elevation_sd": float(np.nanstd(el[ok], ddof=1)) if np.sum(ok) > 1 else np.nan,
    }


def plot_model_column(
    fig: plt.Figure,
    axes: list[plt.Axes],
    frame: pd.DataFrame,
    width_frame: pd.DataFrame,
    fisher: dict[str, np.ndarray],
    rdm0: dict[str, np.ndarray],
    rdm45: dict[str, np.ndarray],
    title: str,
    color: str,
    *,
    show_ylabels: bool,
    show_fi_legend: bool,
    rdm_metric_label: str,
    preferred_panel: str = "density",
) -> dict[str, float]:
    if preferred_panel == "density":
        preferred_summary = {}
        rw.plot_pd(axes[0], frame.PD_az_plot_deg.to_numpy(float), title=title, color=color)
    elif preferred_panel == "scatter":
        preferred_summary = plot_preferred_heading_scatter(axes[0], frame, title, color)
    else:
        raise ValueError(f"Unknown preferred_panel {preferred_panel!r}")
    rw.plot_width(axes[1], width_frame, color=color)

    az = np.asarray(fisher["az_vals"], float)
    elevations = np.asarray(fisher["el_vals"], float)
    fisher_az = np.asarray(fisher["F_azimuth"], float)
    scale = max(float(np.nanmax(fisher_az[np.argmin(abs(elevations - elevation))])) for elevation in [-45, 0, 45])
    for elevation in [-45, 0, 45]:
        axes[2].plot(
            az,
            fisher_az[np.argmin(abs(elevations - elevation))] / scale,
            lw=2.8,
            color=rw.EL_COLORS[float(elevation)],
            label=f"{elevation:+g} deg",
        )
    axes[2].set(
        xlim=(0, 360),
        ylim=(0, 1.08),
        xticks=[0, 90, 180, 270, 360],
        xlabel="Azimuth (deg)",
        ylabel="Normalized FI" if show_ylabels else "",
    )
    axes[2].set_title("Fisher information")
    rw.style_axis(axes[2])
    if show_fi_legend:
        axes[2].legend(
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            fontsize=8.8,
            handlelength=1.4,
            columnspacing=0.85,
        )

    vmax = max(float(np.nanmax(rdm0["RDM"])), float(np.nanmax(rdm45["RDM"])))
    im0 = rw.draw_rdm(axes[3], rdm0, "RDM, 0 deg", vmax=vmax, show_y=show_ylabels)
    im45 = rw.draw_rdm(axes[4], rdm45, "RDM, +45 deg", vmax=vmax, show_y=show_ylabels)
    cb = fig.colorbar(
        im45,
        ax=[axes[3], axes[4]],
        orientation="vertical",
        fraction=0.035,
        pad=0.026,
        ticks=[0, vmax],
    )
    cb.ax.set_yticklabels(["0", f"{vmax:.2f}"])
    cb.ax.tick_params(labelsize=9.5, length=3, width=1.0, pad=3)
    cb.outline.set_visible(False)
    cb.set_label(rdm_metric_label, fontsize=10.5, labelpad=5)
    if not show_ylabels:
        for axis in axes:
            axis.set_ylabel("")
    return {
        **preferred_summary,
        "rdm_shared_vmax": vmax,
        "rdm0_max": float(np.nanmax(rdm0["RDM"])),
        "rdm45_max": float(np.nanmax(rdm45["RDM"])),
        "rdm0_mean": float(np.nanmean(rdm0["RDM"])),
        "rdm45_mean": float(np.nanmean(rdm45["RDM"])),
        "rdm0_median": float(np.nanmedian(rdm0["RDM"])),
        "rdm45_median": float(np.nanmedian(rdm45["RDM"])),
        "fisher_normalization_scale": scale,
    }


def circular_spline_argmax_azimuth(
    azimuths_deg: np.ndarray,
    responses_by_az_unit: np.ndarray,
    *,
    dense_step_deg: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Argmax azimuth from a periodic cubic spline fit to each unit's ring tuning."""
    az = np.asarray(azimuths_deg, float) % 360.0
    order = np.argsort(az)
    az_sorted = az[order]
    responses = np.asarray(responses_by_az_unit, float)[order]
    dense_az = np.arange(0.0, 360.0, float(dense_step_deg))
    argmax_az = np.full(responses.shape[1], np.nan, dtype=float)
    argmax_value = np.full(responses.shape[1], np.nan, dtype=float)
    for unit_idx in range(responses.shape[1]):
        y = responses[:, unit_idx]
        ok = np.isfinite(y)
        if np.sum(ok) < 4:
            continue
        x_ok = az_sorted[ok]
        y_ok = y[ok]
        if np.nanmax(y_ok) - np.nanmin(y_ok) <= 1e-12:
            argmax_az[unit_idx] = float(x_ok[0] % 360.0)
            argmax_value[unit_idx] = float(y_ok[0])
            continue
        x_ext = np.r_[x_ok, x_ok[0] + 360.0]
        y_ext = np.r_[y_ok, y_ok[0]]
        try:
            spline = CubicSpline(x_ext, y_ext, bc_type="periodic")
            y_dense = spline(dense_az)
        except ValueError:
            y_dense = np.interp(dense_az, x_ext, y_ext, period=360.0)
        imax = int(np.nanargmax(y_dense))
        argmax_az[unit_idx] = float(dense_az[imax] % 360.0)
        argmax_value[unit_idx] = float(y_dense[imax])
    return argmax_az, argmax_value


def width_frame_with_argmax_el0(
    frame: pd.DataFrame,
    fisher: dict[str, np.ndarray],
    model_name: str,
    *,
    use_spline: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a frame whose width x-coordinate is argmax azimuth at 0 elevation."""
    az = np.asarray(fisher["az_vals"], float) % 360.0
    el = np.asarray(fisher["el_vals"], float)
    X = np.asarray(fisher["X"], float)
    expected_rows = len(el) * len(az)
    if X.shape[0] != expected_rows:
        raise ValueError(f"{model_name}: expected {expected_rows} stimulus rows, found {X.shape[0]}")
    cube = X.reshape(len(el), len(az), X.shape[1])
    el0_idx = int(np.argmin(np.abs(el)))
    responses = cube[el0_idx]
    if use_spline:
        argmax_az, argmax_value = circular_spline_argmax_azimuth(az, responses)
    else:
        argmax_idx = np.full(responses.shape[1], -1, dtype=int)
        for unit_idx in range(responses.shape[1]):
            curve = responses[:, unit_idx]
            if np.isfinite(curve).any():
                argmax_idx[unit_idx] = int(np.nanargmax(curve))
        argmax_az = np.full(responses.shape[1], np.nan, dtype=float)
        ok = argmax_idx >= 0
        argmax_az[ok] = az[argmax_idx[ok]]
        argmax_value = np.full(responses.shape[1], np.nan, dtype=float)
        argmax_value[ok] = responses[argmax_idx[ok], np.flatnonzero(ok)]

    out = frame.copy()
    original = out.PD_az_plot_deg.to_numpy(float) % 360.0
    ids = pd.to_numeric(out["NeuronID"], errors="coerce").to_numpy()
    mapped = np.full(len(out), np.nan, dtype=float)
    for row_idx, unit_id in enumerate(ids):
        if np.isfinite(unit_id):
            unit = int(unit_id)
            if 0 <= unit < len(argmax_az):
                mapped[row_idx] = argmax_az[unit]
    out["PD_az_plot_deg_vector_sum_original"] = original
    out["PD_az_plot_deg"] = mapped
    out["width_preferred_azimuth_method"] = (
        "argmax_0_elevation_periodic_cubic_spline"
        if use_spline else
        "argmax_0_elevation_native_grid"
    )

    assignments = pd.DataFrame(
        {
            "model": model_name,
            "NeuronID": out["NeuronID"].to_numpy(),
            "width_azimuth_argmax_0_elevation_deg": mapped,
            "vector_sum_preferred_azimuth_deg": original,
            "FWHM_width_deg": out["FWHM_width_deg"].to_numpy(float),
            "argmax_response_0_elevation": [
                argmax_value[int(unit_id)] if np.isfinite(unit_id) and 0 <= int(unit_id) < len(argmax_value) else np.nan
                for unit_id in ids
            ],
            "argmax_method": out["width_preferred_azimuth_method"].iloc[0],
        }
    )
    return out, assignments


def make_figure(
    *,
    rdm_mode: str = "cosine",
    preferred_panel: str = "density",
    width_preferred_azimuth: str = "vector_sum",
) -> None:
    rw.setup_style()
    if rdm_mode == "cached":
        metric_label = "z-scored cosine distance"
        stem = "figure5_tuning_space_models_with_uniform_l2_rdm_colorbars"
    elif rdm_mode == "euclidean":
        metric_label = "Euclidean distance"
        stem = "figure5_tuning_space_models_with_uniform_l2_euclidean_rdm_colorbars"
    elif rdm_mode == "cosine":
        metric_label = "Cosine distance"
        stem = "figure5_tuning_space_models_with_uniform_l2_cosine_nozscore_rdm_colorbars"
    else:
        raise ValueError(f"Unknown rdm_mode {rdm_mode!r}")
    if preferred_panel == "scatter":
        stem = stem + "_preferred_2d_scatter"
    elif preferred_panel != "density":
        raise ValueError(f"Unknown preferred_panel {preferred_panel!r}")
    if width_preferred_azimuth == "argmax_el0":
        stem = stem + "_width_argmax_el0"
    elif width_preferred_azimuth == "argmax_el0_spline":
        stem = stem + "_width_argmax_el0_spline"
    elif width_preferred_azimuth != "vector_sum":
        raise ValueError(f"Unknown width_preferred_azimuth {width_preferred_azimuth!r}")
    frames = rw.load_frames([key for _name, key, _color in MODEL_SPECS])
    fig, axes = plt.subplots(5, 4, figsize=(15.9, 17.5))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.055, top=0.965, wspace=0.42, hspace=0.58)

    summary_rows = []
    assignment_rows = []
    for col, (name, key, color) in enumerate(MODEL_SPECS):
        fisher = rw.load_fisher_summary(PUB, key)
        width_frame = frames[key]
        if width_preferred_azimuth in {"argmax_el0", "argmax_el0_spline"}:
            width_frame, assignments = width_frame_with_argmax_el0(
                frames[key],
                fisher,
                name,
                use_spline=(width_preferred_azimuth == "argmax_el0_spline"),
            )
            assignment_rows.append(assignments)
        rdm0 = rw.load_rdm_summary(PUB, key, 0)
        rdm45 = rw.load_rdm_summary(PUB, key, 45)
        if rdm_mode in {"euclidean", "cosine"}:
            rdm0 = direct_response_rdm(rdm0, rdm_mode)
            rdm45 = direct_response_rdm(rdm45, rdm_mode)
        summary = plot_model_column(
            fig,
            list(axes[:, col]),
            frames[key],
            width_frame,
            fisher,
            rdm0,
            rdm45,
            name,
            color,
            show_ylabels=(col == 0),
            show_fi_legend=(col == 0),
            rdm_metric_label=metric_label,
            preferred_panel=preferred_panel,
        )
        summary_rows.append({
            "model": name,
            "key": key,
            "rdm_mode": rdm_mode,
            "width_preferred_azimuth": width_preferred_azimuth,
            **summary,
        })

    panel_labels = list("ABCDEFGHIJKLMNOPQRST")
    for label, ax in zip(panel_labels, axes.ravel(order="C")):
        ax.text(-0.16, 1.13, label, transform=ax.transAxes, fontsize=17,
                fontweight="bold", va="top", ha="left")

    base = save(fig, stem)
    pd.DataFrame(summary_rows).to_csv(base.with_name(base.name + "_summary.csv"), index=False)
    if assignment_rows:
        pd.concat(assignment_rows, ignore_index=True).to_csv(
            base.with_name(base.name + "_width_argmax_assignments.csv"),
            index=False,
        )
    print(f"[saved] {base.with_suffix('.png')}")


if __name__ == "__main__":
    make_figure(rdm_mode="cosine")
