#!/usr/bin/env python3
"""Publication figure for optic-flow geometry at 0 and +45 deg elevation.

The RDM and Fisher information are loaded from the canonical full-space
optic-flow analysis. Classical MDS is used only to visualize each fixed-
elevation RDM; all FI values come from the original high-dimensional flow
representation.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.manifold import MDS

from real_mstd_1d_geometry_publication import orient_mds


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUTDIR = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
DEFAULT_INPUT = DEFAULT_OUTDIR / "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"
ELEVATIONS = [0.0, 45.0]
ELEVATION_COLORS = {0.0: "#009E73", 45.0: "#D55E00"}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.titleweight": "normal",
            "axes.labelsize": 14,
            "axes.linewidth": 0.0,
            "axes.grid": False,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "lines.linewidth": 3.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def style_axis(ax: plt.Axes, *, equal: bool = False) -> None:
    ax.grid(False)
    ax.tick_params(axis="both", which="major", width=1.7, length=5.5, pad=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if equal:
        ax.set_aspect("equal", adjustable="box")


def save_all(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.argmin(np.abs(np.asarray(values, float) - float(target))))


def ring_slice(matrix: np.ndarray, elevation_index: int, n_azimuths: int) -> np.ndarray:
    start = int(elevation_index) * int(n_azimuths)
    stop = start + int(n_azimuths)
    return np.asarray(matrix[start:stop, start:stop], float)


def classical_mds(distance_matrix: np.ndarray, dimensions: int = 2) -> np.ndarray:
    """Classical MDS using stable double centering without dense matrix products."""
    squared = np.asarray(distance_matrix, float) ** 2
    gram = -0.5 * (
        squared
        - np.mean(squared, axis=1, keepdims=True)
        - np.mean(squared, axis=0, keepdims=True)
        + np.mean(squared)
    )
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    order = np.argsort(eigenvalues)[::-1][:dimensions]
    return eigenvectors[:, order] * np.sqrt(np.maximum(eigenvalues[order], 0.0))[None, :]


def metric_mds(distance_matrix: np.ndarray) -> np.ndarray:
    """Match the metric-MDS settings used in the uploaded legacy figure."""
    model = MDS(
        n_components=2,
        dissimilarity="precomputed",
        metric=True,
        random_state=1005,
        n_init=50,
        max_iter=5000,
        normalized_stress="auto",
    )
    return np.asarray(model.fit_transform(np.asarray(distance_matrix, float)), float)


def legacy_rdm_neighbor_metric(rdm: np.ndarray, step_deg: float) -> np.ndarray:
    """Historical (cosine-distance / angular-step)^2 quantity from the source figure."""
    rdm = np.asarray(rdm, float)
    count = rdm.shape[0]
    next_index = (np.arange(count) + 1) % count
    step_rad = np.deg2rad(float(step_deg))
    return (rdm[np.arange(count), next_index] / step_rad) ** 2


def align_embedding(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Rigidly align source to target without changing MDS distances or scale."""
    source_centered = np.asarray(source, float) - np.mean(source, axis=0, keepdims=True)
    target_centered = np.asarray(target, float) - np.mean(target, axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(source_centered.T @ target_centered)
    return source_centered @ (u @ vt)


def load_geometry(path: Path) -> Tuple[np.ndarray, Dict[float, Dict[str, np.ndarray]], Dict[str, object]]:
    with np.load(path, allow_pickle=False) as data:
        azimuths = np.asarray(data["az_vals"], float)
        elevations_available = np.asarray(data["el_vals"], float)
        full_rdm = np.asarray(data["RDM"], float)
        fisher_azimuth = np.asarray(data["F_azimuth"], float)
        metadata = {
            "noise_model": str(np.asarray(data["noise_model"]).item()),
            "rectify_for_fi": bool(np.asarray(data["rectify_for_fi"]).item()),
            "tuning_smooth_sigma_deg": float(np.asarray(data["tuning_smooth_sigma_deg"]).item()),
        }

    results: Dict[float, Dict[str, np.ndarray]] = {}
    for requested in ELEVATIONS:
        elevation_index = nearest_index(elevations_available, requested)
        actual = float(elevations_available[elevation_index])
        if not np.isclose(actual, requested):
            raise ValueError(f"Requested elevation {requested:g} deg is unavailable; nearest is {actual:g} deg.")
        rdm = ring_slice(full_rdm, elevation_index, len(azimuths))
        results[requested] = {
            "actual_elevation": np.asarray(actual),
            "rdm": rdm,
            "mds_classical": classical_mds(rdm, dimensions=2),
            "mds_metric": metric_mds(rdm),
            "fi_derivative": np.asarray(fisher_azimuth[elevation_index], float),
            "legacy_rdm_metric": legacy_rdm_neighbor_metric(
                rdm,
                float(np.median(np.diff(np.sort(azimuths)))),
            ),
        }

    for key in ["mds_classical", "mds_metric"]:
        results[0.0][key] = orient_mds(results[0.0][key], azimuths)
        results[45.0][key] = align_embedding(results[45.0][key], results[0.0][key])
    return azimuths, results, metadata


def azimuth_ticks(azimuths: np.ndarray) -> Tuple[List[int], List[str]]:
    targets = [0.0, 90.0, 180.0, 270.0]
    indices = [nearest_index(np.mod(azimuths, 360.0), target) for target in targets]
    return indices, [str(int(target)) for target in targets]


def plot_rdm(
    fig: plt.Figure,
    ax: plt.Axes,
    rdm: np.ndarray,
    azimuths: np.ndarray,
    elevation: float,
) -> None:
    vmax = max(float(np.nanmax(rdm)), 1e-12)
    image = ax.imshow(
        rdm,
        origin="lower",
        interpolation="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=vmax,
        aspect="equal",
    )
    ticks, labels = azimuth_ticks(azimuths)
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Azimuth (deg)")
    ax.set_title(f"RDM, elevation = {elevation:+.0f} deg" if elevation else "RDM, elevation = 0 deg", pad=7)
    style_axis(ax, equal=True)

    divider = make_axes_locatable(ax)
    color_axis = divider.append_axes("right", size="4.5%", pad=0.08)
    colorbar = fig.colorbar(image, cax=color_axis)
    colorbar.set_ticks([0.0, vmax])
    colorbar.set_ticklabels(["0", f"{vmax:.2g}"])
    colorbar.ax.tick_params(width=1.2, length=4.0, labelsize=9.5, colors="black", pad=2)
    colorbar.outline.set_visible(False)


def shared_mds_limit(results: Dict[float, Dict[str, np.ndarray]], mds_key: str) -> float:
    maximum = max(float(np.nanmax(np.abs(results[elevation][mds_key]))) for elevation in ELEVATIONS)
    return max(maximum * 1.22, 1e-9)


def plot_mds(
    ax: plt.Axes,
    coordinates: np.ndarray,
    azimuths: np.ndarray,
    elevation: float,
    limit: float,
) -> None:
    coordinates = np.asarray(coordinates, float)
    closed = np.vstack([coordinates, coordinates[0]])
    point_colors = plt.get_cmap("twilight_shifted")(np.mod(azimuths, 360.0) / 360.0)
    ax.plot(closed[:, 0], closed[:, 1], color="#3D4A55", linewidth=2.8, zorder=1)
    ax.scatter(
        coordinates[:, 0],
        coordinates[:, 1],
        c=point_colors,
        s=42,
        edgecolor="white",
        linewidth=0.65,
        zorder=2,
    )
    for heading in [0.0, 90.0, 180.0, 270.0]:
        index = nearest_index(np.mod(azimuths, 360.0), heading)
        point = coordinates[index]
        direction = point / max(float(np.linalg.norm(point)), 1e-12)
        ax.annotate(
            str(int(heading)),
            xy=point,
            xytext=tuple(direction * 8.0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9.5,
            clip_on=False,
        )
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_xlabel("MDS1")
    ax.set_ylabel("MDS2")
    ax.set_title(f"MDS, elevation = {elevation:+.0f} deg" if elevation else "MDS, elevation = 0 deg", pad=7)
    style_axis(ax, equal=True)


def make_figure(
    azimuths: np.ndarray,
    results: Dict[float, Dict[str, np.ndarray]],
    metadata: Dict[str, object],
    out_base: Path,
    *,
    shared_mds_scale: bool,
    methodology: str,
) -> None:
    if methodology == "legacy_rdm_metric":
        mds_key = "mds_metric"
        curve_key = "legacy_rdm_metric"
        curve_title = "Fisher-style RDM metric"
        curve_ylabel = r"$(D_{cos}(\theta,\theta+\Delta\theta)/\Delta\theta)^2$"
        mds_method_label = "metric MDS (seed 1005, 50 initializations)"
    elif methodology == "derivative_fi":
        mds_key = "mds_classical"
        curve_key = "fi_derivative"
        curve_title = "Constant-noise Fisher information"
        curve_ylabel = "Fisher information"
        mds_method_label = "classical MDS"
    else:
        raise ValueError(f"Unknown methodology: {methodology}")

    setup_style()
    figure = plt.figure(figsize=(12.4, 6.4), constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        3,
        width_ratios=[1.0, 1.0, 1.58],
        left=0.07,
        right=0.98,
        bottom=0.12,
        top=0.86,
        wspace=0.34,
        hspace=0.42,
    )

    for column, elevation in enumerate(ELEVATIONS):
        plot_rdm(figure, figure.add_subplot(grid[0, column]), results[elevation]["rdm"], azimuths, elevation)

    for column, elevation in enumerate(ELEVATIONS):
        if shared_mds_scale:
            mds_limit = shared_mds_limit(results, mds_key)
        else:
            mds_limit = max(float(np.nanmax(np.abs(results[elevation][mds_key]))) * 1.22, 1e-9)
        plot_mds(
            figure.add_subplot(grid[1, column]),
            results[elevation][mds_key],
            azimuths,
            elevation,
            mds_limit,
        )

    fisher_container = grid[:, 2].subgridspec(
        3,
        1,
        height_ratios=[0.23, 0.54, 0.23],
        hspace=0.0,
    )
    fisher_axis = figure.add_subplot(fisher_container[1, 0])
    for elevation in ELEVATIONS:
        fisher_axis.plot(
            azimuths,
            results[elevation][curve_key],
            color=ELEVATION_COLORS[elevation],
            label=f"{elevation:+.0f} deg" if elevation else "0 deg",
        )
    fisher_axis.set_xlim(0.0, 360.0)
    fisher_axis.set_ylim(bottom=0.0)
    fisher_axis.set_xticks([0, 90, 180, 270, 360])
    fisher_axis.set_xlabel("Azimuth (deg)")
    fisher_axis.set_ylabel(curve_ylabel)
    fisher_axis.set_title(curve_title, pad=8)
    fisher_axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 0.93), handlelength=2.2)
    style_axis(fisher_axis)

    figure.suptitle("Optic-flow geometry", fontsize=18, fontweight="normal", y=0.97)
    save_all(figure, out_base)

    source_arrays = {
        "azimuth_deg": np.asarray(azimuths, float),
        "elevations_deg": np.asarray(ELEVATIONS, float),
        "rdm_stack": np.stack([results[elevation]["rdm"] for elevation in ELEVATIONS]),
        "mds_stack": np.stack([results[elevation][mds_key] for elevation in ELEVATIONS]),
        "curve_stack": np.stack([results[elevation][curve_key] for elevation in ELEVATIONS]),
        "rdm_metric": np.asarray("cosine"),
        "noise_model": np.asarray(metadata["noise_model"]),
        "rectify_for_fi": np.asarray(metadata["rectify_for_fi"]),
        "fi_tuning_smooth_sigma_deg": np.asarray(metadata["tuning_smooth_sigma_deg"]),
        "methodology": np.asarray(methodology),
        "curve_definition": np.asarray(curve_title),
        "mds_method": np.asarray(f"{mds_method_label}; +45 deg rigidly aligned to 0 deg without scaling"),
        "shared_mds_axis_scale": np.asarray(shared_mds_scale),
    }
    np.savez_compressed(out_base.with_suffix(".npz"), **source_arrays)

    table_rows = []
    for elevation in ELEVATIONS:
        for index, azimuth in enumerate(azimuths):
            table_rows.append(
                {
                    "elevation_deg": elevation,
                    "azimuth_deg": azimuth,
                    "methodology": methodology,
                    "metric_value": results[elevation][curve_key][index],
                    "mds1": results[elevation][mds_key][index, 0],
                    "mds2": results[elevation][mds_key][index, 1],
                }
            )
    pd.DataFrame(table_rows).to_csv(out_base.with_name(out_base.name + "_curves.csv"), index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--output-prefix", default="optic_flow_rdm_mds_fisher_elevations_0_45")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    azimuths, results, metadata = load_geometry(args.input)
    for methodology in ["legacy_rdm_metric", "derivative_fi"]:
        for scale_suffix, shared_scale in [("shared_mds_scale", True), ("independent_mds_scale", False)]:
            out_base = args.outdir / f"{args.output_prefix}_{methodology}_{scale_suffix}"
            make_figure(
                azimuths,
                results,
                metadata,
                out_base,
                shared_mds_scale=shared_scale,
                methodology=methodology,
            )
            print(f"[done] wrote {out_base}.(png|pdf|svg|npz) and source CSV")


if __name__ == "__main__":
    main()
