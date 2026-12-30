#!/usr/bin/env python3
"""Forward/backward MSTd preference and Fisher-information tests by elevation.

The preferred-azimuth analysis follows the existing fixed-elevation plotting
code: within each elevation ring, each neuron's preferred azimuth is the
circular vector sum of its nonnegative responses.  Counts in equal +/-45 deg
sectors around forward (90 deg) and backward (270 deg) are compared with the
same one-sided exact binomial test used by gu2010_mstd_forward_bias_stats.py.

The Fisher-information analysis uses the same constant-noise definition,
7.5-deg circular tuning smoothing, and paired neuron-wise sign-flip test as
real_mstd_fi_forward_backward_stats.py.  The sole FI comparison is the mean
within +/-45-deg windows centered on forward and backward.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from gu2010_mstd_forward_bias_stats import binomial_sf_half, forward_backward_counts
from real_mstd_fi_forward_backward_stats import circular_distance_deg, fisher_unit_contributions
from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix


FORWARD_AZ = 90.0
BACKWARD_AZ = 270.0
FORWARD_COLOR = "#1B9E77"
BACKWARD_COLOR = "#D95F02"
CURVE_COLOR = "#254E70"
HIST_COLOR = "#4C78A8"
ELEVATION_COLORS = {
    -45.0: "#0072B2",
    0.0: "#009E73",
    45.0: "#D55E00",
}


def nearest_index(values: np.ndarray, target: float) -> int:
    return int(np.nanargmin(np.abs(np.asarray(values, float) - float(target))))


def preferred_azimuth_on_ring(responses: np.ndarray, azimuth_deg: np.ndarray) -> np.ndarray:
    """Circular vector-sum preference for an azimuth-by-neuron response matrix."""
    responses = np.maximum(np.nan_to_num(np.asarray(responses, float), nan=0.0), 0.0)
    azimuth_rad = np.deg2rad(np.asarray(azimuth_deg, float) % 360.0)
    vx = np.sum(np.cos(azimuth_rad)[:, None] * responses, axis=0)
    vy = np.sum(np.sin(azimuth_rad)[:, None] * responses, axis=0)
    magnitude = np.hypot(vx, vy)
    preferred = np.mod(np.rad2deg(np.arctan2(vy, vx)), 360.0)
    preferred[magnitude <= 1e-12] = np.nan
    return preferred


def format_elevation(value: float) -> str:
    sign = "+" if value > 0 else ""
    return f"{sign}{value:.0f} deg"


def format_p(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    if value < 1e-4:
        return f"{value:.1e}"
    return f"{value:.4f}"


def format_p_compact(value: float) -> str:
    """Format in-plot p-values compactly for manuscript display."""
    if not np.isfinite(value):
        return "p = n/a"
    if value < 0.001:
        return "p < 0.001"
    return f"p = {value:.2f}"


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Holm family-wise adjustment, preserving NaNs and original order."""
    p_values = np.asarray(p_values, float)
    adjusted = np.full(p_values.shape, np.nan, dtype=float)
    finite_indices = np.flatnonzero(np.isfinite(p_values))
    if finite_indices.size == 0:
        return adjusted
    order = finite_indices[np.argsort(p_values[finite_indices])]
    ranked = p_values[order]
    scaled = (ranked.size - np.arange(ranked.size)) * ranked
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(scaled))
    return adjusted


def signflip_and_bootstrap_batched(
    per_unit_diff: np.ndarray,
    n_iter: int,
    seed: int,
    batch_size: int = 2000,
) -> Dict[str, float]:
    """Memory-bounded version of the established paired sign-flip/bootstrap test."""
    rng = np.random.default_rng(seed)
    diffs = np.asarray(per_unit_diff, float)
    diffs = diffs[np.isfinite(diffs)]
    observed = float(np.sum(diffs))
    n_units = int(diffs.size)
    if n_units == 0:
        return {
            "n_units": 0,
            "observed_diff": np.nan,
            "bootstrap_ci_low": np.nan,
            "bootstrap_ci_high": np.nan,
            "signflip_p_one_sided_forward_gt_backward": np.nan,
            "signflip_p_two_sided": np.nan,
            "null_mean": np.nan,
            "null_sd": np.nan,
        }

    ge_one_sided = 0
    ge_two_sided = 0
    null_sum = 0.0
    null_sum_squares = 0.0
    completed = 0
    while completed < int(n_iter):
        count = min(int(batch_size), int(n_iter) - completed)
        signs = rng.integers(0, 2, size=(count, n_units), dtype=np.int8).astype(float)
        signs = signs * 2.0 - 1.0
        null = np.sum(signs * diffs[None, :], axis=1)
        ge_one_sided += int(np.sum(null >= observed))
        ge_two_sided += int(np.sum(np.abs(null) >= abs(observed)))
        null_sum += float(np.sum(null))
        null_sum_squares += float(np.sum(null * null))
        completed += count

    bootstrap = np.empty(int(n_iter), dtype=float)
    completed = 0
    while completed < int(n_iter):
        count = min(int(batch_size), int(n_iter) - completed)
        indices = rng.integers(0, n_units, size=(count, n_units), dtype=np.int32)
        bootstrap[completed : completed + count] = np.sum(diffs[indices], axis=1)
        completed += count

    null_mean = null_sum / int(n_iter)
    null_variance = max(
        (null_sum_squares - int(n_iter) * null_mean * null_mean) / max(int(n_iter) - 1, 1),
        0.0,
    )
    ci_low, ci_high = np.percentile(bootstrap, [2.5, 97.5])
    return {
        "n_units": n_units,
        "observed_diff": observed,
        "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high),
        "signflip_p_one_sided_forward_gt_backward": float((1 + ge_one_sided) / (int(n_iter) + 1)),
        "signflip_p_two_sided": float((1 + ge_two_sided) / (int(n_iter) + 1)),
        "null_mean": float(null_mean),
        "null_sd": float(np.sqrt(null_variance)),
    }


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 15,
            "axes.titleweight": "normal",
            "axes.linewidth": 0.0,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 12,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.tick_params(axis="both", which="major", width=1.8, length=6, pad=4)
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_figure(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        kwargs = {"dpi": 300} if extension == "png" else {}
        fig.savefig(out_base.with_suffix(f".{extension}"), bbox_inches="tight", **kwargs)
    plt.close(fig)


def preference_results(
    X: np.ndarray,
    az_vals: np.ndarray,
    el_vals: np.ndarray,
    elevations: Iterable[float],
    sector_half_width_deg: float,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    cube = np.asarray(X, float).reshape(len(el_vals), len(az_vals), -1)
    unit_rows = []
    summary_rows = []
    for requested_el in elevations:
        el_idx = nearest_index(el_vals, requested_el)
        elevation = float(el_vals[el_idx])
        preferred = preferred_azimuth_on_ring(cube[el_idx], az_vals)
        n_forward, n_backward, n_overlap = forward_backward_counts(preferred, sector_half_width_deg)
        n_conditional = n_forward + n_backward
        p_value = binomial_sf_half(n_forward, n_conditional)
        for unit_index, azimuth in enumerate(preferred):
            unit_rows.append(
                {
                    "unit_index": unit_index,
                    "elevation_deg": elevation,
                    "preferred_azimuth_deg": azimuth,
                    "in_forward_sector": bool(
                        np.isfinite(azimuth)
                        and circular_distance_deg(np.array([azimuth]), FORWARD_AZ)[0] <= sector_half_width_deg
                    ),
                    "in_backward_sector": bool(
                        np.isfinite(azimuth)
                        and circular_distance_deg(np.array([azimuth]), BACKWARD_AZ)[0] <= sector_half_width_deg
                    ),
                }
            )
        summary_rows.append(
            {
                "elevation_deg": elevation,
                "preference_definition": "circular vector sum within fixed elevation ring",
                "sector_half_width_deg": float(sector_half_width_deg),
                "n_units_with_defined_preference": int(np.isfinite(preferred).sum()),
                "n_forward": n_forward,
                "n_backward": n_backward,
                "n_forward_or_backward": n_conditional,
                "n_overlap_excluded": n_overlap,
                "forward_fraction_conditional": n_forward / n_conditional if n_conditional else np.nan,
                "binomial_p_one_sided_forward_gt_backward": p_value,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary["binomial_p_one_sided_holm_3_elevations"] = holm_adjust(
        summary["binomial_p_one_sided_forward_gt_backward"].to_numpy(float)
    )
    return pd.DataFrame(unit_rows), summary


def plot_preference_results(
    unit_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    elevations: Iterable[float],
    out_base: Path,
) -> None:
    setup_style()
    elevations = list(elevations)
    fig, axes = plt.subplots(
        2,
        len(elevations),
        figsize=(11.2, 7.0),
        sharex="row",
        constrained_layout=False,
        gridspec_kw={"height_ratios": [1.25, 0.85]},
    )
    fig.subplots_adjust(left=0.08, right=0.985, bottom=0.11, top=0.88, wspace=0.28, hspace=0.45)
    bins = np.arange(0.0, 360.0 + 15.0, 15.0)

    for col, requested_el in enumerate(elevations):
        elevation = float(summary_df.iloc[nearest_index(summary_df["elevation_deg"].to_numpy(), requested_el)]["elevation_deg"])
        values = unit_df.loc[np.isclose(unit_df["elevation_deg"], elevation), "preferred_azimuth_deg"].to_numpy(float)
        values = values[np.isfinite(values)]
        summary = summary_df.loc[np.isclose(summary_df["elevation_deg"], elevation)].iloc[0]

        ax_hist = axes[0, col]
        ax_hist.hist(values, bins=bins, color=HIST_COLOR, alpha=0.82, edgecolor="white", linewidth=0.6)
        ax_hist.axvspan(45, 135, color=FORWARD_COLOR, alpha=0.14, lw=0)
        ax_hist.axvspan(225, 315, color=BACKWARD_COLOR, alpha=0.14, lw=0)
        ax_hist.axvline(FORWARD_AZ, color=FORWARD_COLOR, lw=2.0, ls=":")
        ax_hist.axvline(BACKWARD_AZ, color=BACKWARD_COLOR, lw=2.0, ls=":")
        ax_hist.set_title(f"Elevation {format_elevation(elevation)}", pad=10)
        ax_hist.set_xlim(0, 360)
        ax_hist.set_xticks([0, 90, 180, 270, 360])
        ax_hist.set_xlabel("Preferred azimuth (deg)")
        if col == 0:
            ax_hist.set_ylabel("Neuron count")
        style_axis(ax_hist)

        ax_bar = axes[1, col]
        counts = [int(summary["n_forward"]), int(summary["n_backward"])]
        ax_bar.bar([0, 1], counts, color=[FORWARD_COLOR, BACKWARD_COLOR], width=0.62)
        ymax = max(max(counts) * 1.55, 1.0)
        ax_bar.set_ylim(0, ymax)
        ax_bar.set_xticks([0, 1], ["Forward", "Backward"])
        for x, count in enumerate(counts):
            ax_bar.text(x, count + 0.035 * ymax, str(count), ha="center", va="bottom", fontsize=13)
        ax_bar.text(
            0.5,
            0.97,
            f"p value = {format_p(float(summary['binomial_p_one_sided_forward_gt_backward']))}",
            transform=ax_bar.transAxes,
            ha="center",
            va="top",
            fontsize=12.5,
        )
        if col == 0:
            ax_bar.set_ylabel("Neuron count")
        style_axis(ax_bar)

    fig.suptitle("Real MSTd preferred directions: forward vs backward by elevation", y=0.965, fontsize=17)
    save_figure(fig, out_base)


def fisher_results(
    X: np.ndarray,
    az_vals: np.ndarray,
    el_vals: np.ndarray,
    elevations: Iterable[float],
    *,
    window_half_width_deg: float,
    smoothing_sigma_deg: float,
    n_iterations: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    map_kwargs = dict(
        noise_model="const",
        fano=1.0,
        rate_floor_abs=1e-9,
        rate_floor_frac=0.02,
        rectify_for_fi=False,
        tuning_smooth_sigma_deg=float(smoothing_sigma_deg),
    )
    maps = fisher_maps_from_matrix(X, az_vals, el_vals, **map_kwargs)
    contributions = fisher_unit_contributions(X, az_vals, el_vals, **map_kwargs)
    forward_window = circular_distance_deg(az_vals, FORWARD_AZ) <= window_half_width_deg
    backward_window = circular_distance_deg(az_vals, BACKWARD_AZ) <= window_half_width_deg

    curve_rows = []
    unit_rows = []
    summary_rows = []
    for elevation_index, requested_el in enumerate(elevations):
        el_idx = nearest_index(el_vals, requested_el)
        elevation = float(el_vals[el_idx])
        curve = np.asarray(maps["F_azimuth"][el_idx], float)
        unit_fi = np.asarray(contributions["F_azimuth"][el_idx], float)

        window_forward = np.nanmean(unit_fi[forward_window], axis=0)
        window_backward = np.nanmean(unit_fi[backward_window], axis=0)
        comparison = f"window_pm{window_half_width_deg:g}_deg"

        for azimuth, value in zip(az_vals, curve):
            curve_rows.append(
                {"elevation_deg": elevation, "azimuth_deg": float(azimuth), "F_azimuth": float(value)}
            )

        difference = window_forward - window_backward
        stats = signflip_and_bootstrap_batched(
            difference,
            n_iterations,
            seed + elevation_index,
        )
        summary_rows.append(
            {
                "elevation_deg": elevation,
                "comparison": comparison,
                "forward_F_azimuth": float(np.nansum(window_forward)),
                "backward_F_azimuth": float(np.nansum(window_backward)),
                "forward_minus_backward": float(np.nansum(difference)),
                "forward_over_backward": float(np.nansum(window_forward) / np.nansum(window_backward))
                if np.nansum(window_backward) != 0
                else np.nan,
                "window_half_width_deg": float(window_half_width_deg),
                "noise_model": "const",
                "fi_tuning_smooth_sigma_deg": float(smoothing_sigma_deg),
                **stats,
            }
        )
        for unit_index, (forward_value, backward_value, diff_value) in enumerate(
            zip(window_forward, window_backward, difference)
        ):
            unit_rows.append(
                {
                    "unit_index": unit_index,
                    "elevation_deg": elevation,
                    "comparison": comparison,
                    "forward_contribution": float(forward_value),
                    "backward_contribution": float(backward_value),
                    "forward_minus_backward": float(diff_value),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary["signflip_p_one_sided_holm_3_elevations"] = holm_adjust(
        summary["signflip_p_one_sided_forward_gt_backward"].to_numpy(float)
    )
    return pd.DataFrame(curve_rows), pd.DataFrame(unit_rows), summary


def plot_fisher_results(
    curve_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    elevations: Iterable[float],
    window_half_width_deg: float,
    out_base: Path,
    dataset_label: str,
) -> None:
    setup_style()
    elevations = list(elevations)
    fig, axes = plt.subplots(
        2,
        len(elevations),
        figsize=(11.5, 7.5),
        sharex="row",
        sharey="row",
        constrained_layout=False,
        gridspec_kw={"height_ratios": [1.25, 0.9]},
    )
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.11, top=0.88, wspace=0.25, hspace=0.64)
    window_key = f"window_pm{window_half_width_deg:g}_deg"
    global_bar_max = 1.30 * float(
        np.nanmax(summary_df[["forward_F_azimuth", "backward_F_azimuth"]].to_numpy(float))
    )
    if not np.isfinite(global_bar_max) or global_bar_max <= 0:
        global_bar_max = 1.0

    for col, requested_el in enumerate(elevations):
        available = summary_df["elevation_deg"].drop_duplicates().to_numpy(float)
        elevation = float(available[nearest_index(available, requested_el)])
        curve = curve_df.loc[np.isclose(curve_df["elevation_deg"], elevation)].sort_values("azimuth_deg")
        window = summary_df.loc[
            np.isclose(summary_df["elevation_deg"], elevation) & (summary_df["comparison"] == window_key)
        ].iloc[0]

        ax_curve = axes[0, col]
        ax_curve.plot(curve["azimuth_deg"], curve["F_azimuth"], color=CURVE_COLOR, lw=3.0)
        ax_curve.axvspan(90 - window_half_width_deg, 90 + window_half_width_deg, color=FORWARD_COLOR, alpha=0.13, lw=0)
        ax_curve.axvspan(270 - window_half_width_deg, 270 + window_half_width_deg, color=BACKWARD_COLOR, alpha=0.13, lw=0)
        ax_curve.set_title(f"Elevation {format_elevation(elevation)}", pad=10)
        ax_curve.set_xlim(0, 360)
        ax_curve.set_xticks([0, 90, 180, 270, 360])
        ax_curve.set_xlabel("Azimuth (deg)")
        if col == 0:
            ax_curve.set_ylabel("Azimuth FI")
        style_axis(ax_curve)

        ax_bar = axes[1, col]
        values = [window["forward_F_azimuth"], window["backward_F_azimuth"]]
        positions = [0.0, 1.0]
        ax_bar.bar(positions, values, width=0.66, color=[FORWARD_COLOR, BACKWARD_COLOR])
        ax_bar.set_xticks(positions, ["Forward", "Backward"])
        ax_bar.set_ylim(0, global_bar_max)
        ax_bar.text(
            0.5,
            0.91,
            f"p value = {format_p(float(window['signflip_p_one_sided_forward_gt_backward']))}",
            transform=ax_bar.transAxes,
            ha="center",
            va="top",
            fontsize=11.5,
        )
        if col == 0:
            ax_bar.set_ylabel("Azimuth FI")
        style_axis(ax_bar)

    fig.suptitle(
        f"{dataset_label} Fisher information: forward vs backward (+/-{window_half_width_deg:g} deg)",
        y=0.965,
        fontsize=17,
    )
    save_figure(fig, out_base)


def elevation_color(elevation: float, index: int) -> str:
    for key, color in ELEVATION_COLORS.items():
        if np.isclose(float(elevation), key):
            return color
    fallback = ["#0072B2", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
    return fallback[index % len(fallback)]


def plot_all_population_fisher_lines(
    results: list[Tuple[str, pd.DataFrame, pd.DataFrame]],
    elevations: Iterable[float],
    window_half_width_deg: float,
    out_base: Path,
) -> None:
    """Overlay elevation profiles within one panel for each population."""
    setup_style()
    elevations = list(elevations)
    fig, axes = plt.subplots(1, len(results), figsize=(12.8, 4.45), constrained_layout=False)
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.22, top=0.78, wspace=0.29)

    for population_index, (dataset_label, curve_df, summary_df) in enumerate(results):
        ax = axes[population_index]
        ax.axvspan(
            FORWARD_AZ - window_half_width_deg,
            FORWARD_AZ + window_half_width_deg,
            color=FORWARD_COLOR,
            alpha=0.07,
            lw=0,
        )
        ax.axvspan(
            BACKWARD_AZ - window_half_width_deg,
            BACKWARD_AZ + window_half_width_deg,
            color=BACKWARD_COLOR,
            alpha=0.07,
            lw=0,
        )

        for elevation_index, requested_elevation in enumerate(elevations):
            available = curve_df["elevation_deg"].drop_duplicates().to_numpy(float)
            elevation = float(available[nearest_index(available, requested_elevation)])
            color = elevation_color(elevation, elevation_index)
            curve = curve_df.loc[np.isclose(curve_df["elevation_deg"], elevation)].sort_values("azimuth_deg")
            ax.plot(
                curve["azimuth_deg"],
                curve["F_azimuth"],
                color=color,
                lw=3.0,
                label=format_elevation(elevation),
            )

            summary = summary_df.loc[np.isclose(summary_df["elevation_deg"], elevation)].iloc[0]
            ax.text(
                0.50,
                0.96 - 0.09 * elevation_index,
                format_p_compact(float(summary["signflip_p_one_sided_forward_gt_backward"])),
                transform=ax.transAxes,
                color=color,
                ha="center",
                va="top",
                fontsize=9.0,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 0.5},
            )

        ax.set_title(dataset_label, pad=9)
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel("Azimuth (deg)")
        if population_index == 0:
            ax.set_ylabel("Azimuth FI")
        style_axis(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        ncol=len(elevations),
        frameon=False,
        handlelength=2.4,
        columnspacing=2.2,
    )
    fig.suptitle(
        f"Fisher information by elevation; forward vs backward +/-{window_half_width_deg:g} deg windows",
        y=0.965,
        fontsize=17,
    )
    save_figure(fig, out_base)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent.parent
    default_outdir = root / "final_figures_common_run_20260818" / "publication_quality_recent"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=default_outdir / "model_real_combined__Real_MSTd_fisher.npz",
    )
    parser.add_argument(
        "--uniform-l2-input",
        type=Path,
        default=default_outdir / "model_real_combined__Uniform-L2_fisher.npz",
    )
    parser.add_argument(
        "--macaque-input",
        type=Path,
        default=default_outdir / "model_real_combined__Macaque_fisher.npz",
    )
    parser.add_argument("--outdir", type=Path, default=default_outdir)
    parser.add_argument("--elevations", type=float, nargs="+", default=[-45.0, 0.0, 45.0])
    parser.add_argument("--preference-sector-half-width-deg", type=float, default=45.0)
    parser.add_argument("--fi-window-half-width-deg", type=float, default=45.0)
    parser.add_argument("--fi-tuning-smooth-sigma-deg", type=float, default=7.5)
    parser.add_argument("--n-iterations", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20260907)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(args.input, allow_pickle=False) as data:
        az_vals = np.asarray(data["az_vals"], float)
        el_vals = np.asarray(data["el_vals"], float)
        X = np.asarray(data["X"], float)

    resolved_elevations = [float(el_vals[nearest_index(el_vals, value)]) for value in args.elevations]
    if len(set(resolved_elevations)) != len(resolved_elevations):
        raise ValueError(f"Requested elevations resolve to duplicates: {resolved_elevations}")

    args.outdir.mkdir(parents=True, exist_ok=True)
    pref_units, pref_summary = preference_results(
        X,
        az_vals,
        el_vals,
        resolved_elevations,
        float(args.preference_sector_half_width_deg),
    )
    pref_stem = args.outdir / "real_mstd_preferred_forward_backward_by_elevation"
    pref_units.to_csv(pref_stem.with_name(pref_stem.name + "_unit_preferences.csv"), index=False)
    pref_summary.to_csv(pref_stem.with_name(pref_stem.name + "_summary.csv"), index=False)
    plot_preference_results(pref_units, pref_summary, resolved_elevations, pref_stem)

    fi_datasets = [
        ("Real MSTd", args.input, "real_mstd_fi_forward_backward_by_elevation"),
        ("Uniform-L2 model", args.uniform_l2_input, "uniform_l2_model_fi_forward_backward_by_elevation"),
        ("Macaque-statistics model", args.macaque_input, "macaque_statistics_model_fi_forward_backward_by_elevation"),
    ]
    all_fi_summaries = []
    all_fi_curves = []
    plotted_results = []
    print(f"[done] wrote {pref_stem}.(png|pdf|svg)")
    print(pref_summary[["elevation_deg", "n_forward", "n_backward", "binomial_p_one_sided_forward_gt_backward"]].to_string(index=False))
    for dataset_index, (dataset_label, input_path, output_stem) in enumerate(fi_datasets):
        with np.load(input_path, allow_pickle=False) as dataset:
            dataset_az = np.asarray(dataset["az_vals"], float)
            dataset_el = np.asarray(dataset["el_vals"], float)
            dataset_X = np.asarray(dataset["X"], float)
        dataset_elevations = [float(dataset_el[nearest_index(dataset_el, value)]) for value in args.elevations]
        fi_curve, fi_units, fi_summary = fisher_results(
            dataset_X,
            dataset_az,
            dataset_el,
            dataset_elevations,
            window_half_width_deg=float(args.fi_window_half_width_deg),
            smoothing_sigma_deg=float(args.fi_tuning_smooth_sigma_deg),
            n_iterations=int(args.n_iterations),
            seed=int(args.seed) + 100 * dataset_index,
        )
        fi_summary.insert(0, "dataset", dataset_label)
        fi_summary.insert(1, "input", str(input_path))
        fi_units.insert(0, "dataset", dataset_label)
        fi_curve.insert(0, "dataset", dataset_label)
        fi_stem = args.outdir / output_stem
        fi_curve.to_csv(fi_stem.with_name(fi_stem.name + "_curves.csv"), index=False)
        fi_units.to_csv(fi_stem.with_name(fi_stem.name + "_unit_contributions.csv"), index=False)
        fi_summary.to_csv(fi_stem.with_name(fi_stem.name + "_summary.csv"), index=False)
        plot_fisher_results(
            fi_curve,
            fi_summary,
            dataset_elevations,
            float(args.fi_window_half_width_deg),
            fi_stem,
            dataset_label,
        )
        all_fi_summaries.append(fi_summary)
        all_fi_curves.append(fi_curve)
        plotted_results.append((dataset_label, fi_curve, fi_summary))
        print(f"[done] wrote {fi_stem}.(png|pdf|svg)")
        print(
            fi_summary[
                [
                    "elevation_deg",
                    "forward_F_azimuth",
                    "backward_F_azimuth",
                    "signflip_p_one_sided_forward_gt_backward",
                    "signflip_p_one_sided_holm_3_elevations",
                ]
            ].to_string(index=False)
        )
    pd.concat(all_fi_summaries, ignore_index=True).to_csv(
        args.outdir / "fi_forward_backward_window45_by_elevation_all_populations_summary.csv",
        index=False,
    )
    combined_stem = args.outdir / "fi_forward_backward_window45_line_profiles_all_populations"
    pd.concat(all_fi_curves, ignore_index=True).to_csv(
        combined_stem.with_name(combined_stem.name + "_curves.csv"),
        index=False,
    )
    pd.concat(all_fi_summaries, ignore_index=True).to_csv(
        combined_stem.with_name(combined_stem.name + "_pvalues.csv"),
        index=False,
    )
    plot_all_population_fisher_lines(
        plotted_results,
        args.elevations,
        float(args.fi_window_half_width_deg),
        combined_stem,
    )
    print(f"[done] wrote {combined_stem}.(png|pdf|svg)")


if __name__ == "__main__":
    main()
