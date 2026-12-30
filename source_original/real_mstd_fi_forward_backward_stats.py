#!/usr/bin/env python3
"""
Test whether real MSTd population Fisher information is larger at forward
azimuth (90 deg) than backward azimuth (270 deg).

This uses the saved response matrix from model_real_combined__Real_MSTd_fisher.npz.
For the default const-noise FI used in the publication figure, each neuron has a
paired contribution to azimuth FI at 90 and 270:

    contribution_i(az) = dR_i/daz ** 2

The primary test is a paired sign-flip test over neurons on the mean FI within
a symmetric window around 90 deg minus the mean FI within a symmetric window
around 270 deg. A bootstrap over neurons gives a confidence interval for the
population FI difference. The point estimate at exactly 90 vs 270 is also saved
for reference.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fullspace_2d_fisher_flow_mt_model_real_mstd import (
    circular_azimuth_derivative,
    elevation_derivative,
    fisher_maps_from_matrix,
    infer_uniform_step,
    response_variance,
    smooth_azimuth_tuning_cube,
)


def nearest_index(vals: np.ndarray, target: float) -> int:
    vals = np.asarray(vals, float)
    return int(np.nanargmin(np.abs(vals - float(target))))


def circular_distance_deg(vals: np.ndarray, center: float) -> np.ndarray:
    return np.abs(((np.asarray(vals, float) - float(center) + 180.0) % 360.0) - 180.0)


def fisher_unit_contributions(
    X: np.ndarray,
    az_vals: np.ndarray,
    el_vals: np.ndarray,
    *,
    noise_model: str,
    fano: float,
    rate_floor_abs: float,
    rate_floor_frac: float,
    rectify_for_fi: bool,
    tuning_smooth_sigma_deg: float,
) -> Dict[str, np.ndarray]:
    A = len(az_vals)
    E = len(el_vals)
    X = np.asarray(X, float)
    cube = X.reshape(E, A, X.shape[1])
    cube = np.where(np.isfinite(cube), cube, np.nanmean(cube, axis=(0, 1), keepdims=True))
    if rectify_for_fi:
        cube = np.maximum(cube, 0.0)

    az_step = infer_uniform_step(np.asarray(az_vals, float), fallback=15.0)
    cube = smooth_azimuth_tuning_cube(cube, np.asarray(az_vals, float), tuning_smooth_sigma_deg)
    d_az = circular_azimuth_derivative(cube, az_step)
    d_el = elevation_derivative(cube, np.asarray(el_vals, float))
    var = np.maximum(
        response_variance(cube, noise_model, fano, rate_floor_abs, rate_floor_frac),
        1e-12,
    )
    return {
        "F_azimuth": (d_az * d_az) / var,
        "F_elevation": (d_el * d_el) / var,
    }


def signflip_and_bootstrap(
    per_unit_diff: np.ndarray,
    n_iter: int,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    diffs = np.asarray(per_unit_diff, float)
    diffs = diffs[np.isfinite(diffs)]
    observed = float(np.sum(diffs))
    n_units = int(diffs.size)

    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_iter), n_units), replace=True)
    null = np.sum(signs * diffs[None, :], axis=1)
    p_one_sided = float((1 + np.sum(null >= observed)) / (int(n_iter) + 1))
    p_two_sided = float((1 + np.sum(np.abs(null) >= abs(observed))) / (int(n_iter) + 1))

    boot_idx = rng.integers(0, n_units, size=(int(n_iter), n_units))
    boot = np.sum(diffs[boot_idx], axis=1)
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    return {
        "n_units": n_units,
        "observed_diff": observed,
        "bootstrap_ci_low": float(ci_low),
        "bootstrap_ci_high": float(ci_high),
        "signflip_p_one_sided_forward_gt_backward": p_one_sided,
        "signflip_p_two_sided": p_two_sided,
        "null_mean": float(np.mean(null)),
        "null_sd": float(np.std(null, ddof=1)),
    }


def set_publication_style() -> None:
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.labelsize": 16,
        "axes.linewidth": 2.0,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 13,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax) -> None:
    ax.tick_params(axis="both", which="major", width=1.8, length=7, pad=4)
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)


def format_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def plot_result(
    out_base: Path,
    az_vals: np.ndarray,
    fi_curve: np.ndarray,
    forward_value: float,
    backward_value: float,
    point_forward_value: float,
    point_backward_value: float,
    stats: Dict[str, float],
    target_el: float,
    target_forward_az: float,
    target_backward_az: float,
    window_half_width_deg: float,
    comparison_title: str,
    diff_label: str,
    shade_window: bool,
) -> None:
    set_publication_style()
    fig = plt.figure(figsize=(8.8, 4.85), constrained_layout=False)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 0.85], left=0.09, right=0.98, top=0.80, bottom=0.27, wspace=0.36)
    ax_curve = fig.add_subplot(gs[0, 0])
    ax_bar = fig.add_subplot(gs[0, 1])

    ax_curve.plot(az_vals, fi_curve, color="#254e70", lw=3.0)
    if shade_window:
        ax_curve.axvspan(
            target_forward_az - window_half_width_deg,
            target_forward_az + window_half_width_deg,
            color="#1b9e77", alpha=0.14, lw=0,
        )
        ax_curve.axvspan(
            target_backward_az - window_half_width_deg,
            target_backward_az + window_half_width_deg,
            color="#d95f02", alpha=0.14, lw=0,
        )
    ax_curve.scatter([target_forward_az, target_backward_az], [point_forward_value, point_backward_value],
                     s=65, color=["#1b9e77", "#d95f02"], zorder=3)
    for x, label in [(target_forward_az, "forward"), (target_backward_az, "backward")]:
        ax_curve.axvline(x, color="0.25", lw=1.6, ls="--", alpha=0.55)
        ax_curve.text(x, np.nanmax(fi_curve) * 0.96, label, ha="center", va="top", fontsize=13)
    ax_curve.set_xlim(0, 360)
    ax_curve.set_xticks([0, 90, 180, 270, 360])
    ax_curve.set_xlabel("Azimuth (deg)")
    ax_curve.set_ylabel("Azimuth FI")
    ax_curve.set_title(f"Real MSTd FI at elevation {target_el:.0f} deg")
    ax_curve.grid(axis="y", alpha=0.18, linewidth=0.8)
    style_axis(ax_curve)

    ax_bar.bar([0, 1], [forward_value, backward_value], color=["#1b9e77", "#d95f02"], width=0.65)
    ax_bar.set_xticks([0, 1])
    ax_bar.set_xticklabels(["Forward", "Backward"], rotation=25, ha="right")
    ax_bar.set_ylabel("Azimuth FI")
    ax_bar.set_title(comparison_title)
    ymax = max(forward_value, backward_value) * 1.45
    ax_bar.set_ylim(0, ymax)
    ax_bar.text(0, forward_value + ymax * 0.035, f"{forward_value:.2f}", ha="center", va="bottom", fontsize=14)
    ax_bar.text(1, backward_value + ymax * 0.035, f"{backward_value:.2f}", ha="center", va="bottom", fontsize=14)
    ax_bar.text(
        0.5, ymax * 0.96,
        f"p value = {format_p(stats['signflip_p_one_sided_forward_gt_backward'])}",
        ha="center", va="top", fontsize=13,
    )
    style_axis(ax_bar)

    fig.text(
        0.09, 0.055,
        f"Paired sign-flip over neurons; {diff_label} = {stats['observed_diff']:.2f}, "
        f"bootstrap 95% CI [{stats['bootstrap_ci_low']:.2f}, {stats['bootstrap_ci_high']:.2f}]",
        ha="left", va="bottom", fontsize=13,
    )
    fig.suptitle("Real MSTd Fisher information: forward vs backward", fontsize=18, fontweight="bold", y=0.965)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=here.parent / "final_figures_common_run_20260818" / "publication_quality_recent" / "model_real_combined__Real_MSTd_fisher.npz")
    p.add_argument("--outdir", type=Path, default=here.parent / "final_figures_common_run_20260818" / "publication_quality_recent")
    p.add_argument("--out-stem", type=str, default="real_mstd_fi_forward_backward_stats")
    p.add_argument("--target-el", type=float, default=0.0)
    p.add_argument("--forward-az", type=float, default=90.0)
    p.add_argument("--backward-az", type=float, default=270.0)
    p.add_argument("--window-half-width-deg", type=float, default=45.0)
    p.add_argument("--noise-model", type=str, default="const", choices=["const", "poisson"])
    p.add_argument("--fi-fano", type=float, default=1.0)
    p.add_argument("--rate-floor-abs", type=float, default=1e-9)
    p.add_argument("--rate-floor-frac", type=float, default=0.02)
    p.add_argument("--rectify-for-fi", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fi-tuning-smooth-sigma-deg", type=float, default=7.5)
    p.add_argument("--n-iterations", type=int, default=100000)
    p.add_argument("--seed", type=int, default=20260820)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.input)
    az_vals = np.asarray(data["az_vals"], float)
    el_vals = np.asarray(data["el_vals"], float)
    X = np.asarray(data["X"], float)

    maps = fisher_maps_from_matrix(
        X,
        az_vals,
        el_vals,
        noise_model=args.noise_model,
        fano=float(args.fi_fano),
        rate_floor_abs=float(args.rate_floor_abs),
        rate_floor_frac=float(args.rate_floor_frac),
        rectify_for_fi=bool(args.rectify_for_fi),
        tuning_smooth_sigma_deg=float(args.fi_tuning_smooth_sigma_deg),
    )
    unit_contrib = fisher_unit_contributions(
        X,
        az_vals,
        el_vals,
        noise_model=args.noise_model,
        fano=float(args.fi_fano),
        rate_floor_abs=float(args.rate_floor_abs),
        rate_floor_frac=float(args.rate_floor_frac),
        rectify_for_fi=bool(args.rectify_for_fi),
        tuning_smooth_sigma_deg=float(args.fi_tuning_smooth_sigma_deg),
    )

    el_idx = nearest_index(el_vals, args.target_el)
    fwd_idx = nearest_index(az_vals, args.forward_az)
    back_idx = nearest_index(az_vals, args.backward_az)
    target_el = float(el_vals[el_idx])
    forward_az = float(az_vals[fwd_idx])
    backward_az = float(az_vals[back_idx])

    fwd_window = circular_distance_deg(az_vals, forward_az) <= float(args.window_half_width_deg)
    back_window = circular_distance_deg(az_vals, backward_az) <= float(args.window_half_width_deg)
    forward_value = float(np.nanmean(maps["F_azimuth"][el_idx, fwd_window]))
    backward_value = float(np.nanmean(maps["F_azimuth"][el_idx, back_window]))
    point_forward_value = float(maps["F_azimuth"][el_idx, fwd_idx])
    point_backward_value = float(maps["F_azimuth"][el_idx, back_idx])
    per_unit_diff_window = (
        np.nanmean(unit_contrib["F_azimuth"][el_idx, fwd_window, :], axis=0)
        - np.nanmean(unit_contrib["F_azimuth"][el_idx, back_window, :], axis=0)
    )
    per_unit_diff_point = (
        unit_contrib["F_azimuth"][el_idx, fwd_idx, :]
        - unit_contrib["F_azimuth"][el_idx, back_idx, :]
    )
    stats_window = signflip_and_bootstrap(per_unit_diff_window, args.n_iterations, args.seed)
    stats_point = signflip_and_bootstrap(per_unit_diff_point, args.n_iterations, args.seed + 1)

    args.outdir.mkdir(parents=True, exist_ok=True)
    window_stem = f"{args.out_stem}_window{int(round(args.window_half_width_deg))}"
    point_stem = f"{args.out_stem}_point90v270"
    out_base_window = args.outdir / window_stem
    out_base_point = args.outdir / point_stem
    plot_result(
        out_base_window,
        az_vals,
        maps["F_azimuth"][el_idx],
        forward_value,
        backward_value,
        point_forward_value,
        point_backward_value,
        stats_window,
        target_el,
        forward_az,
        backward_az,
        float(args.window_half_width_deg),
        comparison_title=f"+/-{args.window_half_width_deg:.0f} deg mean",
        diff_label="window-mean diff",
        shade_window=True,
    )
    plot_result(
        out_base_point,
        az_vals,
        maps["F_azimuth"][el_idx],
        point_forward_value,
        point_backward_value,
        point_forward_value,
        point_backward_value,
        stats_point,
        target_el,
        forward_az,
        backward_az,
        float(args.window_half_width_deg),
        comparison_title="90 vs 270 deg",
        diff_label="point diff",
        shade_window=False,
    )

    common_summary = {
        "input": str(args.input),
        "target_elevation_deg": target_el,
        "forward_azimuth_deg": forward_az,
        "backward_azimuth_deg": backward_az,
        "window_half_width_deg": float(args.window_half_width_deg),
        "forward_window_mean_F_azimuth": forward_value,
        "backward_window_mean_F_azimuth": backward_value,
        "forward_point_F_azimuth": point_forward_value,
        "backward_point_F_azimuth": point_backward_value,
        "noise_model": args.noise_model,
        "rectify_for_fi": bool(args.rectify_for_fi),
        "fi_tuning_smooth_sigma_deg": float(args.fi_tuning_smooth_sigma_deg),
    }
    summary_rows = [
        {
            **common_summary,
            "comparison": "window_mean",
            "figure_stem": window_stem,
            "forward_F_azimuth": forward_value,
            "backward_F_azimuth": backward_value,
            "forward_minus_backward": forward_value - backward_value,
            "forward_over_backward": forward_value / backward_value if backward_value != 0 else np.nan,
            **stats_window,
        },
        {
            **common_summary,
            "comparison": "point_90_vs_270",
            "figure_stem": point_stem,
            "forward_F_azimuth": point_forward_value,
            "backward_F_azimuth": point_backward_value,
            "forward_minus_backward": point_forward_value - point_backward_value,
            "forward_over_backward": point_forward_value / point_backward_value if point_backward_value != 0 else np.nan,
            **stats_point,
        },
    ]
    pd.DataFrame(summary_rows).to_csv(args.outdir / f"{args.out_stem}_summary.csv", index=False)
    pd.DataFrame({
        "unit_index": np.arange(per_unit_diff_window.size),
        "forward_window_mean_contribution": np.nanmean(unit_contrib["F_azimuth"][el_idx, fwd_window, :], axis=0),
        "backward_window_mean_contribution": np.nanmean(unit_contrib["F_azimuth"][el_idx, back_window, :], axis=0),
        "forward_point_contribution": unit_contrib["F_azimuth"][el_idx, fwd_idx, :],
        "backward_point_contribution": unit_contrib["F_azimuth"][el_idx, back_idx, :],
        "window_forward_minus_backward": per_unit_diff_window,
        "point_forward_minus_backward": per_unit_diff_point,
    }).to_csv(args.outdir / f"{args.out_stem}_unit_contributions.csv", index=False)

    print(f"[done] wrote {out_base_window.with_suffix('.png')}")
    print(f"[done] wrote {out_base_point.with_suffix('.png')}")
    print(
        f"Forward window F_az={forward_value:.6g}, backward window F_az={backward_value:.6g}, "
        f"diff={forward_value - backward_value:.6g}, "
        f"one-sided sign-flip p={stats_window['signflip_p_one_sided_forward_gt_backward']:.6g}, "
        f"two-sided p={stats_window['signflip_p_two_sided']:.6g}"
    )
    print(
        f"Forward point F_az={point_forward_value:.6g}, backward point F_az={point_backward_value:.6g}, "
        f"diff={point_forward_value - point_backward_value:.6g}, "
        f"one-sided sign-flip p={stats_point['signflip_p_one_sided_forward_gt_backward']:.6g}, "
        f"two-sided p={stats_point['signflip_p_two_sided']:.6g}"
    )


if __name__ == "__main__":
    main()
