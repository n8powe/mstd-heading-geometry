#!/usr/bin/env python3
"""
Test whether Gu et al. 2010 MSTd preferred directions are biased toward
forward headings in the current convention.

Current convention:
  0 deg = lateral right, 90 deg = forward, 270 deg = backward

Primary test:
  Count neurons in equal-width forward and backward sectors and run a one-sided
  exact binomial test on the conditional counts:
      H0: P(forward sector | forward or backward sector) = 0.5
      H1: P(forward sector | forward or backward sector) > 0.5

Complementary test:
  Use every neuron by projecting preferred directions onto the forward-backward
  axis, cos(theta - 90 deg), and sign-flip the projections. This tests whether
  the mean forward-backward projection is greater than zero without selecting a
  sector width.
"""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import Tuple

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from combined_pd_widths_publication import load_dataset_frame
from gu2010_mstd_widths_publication import load_gu_widths, sanitize_name


def circular_distance_deg(values: np.ndarray, center: float) -> np.ndarray:
    return np.abs(((np.asarray(values, float) - center + 180.0) % 360.0) - 180.0)


def binomial_sf_half(k: int, n: int) -> float:
    """Exact P[X >= k] for X ~ Binomial(n, 0.5), computed in log space."""
    if n <= 0:
        return float("nan")
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    log_terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                 for i in range(k, n + 1)]
    max_log = max(log_terms)
    prob = math.exp(max_log - n * math.log(2.0)) * sum(math.exp(t - max_log) for t in log_terms)
    return min(1.0, prob)


def forward_backward_counts(azimuth_deg: np.ndarray, half_width_deg: float) -> Tuple[int, int, int]:
    az = np.asarray(azimuth_deg, float) % 360.0
    forward = circular_distance_deg(az, 90.0) <= float(half_width_deg)
    backward = circular_distance_deg(az, 270.0) <= float(half_width_deg)
    # The default and sensitivity range keep sectors non-overlapping. This guard
    # keeps the function well defined for wider exploratory windows.
    overlap = forward & backward
    forward = forward & ~overlap
    backward = backward & ~overlap
    return int(forward.sum()), int(backward.sum()), int(overlap.sum())


def sector_sensitivity(azimuth_deg: np.ndarray, widths: np.ndarray) -> pd.DataFrame:
    rows = []
    for half_width in widths:
        n_forward, n_backward, n_overlap = forward_backward_counts(azimuth_deg, half_width)
        n_total = n_forward + n_backward
        p_one_sided = binomial_sf_half(n_forward, n_total) if n_total else float("nan")
        rows.append({
            "half_width_deg": float(half_width),
            "sector_width_deg": float(2.0 * half_width),
            "n_forward": n_forward,
            "n_backward": n_backward,
            "n_forward_or_backward": n_total,
            "n_overlap_excluded": n_overlap,
            "forward_fraction_conditional": n_forward / n_total if n_total else float("nan"),
            "binomial_p_one_sided_forward_gt_backward": p_one_sided,
        })
    return pd.DataFrame(rows)


def projection_signflip_test(azimuth_deg: np.ndarray, n_perm: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    projection = np.cos(np.deg2rad(np.asarray(azimuth_deg, float) - 90.0))
    projection = projection[np.isfinite(projection)]
    observed = float(np.mean(projection))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_perm), projection.size), replace=True)
    null = (signs * np.abs(projection)).mean(axis=1)
    p_one_sided = float((1 + np.sum(null >= observed)) / (int(n_perm) + 1))

    boot_idx = rng.integers(0, projection.size, size=(int(n_perm), projection.size))
    boot = projection[boot_idx].mean(axis=1)
    ci = np.percentile(boot, [2.5, 97.5])
    return {
        "forward_projection_mean": observed,
        "forward_projection_ci_low": float(ci[0]),
        "forward_projection_ci_high": float(ci[1]),
        "forward_projection_signflip_p_one_sided": p_one_sided,
        "n_neurons": int(projection.size),
    }


def set_publication_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.titleweight": "normal",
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
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(2.0)


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return "n/a"
    if p < 1e-4:
        return f"{p:.1e}"
    return f"{p:.4f}"


def p_label(p: float) -> str:
    if not np.isfinite(p):
        return "p = n/a"
    if p < 0.0001:
        return "p < 0.0001"
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}" if p < 0.01 else f"p = {p:.2f}"


def population_stats(azimuth_deg: np.ndarray, half_width_deg: float, n_perm: int, seed: int) -> dict:
    sensitivity = sector_sensitivity(azimuth_deg, np.asarray([half_width_deg], float)).iloc[0].to_dict()
    return {
        "n_neurons": int(np.isfinite(azimuth_deg).sum()),
        "primary_half_width_deg": float(half_width_deg),
        **sensitivity,
        **projection_signflip_test(azimuth_deg, n_perm, seed),
    }


def load_model_preferred_azimuths(root_outdir: Path, key: str, filename: str) -> np.ndarray:
    widths_dir = root_outdir.parent / "widths_inputG"
    frame = load_dataset_frame(widths_dir, key, filename, stim_label="VISUAL", baseline_subtract="none")
    return frame["PD_az_plot_deg"].to_numpy(float)


def plot_forward_bias(
    azimuth_deg: np.ndarray,
    sensitivity: pd.DataFrame,
    out_base: Path,
    primary_half_width_deg: float,
    *,
    model_populations: list[tuple[str, np.ndarray]] | None = None,
    n_permutations: int = 50000,
    seed: int = 20260820,
    panel_start: str = "A",
) -> None:
    set_publication_style()
    populations = [("MSTd", np.asarray(azimuth_deg, float))]
    if model_populations:
        populations.extend((label, np.asarray(values, float)) for label, values in model_populations)

    stats_rows = [
        {"population": label, **population_stats(values, primary_half_width_deg, n_permutations, seed + i)}
        for i, (label, values) in enumerate(populations)
    ]

    fig = plt.figure(figsize=(13.8, 4.55), constrained_layout=False)
    gs = fig.add_gridspec(
        1, 3,
        left=0.065, right=0.985, bottom=0.17, top=0.82, wspace=0.34
    )
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]

    bins = np.arange(0.0, 361.0, 15.0)
    hist_color = "#577590"
    forward_color = "#1b9e77"
    backward_color = "#d95f02"

    for ax_index, (ax, (label, values), stats) in enumerate(zip(axes, populations, stats_rows)):
        counts, _edges = np.histogram(values[np.isfinite(values)] % 360, bins=bins)
        ymax = max(float(np.nanmax(counts)) * 1.34, 1.0)
        ax.hist(values, bins=bins, color=hist_color, alpha=0.72, edgecolor="white", linewidth=0.7)
        ax.axvspan(90.0 - primary_half_width_deg, 90.0 + primary_half_width_deg,
                   color=forward_color, alpha=0.18, lw=0)
        ax.axvspan(270.0 - primary_half_width_deg, 270.0 + primary_half_width_deg,
                   color=backward_color, alpha=0.18, lw=0)
        for x in (90.0, 270.0):
            ax.axvline(x, color="0.2", lw=1.6, ls="--", alpha=0.55)
        ax.set_xlim(0, 360)
        ax.set_ylim(0, ymax)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel("Preferred azimuth (deg)")
        if ax_index == 0:
            ax.set_ylabel("Unit count")
        ax.set_title(label)
        style_axis(ax)
        ax.text(-0.16, 1.13, chr(ord(panel_start) + ax_index), transform=ax.transAxes,
                ha="left", va="top", fontsize=17, fontweight="normal", clip_on=False)

        n_forward = int(stats["n_forward"])
        n_backward = int(stats["n_backward"])
        binom_p = float(stats["binomial_p_one_sided_forward_gt_backward"])
        sign_p = float(stats["forward_projection_signflip_p_one_sided"])
        stat_text = (
            f"Forward: {n_forward}\n"
            f"Backward: {n_backward}\n"
            f"Binomial {p_label(binom_p)}\n"
            f"Sign-flip {p_label(sign_p)}"
        )
        ax.text(
            0.965, 0.965, stat_text,
            transform=ax.transAxes,
            ha="right", va="top", fontsize=10.8,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 2.5},
        )

    fig.suptitle(
        "Forward versus backward preferred-heading allocation",
        fontsize=16, fontweight="normal", y=0.965
    )

    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(stats_rows).to_csv(out_base.with_name(out_base.name + "_population_stats.csv"), index=False)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=here.parent / "Gu_2010_Fig4D.xlsx")
    p.add_argument("--outdir", type=Path, default=here.parent / "final_figures_common_run_20260818" / "publication_quality_recent")
    p.add_argument("--out-stem", type=str, default="gu2010_mstd_forward_bias_stats")
    p.add_argument("--primary-half-width-deg", type=float, default=45.0)
    p.add_argument("--sensitivity-min-half-width-deg", type=float, default=15.0)
    p.add_argument("--sensitivity-max-half-width-deg", type=float, default=90.0)
    p.add_argument("--sensitivity-step-deg", type=float, default=5.0)
    p.add_argument("--n-permutations", type=int, default=50000)
    p.add_argument("--seed", type=int, default=20260820)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = load_gu_widths(args.input)
    azimuth = df["preferred_azimuth_deg"].to_numpy(float)
    widths = np.arange(
        float(args.sensitivity_min_half_width_deg),
        float(args.sensitivity_max_half_width_deg) + 0.5 * float(args.sensitivity_step_deg),
        float(args.sensitivity_step_deg),
    )
    if not np.any(np.isclose(widths, float(args.primary_half_width_deg))):
        widths = np.sort(np.append(widths, float(args.primary_half_width_deg)))

    sensitivity = sector_sensitivity(azimuth, widths)
    projection_result = projection_signflip_test(azimuth, args.n_permutations, args.seed)

    args.outdir.mkdir(parents=True, exist_ok=True)
    stem = sanitize_name(args.out_stem)
    out_base = args.outdir / stem
    sensitivity.to_csv(args.outdir / f"{stem}_sector_sensitivity.csv", index=False)
    summary = {
        "n_neurons": int(len(azimuth)),
        "primary_half_width_deg": float(args.primary_half_width_deg),
        **sensitivity.loc[np.isclose(sensitivity["half_width_deg"], args.primary_half_width_deg)].iloc[0].to_dict(),
        **projection_result,
    }
    pd.DataFrame([summary]).to_csv(args.outdir / f"{stem}_summary.csv", index=False)
    model_populations = [
        ("Macaque-statistics model", load_model_preferred_azimuths(args.outdir, "MacaqueFlow", "norm_activity_macaque.csv")),
        ("Uniform-L2 model", load_model_preferred_azimuths(args.outdir, "NormUniformFlow", "norm_activity_flow.csv")),
    ]
    plot_forward_bias(
        azimuth, sensitivity, out_base, args.primary_half_width_deg,
        model_populations=model_populations,
        n_permutations=args.n_permutations,
        seed=args.seed,
        panel_start="D",
    )

    primary = sensitivity.loc[np.isclose(sensitivity["half_width_deg"], args.primary_half_width_deg)].iloc[0]
    print(f"[done] wrote {out_base.with_suffix('.png')}")
    print(
        f"Primary +/-{args.primary_half_width_deg:.0f} deg sectors: "
        f"forward={int(primary['n_forward'])}, backward={int(primary['n_backward'])}, "
        f"one-sided exact binomial p={primary['binomial_p_one_sided_forward_gt_backward']:.6g}"
    )
    print(
        "Projection test: "
        f"mean={projection_result['forward_projection_mean']:.6g}, "
        f"95% CI=[{projection_result['forward_projection_ci_low']:.6g}, "
        f"{projection_result['forward_projection_ci_high']:.6g}], "
        f"one-sided sign-flip p={projection_result['forward_projection_signflip_p_one_sided']:.6g}"
    )


if __name__ == "__main__":
    main()
