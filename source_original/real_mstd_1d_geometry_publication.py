#!/usr/bin/env python3
"""
Publication-quality 1D heading-slice geometry for real MSTd neurons.

Outputs a three-panel figure for the VISUAL, 0-elevation heading ring:
  1. RDM across azimuth headings.
  2. 2D MDS embedding of that RDM.
  3. Population Fisher information across azimuth.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

from fi_only_from_csv_strictreal_datasetpanels import (
    compute_fisher_information_at_elevation,
    compute_fi_profile_dense_additive,
    df_to_matrix,
    load_any_csv,
    strict_real_filter_df,
)


HERE = Path(__file__).resolve().parent


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 16,
            "axes.titlesize": 18,
            "axes.labelsize": 17,
            "axes.linewidth": 2.2,
            "xtick.labelsize": 15,
            "ytick.labelsize": 15,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def zscore_units(X_cond_x_unit: np.ndarray) -> np.ndarray:
    X = np.asarray(X_cond_x_unit, float)
    mu = np.nanmean(X, axis=0, keepdims=True)
    sd = np.nanstd(X, axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def rdm_from_ring(X_cond_x_unit: np.ndarray, *, metric: str, zscore: bool) -> np.ndarray:
    X = np.nan_to_num(np.asarray(X_cond_x_unit, float), nan=0.0, posinf=0.0, neginf=0.0)
    if zscore:
        X = zscore_units(X)
    return squareform(pdist(X, metric=metric))


def classical_mds(D: np.ndarray, k: int = 2) -> np.ndarray:
    D = np.asarray(D, float)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    evals, evecs = np.linalg.eigh(B)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    vals = np.maximum(evals[:k], 0.0)
    Y = evecs[:, :k] * np.sqrt(vals)[None, :]
    return Y


def orient_mds(Y: np.ndarray, azimuths: np.ndarray) -> np.ndarray:
    """Rotate/reflection-align MDS coordinates to make the circular heading order easy to read."""
    Y = np.asarray(Y, float).copy()
    az = np.deg2rad(np.asarray(azimuths, float))
    target = np.column_stack([np.cos(az), np.sin(az)])
    Y0 = Y - np.mean(Y, axis=0, keepdims=True)
    T0 = target - np.mean(target, axis=0, keepdims=True)
    U, _s, Vt = np.linalg.svd(Y0.T @ T0, full_matrices=False)
    R = U @ Vt
    return Y0 @ R


def load_real_mstd_slice(
    csv_path: Path,
    *,
    stim_label: str,
    elevation: float,
    outlier_mad_k: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    df = load_any_csv(csv_path, stim_label=stim_label)
    canonical_az = np.arange(0.0, 360.0, 45.0)
    df_filt = strict_real_filter_df(
        df,
        elevations=[float(elevation)],
        azimuths=canonical_az,
        outlier_mad_k=float(outlier_mad_k),
    )
    if df_filt.empty:
        raise RuntimeError("No neurons survived strict real-MSTd filtering for the requested slice.")

    stim, X, unit_ids = df_to_matrix(df_filt)
    mask = np.isclose(stim[:, 1], float(elevation))
    stim_ring = stim[mask]
    X_ring = X[mask]
    order = np.argsort(stim_ring[:, 0] % 360.0)
    azimuths = stim_ring[order, 0] % 360.0
    X_ring = X_ring[order]
    return azimuths, X_ring, stim, X, len(unit_ids)


def style_axes(ax: plt.Axes) -> None:
    ax.tick_params(width=2.1, length=7, pad=4)
    for spine in ax.spines.values():
        spine.set_linewidth(2.2)


def plot_rdm(ax: plt.Axes, D: np.ndarray, azimuths: np.ndarray, *, metric: str, n_units: int) -> None:
    im = ax.imshow(D, origin="lower", cmap="viridis", interpolation="nearest")
    ax.set_title(f"RDM\nN={n_units}", fontweight="bold", pad=8)
    labels = [str(int(a)) for a in azimuths]
    ax.set_xticks(np.arange(len(azimuths)))
    ax.set_yticks(np.arange(len(azimuths)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Azimuth (deg)")
    style_axes(ax)
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.035)
    cbar.set_label(f"{metric.capitalize()} distance")
    cbar.ax.tick_params(width=1.8, length=5, labelsize=13)
    for spine in cbar.ax.spines.values():
        spine.set_linewidth(1.8)


def plot_mds(ax: plt.Axes, Y: np.ndarray, azimuths: np.ndarray) -> None:
    cmap = plt.get_cmap("twilight")
    colors = cmap((azimuths % 360.0) / 360.0)
    ax.plot(Y[:, 0], Y[:, 1], color="0.25", linewidth=2.8, alpha=0.75, zorder=1)
    ax.plot([Y[-1, 0], Y[0, 0]], [Y[-1, 1], Y[0, 1]], color="0.25", linewidth=2.8, alpha=0.75, zorder=1)
    ax.scatter(Y[:, 0], Y[:, 1], s=120, c=colors, edgecolor="black", linewidth=1.6, zorder=3)
    for x, y, a in zip(Y[:, 0], Y[:, 1], azimuths):
        dx = 7 if x >= 0 else -28
        dy = 7 if y >= 0 else -18
        ax.annotate(
            str(int(a)),
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=12,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 0.8},
        )
    ax.axhline(0, color="0.75", linewidth=1.2, zorder=0)
    ax.axvline(0, color="0.75", linewidth=1.2, zorder=0)
    ax.set_title("MDS", fontweight="bold", pad=8)
    ax.set_xlabel("MDS1")
    ax.set_ylabel("MDS2")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, color="0.90", linewidth=1.0)
    style_axes(ax)


def plot_fi(ax: plt.Axes, az_dense: np.ndarray, fi: np.ndarray) -> None:
    ax.plot(az_dense, fi, color="#1f77b4", linewidth=4.0)
    ax.fill_between(az_dense, 0, fi, color="#1f77b4", alpha=0.12, linewidth=0)
    ax.axvline(90, color="0.25", linestyle=":", linewidth=2.4, alpha=0.7)
    ax.axvline(270, color="0.25", linestyle=":", linewidth=2.4, alpha=0.7)
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 1.05)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_title("Fisher information", fontweight="bold", pad=8)
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Normalized FI")
    ax.grid(True, color="0.90", linewidth=1.0)
    style_axes(ax)


def save_all(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Real MSTd 1D heading-slice RDM/MDS/FI publication figure.")
    p.add_argument("--csv", type=Path, default=HERE / "all_neurons_mstd.csv")
    p.add_argument("--outdir", type=Path, default=HERE.parent / "final_figures_common_run_20260818" / "publication_quality_recent")
    p.add_argument("--output-prefix", type=str, default="real_mstd_1d_heading_geometry")
    p.add_argument("--stim-label", type=str, default="VISUAL")
    p.add_argument("--elevation", type=float, default=0.0)
    p.add_argument("--rdm-metric", choices=["cosine", "correlation", "euclidean"], default="cosine")
    p.add_argument("--zscore-rdm", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--strict-real-outlier-mad-k", type=float, default=6.0)
    p.add_argument("--fi-noise-model", choices=["const", "poisson"], default="const")
    p.add_argument("--noise-var", type=float, default=1.0)
    p.add_argument("--fi-fine-deg", type=float, default=1.0)
    p.add_argument("--fi-coarse-smooth-sigma-samples", type=float, default=0.1)
    p.add_argument("--fi-fine-smooth-sigma-deg", type=float, default=6.0)
    p.add_argument("--fi-dr-smooth-sigma-deg", type=float, default=0.5)
    p.add_argument("--fi-profile-smooth-sigma-deg", type=float, default=0.5)
    p.add_argument("--fi-fano", type=float, default=1.0)
    p.add_argument("--fi-rate-floor-frac", type=float, default=0.02)
    p.add_argument("--fi-rate-floor-abs", type=float, default=1e-9)
    p.add_argument("--fi-rectify", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_style()
    args.outdir.mkdir(parents=True, exist_ok=True)

    azimuths, X_ring, stim_fi, X_fi, n_units = load_real_mstd_slice(
        args.csv,
        stim_label=args.stim_label,
        elevation=float(args.elevation),
        outlier_mad_k=float(args.strict_real_outlier_mad_k),
    )
    D = rdm_from_ring(X_ring, metric=args.rdm_metric, zscore=bool(args.zscore_rdm))
    Y = orient_mds(classical_mds(D, k=2), azimuths)
    if args.fi_noise_model == "const":
        az_dense, fi = compute_fisher_information_at_elevation(
            stim_fi,
            X_fi,
            elevation=float(args.elevation),
            noise_model="const",
            noise_var=float(args.noise_var),
            fano=float(args.fi_fano),
            fine_deg=float(args.fi_fine_deg),
            coarse_smooth_sigma_samples=float(args.fi_coarse_smooth_sigma_samples),
            fine_smooth_sigma_deg=float(args.fi_fine_smooth_sigma_deg),
            dr_smooth_sigma_deg=float(args.fi_dr_smooth_sigma_deg),
            profile_smooth_sigma_deg=float(args.fi_profile_smooth_sigma_deg),
            rate_floor_frac=float(args.fi_rate_floor_frac),
            rate_floor_abs=float(args.fi_rate_floor_abs),
            rectify=bool(args.fi_rectify),
        )
        el_used = float(args.elevation)
        mx = float(np.nanmax(fi)) if np.isfinite(fi).any() else 0.0
        if mx > 0:
            fi = fi / mx
    else:
        az_dense, fi, el_used = compute_fi_profile_dense_additive(
            stim_fi,
            X_fi,
            target_el=float(args.elevation),
            fine_deg=float(args.fi_fine_deg),
            fine_smooth_sigma_deg=float(args.fi_fine_smooth_sigma_deg),
            fano=float(args.fi_fano),
            rate_floor_abs=float(args.fi_rate_floor_abs),
            rate_floor_frac=float(args.fi_rate_floor_frac),
            normalize_curve=True,
        )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15.8, 4.9),
        constrained_layout=True,
        gridspec_kw={"width_ratios": [1.05, 1.0, 1.25]},
    )
    plot_rdm(axes[0], D, azimuths, metric=str(args.rdm_metric), n_units=int(n_units))
    plot_mds(axes[1], Y, azimuths)
    plot_fi(axes[2], az_dense, fi)

    out_base = args.outdir / args.output_prefix
    save_all(fig, out_base)
    np.savez_compressed(
        out_base.with_suffix(".npz"),
        azimuths=azimuths,
        responses=X_ring,
        rdm=D,
        mds=Y,
        fi_azimuth=az_dense,
        fisher_information=fi,
        elevation=float(el_used),
        n_units=int(n_units),
        rdm_metric=str(args.rdm_metric),
        zscore_rdm=bool(args.zscore_rdm),
        fi_fine_smooth_sigma_deg=float(args.fi_fine_smooth_sigma_deg),
        fi_noise_model=str(args.fi_noise_model),
    )
    pd.DataFrame(
        {
            "azimuth_deg": az_dense,
            "normalized_fisher_information": fi,
        }
    ).to_csv(out_base.with_name(out_base.name + "_fi_curve.csv"), index=False)
    print(f"[done] wrote {out_base.name}.(png|pdf|svg|npz) to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
