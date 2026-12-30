#!/usr/bin/env python3
"""Additional simple-model and geometry diagnostics requested 2026-09-17.

This script intentionally creates new outputs only.  It reuses existing toy
model and MSTd/optic-flow helper functions, but does not modify legacy figures
or source analyses.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyArrowPatch
from scipy import stats
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
OUTDIR = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
TOY_INPUT_DIR = ROOT / "final_figures_common_run_20260818" / "toy_simple_requested_variants"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


BASE = load_module("toy_circle_base_extra_20260917", SCRIPT_DIR / "circle_warped_conic_methods_compare_pubfig.py")
TOY = load_module("toy_simple_extra_20260917", SCRIPT_DIR / "toy_simple_requested_variants.py")
COMBINED = load_module("toy_combined_extra_20260917", SCRIPT_DIR / "toy_model_combined_publication.py")
CENTROID = load_module("optic_flow_centroid_extra_20260917", SCRIPT_DIR / "optic_flow_centroid_mstd_preference_density.py")


VARIANTS = [
    "circle_ordered",
    "circle_uneven_spacing",
    "ellipse_uniform_angle",
    "ellipse_even_arclength",
]

VARIANT_LABELS = {
    "circle_ordered": "Circle, even angle",
    "circle_uneven_spacing": "Circle, compressed 0/180",
    "ellipse_uniform_angle": "Ellipse, even angle",
    "ellipse_even_arclength": "Ellipse, even spacing",
}

METHOD_LABELS = {
    "nmf_projection": "NNMF projection",
    "nmf_coef": "NNMF coefficients",
    "ica_relu": "ICA-ReLU",
    "ica_no_relu": "ICA, no ReLU",
    "nmf_no_embedding": "NNMF on latent input",
    "random_latent": "Random latent projections",
}


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 12,
            "axes.titlesize": 13,
            "axes.titleweight": "normal",
            "axes.labelsize": 12.5,
            "axes.linewidth": 1.8,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "lines.linewidth": 2.7,
            "xtick.major.width": 1.7,
            "ytick.major.width": 1.7,
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def clean_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.8)
    ax.spines["bottom"].set_linewidth(1.8)
    ax.tick_params(width=1.7, length=6)


def savefig(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out_base.with_suffix(f".{ext}"), dpi=330, bbox_inches="tight")
    plt.close(fig)


def circular_distance_deg(a: np.ndarray, b: float) -> np.ndarray:
    return ((np.asarray(a, float) - float(b) + 180.0) % 360.0) - 180.0


def normalize_curve(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float)
    m = float(np.nanmax(y)) if np.isfinite(y).any() else 0.0
    return y / m if m > 0 else y


def sanitize_response(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    finite = R[np.isfinite(R)]
    if finite.size == 0:
        return np.zeros_like(R, dtype=float)
    lo = float(np.nanpercentile(finite, 0.1))
    hi = float(np.nanpercentile(finite, 99.9))
    if not np.isfinite(lo):
        lo = float(np.nanmin(finite))
    if not np.isfinite(hi) or hi <= lo:
        hi = float(np.nanmax(finite))
    R = np.nan_to_num(R, nan=lo, neginf=lo, posinf=hi)
    R = np.clip(R, lo, hi)
    R = R - np.nanmin(R, axis=0, keepdims=True)
    return np.maximum(R, 0.0)


def toy_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        D=int(args.D),
        K=int(args.K),
        seed=int(args.seed),
        n_runs=int(args.n_runs),
        ambient_rot=False,
        embedding="isonormal",
        rectify="relu",
        shift_eps=1e-3,
        norm="row_l2",
        alpha=1.0,
        norm_eps=1e-6,
        rbf_sigma=None,
        rbf_center_std_scale=1.0,
        cosine_power=1.0,
        softmax_beta=10.0,
        log_linear_scale=1.0,
        log_linear_baseline=0.1,
        max_iter=int(args.max_iter),
        l1_ratio=0.3,
        alpha_W=0.0,
        alpha_H=0.0,
        random_ray_kind="absnormal",
        dirichlet_alpha=1.0,
        response_space="auto",
        coef_infer_loss="frob_nnls",
        coef_infer_mu_iters=200,
        coef_infer_eps=1e-9,
        save_all_inferred=False,
        infer_methods_scope="nnls",
        rdm_metric="cosine",
        ica_var_threshold=0.99,
        ica_n_components=None,
        ica_fill_mode="subspace_random",
    )


def build_1d_variant(variant: str, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray]:
    n = int(args.A)
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    if variant == "circle_ordered":
        return np.column_stack([np.cos(theta), np.sin(theta)]) * float(args.circle_radius), theta
    if variant == "circle_uneven_spacing":
        phi = BASE.warp_angle(
            theta,
            mode="density",
            warp_amp=float(args.circle_uneven_warp_amp),
            warp_freq=2,
            warp_phase_deg=180.0,
            power_compress=1.0,
            density_mix=float(args.circle_uneven_density_mix),
        )
        return np.column_stack([np.cos(phi), np.sin(phi)]) * float(args.circle_radius), theta
    if variant == "ellipse_uniform_angle":
        return BASE.latent_ellipse(theta, a=float(args.ellipse_a), b=float(args.ellipse_b), rot_deg=0.0), theta
    if variant == "ellipse_even_arclength":
        theta_arc = TOY.ellipse_arclength_theta(n, float(args.ellipse_a), float(args.ellipse_b))
        return BASE.latent_ellipse(theta_arc, a=float(args.ellipse_a), b=float(args.ellipse_b), rot_deg=0.0), theta
    raise ValueError(f"Unknown variant {variant!r}")


def local_stretch(Z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    step = float(theta[1] - theta[0])
    dZ = BASE.finite_diff_periodic(np.asarray(Z, float), step, axis=0)
    return np.linalg.norm(dZ, axis=1)


def centroid_distance(Z: np.ndarray) -> np.ndarray:
    Z = np.asarray(Z, float)
    return np.linalg.norm(Z - np.mean(Z, axis=0, keepdims=True), axis=1)


def method_ica_no_relu(X: np.ndarray, K: int, seed: int) -> np.ndarray:
    """Signed ICA projections, shifted per unit only for nonnegative-rate summaries."""
    X = np.asarray(X, float)
    A, D = X.shape
    Xc = X - X.mean(axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = np.cumsum(s**2) / (np.sum(s**2) + 1e-30)
    n_signal = max(1, int(np.searchsorted(var, 0.99)) + 1)
    n_signal = min(n_signal, A - 1, D)
    k_ica = min(K, n_signal)
    X_pca = U[:, :k_ica] * s[:k_ica][None, :]
    try:
        ica = FastICA(n_components=k_ica, random_state=seed, max_iter=2000, tol=1e-3, whiten="unit-variance")
    except TypeError:
        ica = FastICA(n_components=k_ica, random_state=seed, max_iter=2000, tol=1e-3, whiten=True)
    try:
        S = ica.fit_transform(X_pca)
    except Exception:
        S = X_pca[:, :k_ica]
    rng = np.random.default_rng(seed + 9317)
    if K > k_ica:
        raw = rng.normal(size=(K - k_ica, n_signal))
        raw /= np.linalg.norm(raw, axis=1, keepdims=True) + 1e-12
        fill_rays = raw @ Vt[:n_signal, :]
        fill = Xc @ fill_rays.T
        S = np.hstack([S, fill])
    R = S[:, :K]
    return sanitize_response(R)


def method_nmf_no_embedding(Z: np.ndarray, K: int, seed: int, max_iter: int) -> np.ndarray:
    Z = np.asarray(Z, float)
    X = Z - np.min(Z, axis=0, keepdims=True) + 1e-3
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-6)
    nmf = BASE.NMF(
        n_components=int(K),
        init="random",
        random_state=int(seed),
        max_iter=int(max_iter),
        solver="cd",
        beta_loss="frobenius",
        tol=1e-4,
    )
    coef = nmf.fit_transform(X)
    W = np.asarray(nmf.components_, float)
    return np.maximum(0.0, X @ W.T + 0.0 * coef)


def method_random_latent(Z: np.ndarray, K: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(Z.shape[1], K))
    W /= np.linalg.norm(W, axis=0, keepdims=True) + 1e-12
    R = np.asarray(Z, float) @ W
    return np.maximum(R - np.nanmin(R, axis=0, keepdims=True), 0.0)


def run_one_method(method: str, Z: np.ndarray, theta: np.ndarray, args: argparse.Namespace) -> np.ndarray:
    base_args = toy_args(args)
    runs = []
    for i in range(int(args.n_runs)):
        seed = int(args.seed) + i
        if method in {"nmf_projection", "nmf_coef", "ica_relu"}:
            X, *_ = BASE.make_dataset(Z, theta, base_args, seed=seed)
            method_seed = sum((j + 1) * ord(ch) for j, ch in enumerate(method)) % 100000
            rng = np.random.default_rng([int(args.seed), i, method_seed])
            dispatch = "nmf_fro" if method in {"nmf_projection", "nmf_coef"} else "ica_relu"
            res = BASE._dispatch_method(dispatch, X, base_args, run_seed=seed, run_rng=rng)
            space = "proj" if method == "nmf_projection" else "coef"
            R = BASE.choose_method_response(res, response_space=space if method != "ica_relu" else "auto")
        elif method == "ica_no_relu":
            X, *_ = BASE.make_dataset(Z, theta, base_args, seed=seed)
            R = method_ica_no_relu(X, K=int(args.K), seed=seed)
        elif method == "nmf_no_embedding":
            R = method_nmf_no_embedding(Z, K=int(args.K), seed=seed, max_iter=int(args.max_iter))
        elif method == "random_latent":
            R = method_random_latent(Z, K=int(args.K), seed=seed)
        else:
            raise ValueError(method)
        runs.append(sanitize_response(R))
    return np.concatenate(runs, axis=1)


def pref_argmax(R: np.ndarray, theta_deg: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    ok = np.nanmax(R, axis=0) > np.nanmin(R, axis=0) + 1e-10
    pref = np.full(R.shape[1], np.nan)
    pref[ok] = theta_deg[np.nanargmax(R[:, ok], axis=0)] % 360.0
    return pref


def pref_vectorsum(R: np.ndarray, theta_deg: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    W = R - np.nanmin(R, axis=0, keepdims=True)
    W = np.maximum(np.nan_to_num(W, nan=0.0), 0.0)
    th = np.deg2rad(theta_deg)
    z = np.einsum("a,ak->k", np.exp(1j * th), W)
    pref = np.rad2deg(np.angle(z)) % 360.0
    pref[np.abs(z) < 1e-10] = np.nan
    return pref


def population_fi(R: np.ndarray, theta: np.ndarray, args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray]:
    return TOY.population_fi_from_curves(
        np.asarray(R, float).T,
        theta,
        fine_deg=1.0,
        smooth_sigma_deg=float(args.fi_smooth_sigma_deg),
        fano=1.0,
        floor_frac=0.02,
        floor_abs=1e-9,
    )


def compute_widths(R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    width_cfg = BASE.WidthCfg(
        baseline_mode="tailmean",
        baseline_q=0.1,
        tail_frac=0.2,
        smooth_sigma=1.0,
        upsample=4,
    )
    theta = np.linspace(0.0, 2.0 * np.pi, R.shape[0], endpoint=False)
    pref, _, width = BASE.compute_tuning(theta, sanitize_response(R), width_cfg)
    return np.rad2deg(pref) % 360.0, np.rad2deg(width)


def rdm_cosine(R: np.ndarray) -> np.ndarray:
    return TOY.compute_rdm(np.asarray(R, float), metric="cosine")


def run_simple_diagnostics(args: argparse.Namespace) -> None:
    out = OUTDIR
    rows: List[Dict[str, float | str]] = []
    method_list = ["nmf_projection", "nmf_coef", "ica_relu", "ica_no_relu", "nmf_no_embedding", "random_latent"]
    data: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    for variant in VARIANTS:
        Z, theta = build_1d_variant(variant, args)
        theta_deg = np.rad2deg(theta) % 360.0
        stretch = local_stretch(Z, theta)
        radius = centroid_distance(Z)
        for method in method_list:
            R = run_one_method(method, Z, theta, args)
            fi_x, fi = population_fi(R, theta, args)
            pref_am = pref_argmax(R, theta_deg)
            pref_vs = pref_vectorsum(R, theta_deg)
            pref_width, width = compute_widths(R)
            D = rdm_cosine(R)
            data[(variant, method)] = {
                "R": R,
                "fi_x": fi_x,
                "fi": fi,
                "pref_argmax": pref_am,
                "pref_vectorsum": pref_vs,
                "pref_width": pref_width,
                "width": width,
                "rdm": D,
                "stretch": stretch,
                "radius": radius,
                "theta_deg": theta_deg,
            }
            np.savez_compressed(
                out / f"simple_model_extra_20260917__{variant}__{method}.npz",
                R=R,
                theta_deg=theta_deg,
                local_stretch=stretch,
                centroid_distance=radius,
                FI_x=fi_x,
                FI=fi,
                pref_argmax=pref_am,
                pref_vectorsum=pref_vs,
                pref_for_width=pref_width,
                width_deg=width,
                RDM=D,
            )
            rows.append(
                {
                    "variant": variant,
                    "method": method,
                    "n_units": R.shape[1],
                    "fi_cv": float(np.nanstd(fi) / (np.nanmean(fi) + 1e-12)),
                    "argmax_forward_90_density": float(np.mean(np.abs(circular_distance_deg(pref_am, 90.0)) <= 22.5)),
                    "argmax_backward_270_density": float(np.mean(np.abs(circular_distance_deg(pref_am, 270.0)) <= 22.5)),
                    "vectorsum_forward_90_density": float(np.mean(np.abs(circular_distance_deg(pref_vs, 90.0)) <= 22.5)),
                    "vectorsum_backward_270_density": float(np.mean(np.abs(circular_distance_deg(pref_vs, 270.0)) <= 22.5)),
                    "median_width_deg": float(np.nanmedian(width)),
                    "local_stretch_at_90": float(stretch[int(np.argmin(np.abs(circular_distance_deg(theta_deg, 90.0))))]),
                    "local_stretch_at_270": float(stretch[int(np.argmin(np.abs(circular_distance_deg(theta_deg, 270.0))))]),
                    "local_stretch_at_0": float(stretch[int(np.argmin(np.abs(circular_distance_deg(theta_deg, 0.0))))]),
                    "local_stretch_at_180": float(stretch[int(np.argmin(np.abs(circular_distance_deg(theta_deg, 180.0))))]),
                }
            )
    pd.DataFrame(rows).to_csv(out / "simple_model_extra_20260917_summary.csv", index=False)

    make_direction_label_check(data, out)
    make_preferred_definition_comparison(data, out)
    make_new_method_summary(data, out)


def make_direction_label_check(data: Dict[Tuple[str, str], Dict[str, np.ndarray]], out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.9), sharex=True, constrained_layout=True)
    for ax, variant in zip(axes.ravel(), VARIANTS):
        d = data[(variant, "nmf_projection")]
        x = d["theta_deg"]
        ax.plot(x, normalize_curve(d["stretch"]), color="#1b7837", lw=3.0, label="local stretch")
        ax.plot(x, normalize_curve(d["radius"]), color="#762a83", lw=2.4, label="centroid distance")
        for val, lab in [(0, "0"), (90, "90"), (180, "180"), (270, "270")]:
            ax.axvline(val, color="0.78", lw=1.2)
            ax.text(val, 1.03, lab, ha="center", va="bottom", fontsize=9)
        ax.set_title(VARIANT_LABELS[variant])
        ax.set_xlim(0, 360)
        ax.set_ylim(0, 1.12)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_ylabel("Normalized metric")
        clean_axis(ax)
    axes[0, 0].legend(frameon=False, loc="lower left")
    for ax in axes[1, :]:
        ax.set_xlabel("Labeled direction (deg)")
    savefig(fig, out / "simple_model_direction_label_metric_check_20260917")


def make_preferred_definition_comparison(data: Dict[Tuple[str, str], Dict[str, np.ndarray]], out: Path) -> None:
    methods = ["nmf_projection", "nmf_coef", "ica_relu", "ica_no_relu", "nmf_no_embedding", "random_latent"]
    fig = plt.figure(figsize=(16.2, 9.6), constrained_layout=False)
    gs = GridSpec(len(VARIANTS), len(methods), figure=fig, left=0.055, right=0.992, top=0.94, bottom=0.065, wspace=0.35, hspace=0.65)
    bins = np.linspace(0.0, 360.0, 25)
    for r, variant in enumerate(VARIANTS):
        for c, method in enumerate(methods):
            ax = fig.add_subplot(gs[r, c])
            d = data[(variant, method)]
            ax.hist(d["pref_argmax"], bins=bins, density=True, color="#4c78a8", alpha=0.52, label="Argmax")
            ax.hist(d["pref_vectorsum"], bins=bins, density=True, histtype="step", color="#d55e00", lw=2.4, label="Vector sum")
            ax.set_xlim(0, 360)
            ax.set_xticks([0, 180, 360])
            if r == 0:
                ax.set_title(METHOD_LABELS[method], fontsize=11.2)
            if c == 0:
                ax.set_ylabel(VARIANT_LABELS[variant] + "\nDensity")
            else:
                ax.set_yticklabels([])
            if r == len(VARIANTS) - 1:
                ax.set_xlabel("Preferred direction")
            clean_axis(ax)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.52, 0.995))
    savefig(fig, out / "simple_model_argmax_vs_vectorsum_preferred_density_20260917")


def make_new_method_summary(data: Dict[Tuple[str, str], Dict[str, np.ndarray]], out: Path) -> None:
    methods = ["ica_no_relu", "nmf_no_embedding", "random_latent"]
    fig = plt.figure(figsize=(15.8, 11.8), constrained_layout=False)
    gs = GridSpec(len(methods) * len(VARIANTS), 4, figure=fig, left=0.16, right=0.97, top=0.975, bottom=0.045, wspace=0.42, hspace=0.92)
    bins = np.linspace(0.0, 360.0, 25)
    rdm_vmax = np.nanquantile([np.nanmax(data[(v, m)]["rdm"]) for v in VARIANTS for m in methods], 0.95)
    for row, (method, variant) in enumerate((m, v) for m in methods for v in VARIANTS):
        d = data[(variant, method)]
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.plot(d["theta_deg"], normalize_curve(d["stretch"]), color="#1b7837", lw=2.6)
        ax0.plot(d["theta_deg"], normalize_curve(d["radius"]), color="#762a83", lw=2.2)
        ax0.set_xlim(0, 360)
        ax0.set_xticks([0, 180, 360])
        ax0.set_ylim(0, 1.08)
        ax0.set_ylabel("")
        ax0.text(
            -0.28,
            0.5,
            f"{METHOD_LABELS[method]}\n{VARIANT_LABELS[variant]}",
            transform=ax0.transAxes,
            ha="right",
            va="center",
            fontsize=8.2,
            linespacing=1.08,
            clip_on=False,
        )
        if row == 0:
            ax0.set_title("Input geometry")
        clean_axis(ax0)

        ax1 = fig.add_subplot(gs[row, 1])
        ax1.hist(d["pref_argmax"], bins=bins, color="#4c78a8", alpha=0.82, edgecolor="white", linewidth=0.5)
        ax1.set_xlim(0, 360)
        ax1.set_xticks([0, 180, 360])
        if row == 0:
            ax1.set_title("Argmax preferred")
        clean_axis(ax1)

        ax2 = fig.add_subplot(gs[row, 2])
        ax2.plot(d["fi_x"], normalize_curve(d["fi"]), color="#333333", lw=2.8)
        ax2.set_xlim(0, 360)
        ax2.set_ylim(0, 1.08)
        ax2.set_xticks([0, 180, 360])
        if row == 0:
            ax2.set_title("Fisher information")
        clean_axis(ax2)

        ax3 = fig.add_subplot(gs[row, 3])
        ax3.imshow(d["rdm"], origin="lower", cmap="viridis", vmin=0.0, vmax=rdm_vmax, extent=[0, 360, 0, 360], aspect="equal")
        ax3.set_xticks([0, 180, 360])
        ax3.set_yticks([0, 180, 360])
        if row == 0:
            ax3.set_title("RDM")
        ax3.text(0.96, 0.05, f"0-{rdm_vmax:.2g}", transform=ax3.transAxes, ha="right", va="bottom", color="white", fontsize=8.5, bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=2))
        for spine in ax3.spines.values():
            spine.set_linewidth(1.5)
        if row < len(methods) * len(VARIANTS) - 1:
            for ax in (ax0, ax1, ax2, ax3):
                ax.set_xlabel("")
    savefig(fig, out / "simple_model_new_methods_tuning_summary_20260917")


def load_simple_extra(variant: str, method: str) -> Dict[str, np.ndarray]:
    path = OUTDIR / f"simple_model_extra_20260917__{variant}__{method}.npz"
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def plot_latent_small(ax: plt.Axes, variant: str) -> None:
    args = parse_args()
    Z, theta = build_1d_variant(variant, args)
    th = np.rad2deg(theta) % 360.0
    ax.plot(Z[:, 0], Z[:, 1], color="0.60", lw=2.0, zorder=1)
    keep = np.linspace(0, len(th) - 1, min(80, len(th)), dtype=int)
    ax.scatter(
        Z[keep, 0],
        Z[keep, 1],
        c=th[keep],
        cmap="twilight_shifted",
        vmin=0,
        vmax=360,
        s=18,
        edgecolors="white",
        linewidths=0.25,
        zorder=2,
    )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.margins(0.12)
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_big_1d_with_ica_no_relu() -> None:
    set_style()
    methods = ["nmf_projection", "ica_relu", "ica_no_relu"]
    method_colors = {"nmf_projection": "#6a994e", "ica_relu": "#b45f06", "ica_no_relu": "#4c78a8"}
    row_specs = [(method, variant) for method in methods for variant in VARIANTS]
    rdms = [load_simple_extra(variant, method)["RDM"][::4, ::4] for method, variant in row_specs]
    vmax = float(np.nanquantile(np.concatenate([d.ravel() for d in rdms]), 0.985))
    vmax = vmax if vmax > 0 else 1.0

    fig = plt.figure(figsize=(17.4, 24.5), constrained_layout=False)
    gs = GridSpec(
        len(row_specs),
        5,
        figure=fig,
        left=0.10,
        right=0.90,
        top=0.985,
        bottom=0.035,
        wspace=0.44,
        hspace=0.72,
        width_ratios=[1.05, 1.15, 1.25, 1.18, 1.04],
    )
    bins = np.linspace(0.0, 360.0, 25)
    summary_rows = []
    for r, (method, variant) in enumerate(row_specs):
        data = load_simple_extra(variant, method)
        color = method_colors[method]
        pref_for_width = np.asarray(data["pref_for_width"], float)
        widths = np.asarray(data["width_deg"], float)
        pref_argmax = np.asarray(data["pref_argmax"], float)

        ax0 = fig.add_subplot(gs[r, 0])
        plot_latent_small(ax0, variant)
        ax0.text(
            -0.24,
            0.5,
            f"{METHOD_LABELS[method]}\n{VARIANT_LABELS[variant]}",
            transform=ax0.transAxes,
            ha="right",
            va="center",
            fontsize=10.0,
            linespacing=1.10,
            clip_on=False,
        )
        if r == 0:
            ax0.set_title("Latent input")

        ax1 = fig.add_subplot(gs[r, 1])
        ax1.hist(pref_argmax[np.isfinite(pref_argmax)] % 360.0, bins=bins, color=color, alpha=0.84, edgecolor="white", linewidth=0.6)
        ax1.set_xlim(0, 360)
        ax1.set_xticks([0, 90, 180, 270, 360])
        ax1.set_ylabel("Units")
        if r == 0:
            ax1.set_title("Preferred direction")
        clean_axis(ax1)

        ax2 = fig.add_subplot(gs[r, 2])
        ok = np.isfinite(pref_for_width) & np.isfinite(widths)
        ax2.scatter(pref_for_width[ok] % 360.0, widths[ok], s=28, color=color, alpha=0.42, linewidths=0)
        centers = np.linspace(0.0, 360.0, 181)
        mean = COMBINED.circular_running_mean(pref_for_width[ok], widths[ok], centers, 27.0)
        ax2.plot(centers, mean, color="black", lw=2.8)
        ax2.set_xlim(0, 360)
        ax2.set_ylim(bottom=0)
        ax2.set_xticks([0, 90, 180, 270, 360])
        ax2.set_ylabel("FWHM (deg)")
        if r == 0:
            ax2.set_title("Tuning widths")
        clean_axis(ax2)

        ax3 = fig.add_subplot(gs[r, 3])
        ax3.plot(data["FI_x"], normalize_curve(data["FI"]), color=color, lw=3.0)
        ax3.set_xlim(0, 360)
        ax3.set_ylim(0, 1.08)
        ax3.set_xticks([0, 90, 180, 270, 360])
        ax3.set_ylabel("Norm. FI")
        if r == 0:
            ax3.set_title("Fisher information")
        clean_axis(ax3)

        ax4 = fig.add_subplot(gs[r, 4])
        D = np.asarray(data["RDM"], float)[::4, ::4]
        ax4.imshow(D, origin="lower", cmap="viridis", vmin=0.0, vmax=vmax, extent=[0, 360, 0, 360], aspect="equal", interpolation="nearest")
        ax4.set_xticks([0, 180, 360])
        ax4.set_yticks([0, 180, 360])
        ax4.set_xlabel("Azimuth")
        ax4.set_ylabel("Azimuth")
        if r == 0:
            ax4.set_title("RDM")
        ax4.text(
            0.96,
            0.05,
            f"0-{vmax:.2g}",
            transform=ax4.transAxes,
            ha="right",
            va="bottom",
            color="white",
            fontsize=8.8,
            bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=2),
        )
        for spine in ax4.spines.values():
            spine.set_linewidth(1.5)

        if r < len(row_specs) - 1:
            for ax in (ax1, ax2, ax3):
                ax.set_xlabel("")
        else:
            ax1.set_xlabel("Azimuth (deg)")
            ax2.set_xlabel("Preferred azimuth (deg)")
            ax3.set_xlabel("Azimuth (deg)")
        summary_rows.append(
            {
                "method": method,
                "variant": variant,
                "n_units": int(data["R"].shape[1]),
                "fi_cv": float(np.nanstd(data["FI"]) / (np.nanmean(data["FI"]) + 1e-12)),
                "median_width_deg": float(np.nanmedian(widths)),
            }
        )
    pd.DataFrame(summary_rows).to_csv(OUTDIR / "toy_model_combined_with_ica_no_relu_20260918_summary.csv", index=False)
    savefig(fig, OUTDIR / "toy_model_combined_with_ica_no_relu_20260918_1d")


def make_combined_without_uneven() -> None:
    set_style()
    args = SimpleNamespace(
        input_dir=TOY_INPUT_DIR,
        fallback_input_dir=OUTDIR,
        outdir=OUTDIR,
        methods="nmf_fro,ica_relu",
        variants="circle_ordered,ellipse_uniform_angle,ellipse_even_arclength",
        output_prefix="toy_model_combined_publication_no_uneven_circle_20260917",
        skip_2d=True,
        compact_2d_only=False,
        clean_style=True,
        seed=876,
        ellipse_a=4.0,
        ellipse_b=2.0,
        circle_uneven_warp_mode="density",
        circle_uneven_warp_amp=0.55,
        circle_uneven_warp_freq=2,
        circle_uneven_warp_phase_deg=180.0,
        circle_uneven_density_mix=0.75,
        width_running_window_deg=27.0,
        width_smooth_sigma=1.0,
        width_upsample=4,
        rdm_stride=4,
        include_prior_row=False,
        prior_experiment_dir=None,
    )
    COMBINED.set_publication_style(True)
    summary = COMBINED.make_1d_figure([TOY_INPUT_DIR, OUTDIR], OUTDIR, ["nmf_fro", "ica_relu"], ["circle_ordered", "ellipse_uniform_angle", "ellipse_even_arclength"], args)
    summary.to_csv(OUTDIR / f"{args.output_prefix}_summary.csv", index=False)


def make_centroid_bce_only() -> None:
    flow = CENTROID.load_flow_centroid_distances()
    pd_df = CENTROID.load_real_mstd_pd()
    dens = CENTROID.density_maps(pd_df)
    corr = CENTROID.corr_summary(flow["r_raw_grid"], dens["density_rel"])
    elev = CENTROID.large_elevation_stats(pd_df, boot_n=1000)
    set_style()
    fig = plt.figure(figsize=(12.3, 3.95), constrained_layout=False)
    gs = GridSpec(1, 3, figure=fig, left=0.065, right=0.985, top=0.86, bottom=0.19, wspace=0.55, width_ratios=[1.0, 1.05, 1.0])
    ax_b = fig.add_subplot(gs[0, 0])
    ax_c = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[0, 2])
    CENTROID.draw_map(ax_b, dens["density_rel"], "MSTd preferred-direction density", "Density / mean", cmap="magma")
    x = flow["r_raw_grid"].ravel()
    y = dens["density_rel"].ravel()
    el_for_points = np.repeat(CENTROID.MSTD_EL, CENTROID.MSTD_AZ.size)
    sc = ax_c.scatter(x, y, c=el_for_points, cmap="viridis", s=58, edgecolor="white", linewidth=0.7, zorder=3)
    slope, intercept, *_ = stats.linregress(x, y)
    xx = np.linspace(np.nanmin(x), np.nanmax(x), 200)
    ax_c.plot(xx, intercept + slope * xx, color="#222222", lw=2.8)
    ax_c.text(0.04, 0.95, f"Spearman r = {corr['spearman_r']:.2f}", transform=ax_c.transAxes, ha="left", va="top", fontsize=10.5, bbox=dict(facecolor="white", edgecolor="0.82", boxstyle="round,pad=0.25"))
    cb = plt.colorbar(sc, ax=ax_c, fraction=0.042, pad=0.025)
    cb.set_label("Elevation (deg)")
    ax_c.set_title("Geometry-density relation")
    ax_c.set_xlabel("Centroid distance")
    ax_c.set_ylabel("MSTd density / mean")
    clean_axis(ax_c)
    abs_el = np.abs(pd_df["pd_el_deg"].to_numpy(float))
    bins = [0.0, 22.5, 45.0, 67.5, 90.0]
    hist, _ = np.histogram(abs_el, bins=bins)
    frac = hist / np.sum(hist)
    centers = 0.5 * (np.asarray(bins[:-1]) + np.asarray(bins[1:]))
    gt45 = elev.loc[elev["test"] == "fraction_abs_elevation_gt_45_deg"].iloc[0]
    ax_e.bar(centers, frac, width=18.0, color="#6699cc", edgecolor="#1f1f1f", linewidth=1.5)
    ax_e.axvline(45.0, color="#222222", lw=2.2, ls="--")
    ax_e.text(0.05, 0.94, f"abs(el) > 45 deg\n{100.0 * gt45['value']:.1f}% of units", transform=ax_e.transAxes, ha="left", va="top", fontsize=10.2, bbox=dict(facecolor="white", edgecolor="none", alpha=0.95))
    ax_e.set_title("MSTd elevation preferences")
    ax_e.set_xlabel("Absolute preferred elevation (deg)")
    ax_e.set_ylabel("Fraction of neurons")
    ax_e.set_xticks([0, 22.5, 45, 67.5, 90])
    clean_axis(ax_e)
    for lab, ax in zip(["B", "C", "E"], [ax_b, ax_c, ax_e]):
        ax.text(-0.15, 1.13, lab, transform=ax.transAxes, fontsize=16, fontweight="bold", ha="left", va="top")
    pd.DataFrame([corr]).to_csv(OUTDIR / "optic_flow_centroid_mstd_density_BCE_only_correlations.csv", index=False)
    savefig(fig, OUTDIR / "optic_flow_centroid_mstd_density_BCE_only_20260917")


def upper_tri_vec(D: np.ndarray) -> np.ndarray:
    D = np.asarray(D, float)
    iu = np.triu_indices_from(D, k=1)
    return D[iu]


def make_elevation_slice_rdm_distance() -> None:
    set_style()
    specs = [
        ("Uniform-L2 model", "model_real_combined__UniformmL2__el_p0_rdm.npz", "model_real_combined__UniformmL2__el_p45_rdm.npz", "#4c78a8"),
        ("MSTd population", "model_real_combined__Real_MSTd__el_p0_rdm.npz", "model_real_combined__Real_MSTd__el_p45_rdm.npz", "#b45f06"),
    ]
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), constrained_layout=True)
    for ax, (label, f0, f45, color) in zip(axes, specs):
        d0 = np.load(OUTDIR / f0)["RDM"]
        d45 = np.load(OUTDIR / f45)["RDM"]
        v0 = upper_tri_vec(d0)
        v45 = upper_tri_vec(d45)
        cos_dist = float(1.0 - np.dot(v0, v45) / ((np.linalg.norm(v0) * np.linalg.norm(v45)) + 1e-12))
        pear = float(stats.pearsonr(v0, v45).statistic)
        spear = float(stats.spearmanr(v0, v45).statistic)
        rows.append({"population": label, "cosine_distance_rdm_0_vs_45": cos_dist, "pearson_r": pear, "spearman_r": spear, "n_pairs": len(v0)})
        ax.scatter(v0, v45, s=24, color=color, alpha=0.75, linewidths=0)
        lim = [min(np.nanmin(v0), np.nanmin(v45)), max(np.nanmax(v0), np.nanmax(v45))]
        ax.plot(lim, lim, color="0.2", lw=1.7, ls="--")
        ax.set_title(label)
        ax.set_xlabel("RDM entries, 0 deg")
        ax.set_ylabel("RDM entries, 45 deg")
        ax.text(0.05, 0.95, f"Cosine distance = {cos_dist:.3f}\nr = {pear:.2f}", transform=ax.transAxes, ha="left", va="top", fontsize=10, bbox=dict(facecolor="white", edgecolor="0.82", boxstyle="round,pad=0.25"))
        clean_axis(ax)
    pd.DataFrame(rows).to_csv(OUTDIR / "elevation0_vs_45_rdm_cosine_distance_uniform_l2_mstd_20260917.csv", index=False)
    savefig(fig, OUTDIR / "elevation0_vs_45_rdm_cosine_distance_uniform_l2_mstd_20260917")


def make_elevation_slice_rdm_matrix_distance() -> None:
    set_style()
    specs = [
        ("Uniform-L2 model", "model_real_combined__UniformmL2__el_p0_rdm.npz", "model_real_combined__UniformmL2__el_p45_rdm.npz", "#4c78a8"),
        ("MSTd population", "model_real_combined__Real_MSTd__el_p0_rdm.npz", "model_real_combined__Real_MSTd__el_p45_rdm.npz", "#b45f06"),
    ]
    loaded = []
    rows = []
    for label, f0, f45, color in specs:
        D0 = np.asarray(np.load(OUTDIR / f0)["RDM"], float)
        D45 = np.asarray(np.load(OUTDIR / f45)["RDM"], float)
        v0 = upper_tri_vec(D0)
        v45 = upper_tri_vec(D45)
        diff = np.abs(D45 - D0)
        cos_dist = float(1.0 - np.dot(v0, v45) / ((np.linalg.norm(v0) * np.linalg.norm(v45)) + 1e-12))
        euc_dist = float(np.linalg.norm(v45 - v0))
        euc_norm = float(euc_dist / (np.linalg.norm(v0) + 1e-12))
        pear = float(stats.pearsonr(v0, v45).statistic)
        spear = float(stats.spearmanr(v0, v45).statistic)
        rows.append(
            {
                "population": label,
                "comparison": "RDM upper-triangle 0deg vs 45deg",
                "cosine_distance": cos_dist,
                "euclidean_distance": euc_dist,
                "euclidean_distance_norm_by_0deg_norm": euc_norm,
                "pearson_r": pear,
                "spearman_r": spear,
                "n_rdm_pairs": int(v0.size),
            }
        )
        loaded.append((label, color, D0, D45, diff, cos_dist, euc_norm, pear))

    pd.DataFrame(rows).to_csv(OUTDIR / "elevation0_vs_45_rdm_matrix_distance_uniform_l2_mstd_20260918.csv", index=False)
    rdm_vmax = max(float(np.nanmax(D)) for _, _, D0, D45, _, _, _, _ in loaded for D in (D0, D45))
    diff_vmax = max(float(np.nanmax(diff)) for _, _, _, _, diff, _, _, _ in loaded)
    fig = plt.figure(figsize=(12.9, 6.2), constrained_layout=False)
    gs = GridSpec(2, 4, figure=fig, left=0.07, right=0.985, top=0.90, bottom=0.13, wspace=0.30, hspace=0.45, width_ratios=[1.0, 1.0, 1.0, 0.82])
    for r, (label, color, D0, D45, diff, cos_dist, euc_norm, pear) in enumerate(loaded):
        for c, (D, title, vmax, cmap) in enumerate(
            [
                (D0, "0 deg RDM", rdm_vmax, "viridis"),
                (D45, "45 deg RDM", rdm_vmax, "viridis"),
                (diff, "abs difference", diff_vmax, "magma"),
            ]
        ):
            ax = fig.add_subplot(gs[r, c])
            ax.imshow(D, origin="lower", cmap=cmap, vmin=0.0, vmax=vmax, extent=[0, 360, 0, 360], aspect="equal", interpolation="nearest")
            ax.set_xticks([0, 180, 360])
            ax.set_yticks([0, 180, 360])
            ax.set_xlabel("Azimuth")
            ax.set_ylabel("Azimuth")
            if r == 0:
                ax.set_title(title)
            ax.text(
                0.95,
                0.05,
                f"0-{vmax:.2g}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8.5,
                color="white",
                bbox=dict(facecolor="black", edgecolor="none", alpha=0.55, pad=2),
            )
            for spine in ax.spines.values():
                spine.set_linewidth(1.5)
        axb = fig.add_subplot(gs[r, 3])
        vals = [cos_dist, euc_norm]
        axb.bar([0, 1], vals, color=[color, "#777777"], edgecolor="black", linewidth=1.1)
        axb.set_xticks([0, 1])
        axb.set_xticklabels(["Cosine", "Euclidean\n(norm.)"])
        axb.set_ylim(0, max(0.04, max(vals) * 1.35))
        axb.set_ylabel("RDM distance")
        axb.set_title(label)
        axb.text(0.05, 0.94, f"r = {pear:.2f}", transform=axb.transAxes, ha="left", va="top", fontsize=9.5)
        clean_axis(axb)
    savefig(fig, OUTDIR / "elevation0_vs_45_rdm_matrix_distance_uniform_l2_mstd_20260918")


def draw_latent_ellipsoid_sketch(ax: plt.Axes, row_label: str) -> None:
    t = np.linspace(0.0, 2.0 * np.pi, 240)
    a, b, c = 11.5, 4.5, 8.1
    left_x, right_x = -16.0, 16.0
    az_x = left_x + a * np.cos(t)
    az_y = c * np.sin(t)
    el_x = right_x + a * np.cos(t)
    el_y = b * np.sin(t)
    ax.plot(az_x, az_y, color="#5f3c99", lw=2.7)
    ax.plot(el_x, el_y, color="#c56b36", lw=2.7)
    ax.text(left_x, 10.0, "major axis", ha="center", va="bottom", fontsize=8.8, color="#5f3c99")
    ax.text(right_x, 6.0, "minor axis", ha="center", va="bottom", fontsize=8.8, color="#c56b36")
    ax.set_xlim(-30.5, 30.5)
    ax.set_ylim(-10.5, 12.8)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(-0.10, 0.5, row_label, transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=13)


def draw_latent_ellipsoid_3d(ax: plt.Axes) -> None:
    """Draw a translucent 3D ellipsoid schematic for the retained 2D model row."""
    u = np.linspace(0.0, 2.0 * np.pi, 48)
    v = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 25)
    U, V = np.meshgrid(u, v)
    a, b, c = 2.35, 0.86, 1.52
    X = a * np.cos(V) * np.cos(U)
    Y = b * np.cos(V) * np.sin(U)
    Z = c * np.sin(V)

    ax.plot_surface(
        X,
        Y,
        Z,
        rstride=1,
        cstride=1,
        color="#6a994e",
        alpha=0.22,
        linewidth=0,
        shade=True,
        antialiased=True,
    )
    ax.plot_wireframe(X, Y, Z, rstride=4, cstride=6, color="0.22", alpha=0.34, linewidth=0.75)
    ax.plot([-a, a], [0, 0], [0, 0], color="#d55e00", lw=3.1, ls=(0, (2.0, 2.2)))
    ax.plot([0, 0], [-b, b], [0, 0], color="#3b6fb6", lw=2.4)
    ax.plot([0, 0], [0, 0], [-c, c], color="#6a994e", lw=2.4)
    ax.scatter([-a, a], [0, 0], [0, 0], s=28, color="#d55e00", depthshade=False)
    ax.text(a * 0.22, -0.18, 0.20, "major axis", color="#a84300", fontsize=9.4, ha="center")
    ax.text(0.05, b * 1.05, 0.08, "minor axis", color="#2c568f", fontsize=8.8, ha="left")
    ax.view_init(elev=22, azim=-47)
    try:
        ax.set_proj_type("ortho")
        ax.dist = 7
    except Exception:
        pass
    ax.set_box_aspect((2.65, 1.18, 1.65))
    ax.set_xlim(-2.42, 2.42)
    ax.set_ylim(-1.02, 1.02)
    ax.set_zlim(-1.62, 1.62)
    ax.set_title("Latent manifold")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_alpha(0.0)
        axis.line.set_color((1, 1, 1, 0))


def collapsed_azimuth_widths(R: np.ndarray, n_el: int, n_az: int) -> Tuple[np.ndarray, np.ndarray]:
    R = sanitize_response(R).reshape(int(n_el), int(n_az), -1)
    Raz = np.nanmax(R, axis=0)
    scale = np.nanmax(Raz, axis=0, keepdims=True)
    Raz = Raz / np.where(scale > 0, scale, 1.0)
    width_cfg = BASE.WidthCfg(baseline_mode="tailmean", baseline_q=0.1, tail_frac=0.2, smooth_sigma=1.0, upsample=4)
    theta = np.linspace(0.0, 2.0 * np.pi, int(n_az), endpoint=False)
    pref, _, width = BASE.compute_tuning(theta, Raz, width_cfg)
    return np.rad2deg(pref) % 360.0, np.rad2deg(width)


def ellipsoid_2d_default_args() -> SimpleNamespace:
    return SimpleNamespace(
        seed=876,
        fine_deg=1.0,
        fi_smooth_sigma_deg=4.0,
        fano=1.0,
        floor_frac=0.02,
        floor_abs=1e-9,
        n_az=24,
        n_el=5,
        ellipsoid_a=11.5,
        ellipsoid_b=4.5,
        ellipsoid_c=11.56,
        ellipsoid_D=512,
        ellipsoid_K=64,
        ellipsoid_n_runs=16,
        ellipsoid_embedding="isonormal",
        ellipsoid_rectify="relu",
        ellipsoid_norm="row_l2",
        ellipsoid_rdm_metric="euclidean",
        slice_elevations=[-45.0, 0.0, 45.0],
        D=512,
        K=64,
        n_runs=16,
        ambient_rot=False,
        embedding="isonormal",
        rectify="relu",
        shift_eps=1e-3,
        norm="row_l2",
        alpha=1.0,
        norm_eps=1e-6,
        rbf_sigma=None,
        rbf_center_std_scale=1.0,
        cosine_power=1.0,
        softmax_beta=10.0,
        log_linear_scale=1.0,
        log_linear_baseline=0.1,
        max_iter=800,
        l1_ratio=0.3,
        alpha_W=0.0,
        alpha_H=0.0,
        random_ray_kind="absnormal",
        dirichlet_alpha=1.0,
        response_space="auto",
        coef_infer_loss="frob_nnls",
        coef_infer_mu_iters=200,
        coef_infer_eps=1e-9,
        save_all_inferred=False,
        infer_methods_scope="nnls",
        rdm_metric="euclidean",
        ica_var_threshold=0.99,
        ica_n_components=None,
        ica_fill_mode="subspace_random",
    )


def pooled_ellipsoid_2d_response(method: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    cache = OUTDIR / f"ellipsoid_2d_pooled_response__{method}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            return data["R_pool"], data["az_vals"], data["el_vals"]
    args = ellipsoid_2d_default_args()
    eargs = TOY.ellipsoid_args(args)
    az_vals, el_vals, AZ, EL = TOY.ELLIPSOID.build_az_el_grid(int(args.n_az), int(args.n_el), -90.0, 90.0)
    Zgrid = TOY.ELLIPSOID.latent_ellipsoid(
        AZ,
        EL,
        float(args.ellipsoid_a),
        float(args.ellipsoid_b),
        float(args.ellipsoid_c),
        0.0,
        0.0,
        0.0,
    )
    Zflat = Zgrid.reshape(-1, 3)
    responses = []
    for run_idx in range(int(args.ellipsoid_n_runs)):
        run_seed = int(args.seed) + 1000 + run_idx
        rng = np.random.default_rng([int(args.seed), 12345, run_idx, TOY.stable_method_seed(method)])
        Xrun, *_ = TOY.ELLIPSOID.make_dataset_2d(Zflat, AZ, EL, eargs, run_seed)
        res = BASE._dispatch_method(method, Xrun, eargs, run_seed=run_seed, run_rng=rng)
        R = BASE.choose_method_response(res, response_space="auto", coef_infer_loss="frob_nnls")
        responses.append(sanitize_response(R))
    R_pool = np.concatenate(responses, axis=1)
    np.savez_compressed(cache, R_pool=R_pool, az_vals=az_vals, el_vals=el_vals)
    return R_pool, az_vals, el_vals


def empirical_macaque_prior(n_angles: int = 360, sigma_bins: float = 1.0) -> np.ndarray:
    path = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent" / "head_movement_distributions.npz"
    with np.load(path, allow_pickle=False) as data:
        headings = np.asarray(data["azimuth_values"], float) % 360.0
    counts, edges = np.histogram(headings[np.isfinite(headings)], bins=np.arange(0, 361, 10))
    smooth = gaussian_filter1d(counts.astype(float), sigma=float(sigma_bins), mode="wrap")
    centers = 0.5 * (edges[:-1] + edges[1:])
    grid = np.arange(int(n_angles), dtype=float) * 360.0 / float(n_angles)
    prior = np.interp(grid, np.r_[centers[-1] - 360.0, centers, centers[0] + 360.0], np.r_[smooth[-1], smooth, smooth[0]])
    prior = np.maximum(prior, 0.0)
    return prior / np.sum(prior)


def make_uniform_circle_input(theta: np.ndarray, seed: int, dimensions: int = 512, radius: float = 10.0) -> np.ndarray:
    z = radius * np.column_stack([np.cos(theta), np.sin(theta)])
    q = BASE.qr_orthonormal_columns(np.random.default_rng(seed), int(dimensions), 2)
    x0 = z @ q.T
    x1, _ = BASE.rectify(x0, "relu")
    x, _ = BASE.normalize_rows(x1, "row_l2")
    return np.maximum(np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), 0.0)


def fit_ica_response_from_train(train: np.ndarray, x_eval: np.ndarray, units: int, seed: int, relu: bool) -> np.ndarray:
    mu = np.mean(train, axis=0)
    train_centered = train - mu[None, :]
    u, s, vt = np.linalg.svd(train_centered, full_matrices=False)
    var = np.cumsum(s**2) / (np.sum(s**2) + 1e-30)
    n_signal = max(1, min(int(np.searchsorted(var, 0.99)) + 1, train.shape[0] - 1, train.shape[1]))
    k_ica = max(1, min(int(units), n_signal))
    x_pca = u[:, :k_ica] * s[:k_ica][None, :]
    try:
        ica = FastICA(n_components=k_ica, random_state=int(seed), max_iter=2000, tol=1e-3, whiten="unit-variance")
    except TypeError:
        ica = FastICA(n_components=k_ica, random_state=int(seed), max_iter=2000, tol=1e-3, whiten=True)
    try:
        ica.fit(x_pca)
        rays = ica.mixing_.T @ vt[:k_ica, :]
    except Exception:
        rays = vt[:k_ica, :]
    pad = int(units) - rays.shape[0]
    if pad > 0:
        rng = np.random.default_rng(seed + 991)
        raw = rng.normal(size=(pad, n_signal))
        raw /= np.linalg.norm(raw, axis=1, keepdims=True) + 1e-12
        rays = np.vstack([rays, raw @ vt[:n_signal, :]])
    response = (x_eval - mu[None, :]) @ rays[: int(units)].T
    if relu:
        return sanitize_response(np.maximum(response, 0.0))
    return sanitize_response(response)


def make_macaque_prior_even_circle_methods() -> None:
    set_style()
    n_angles, units, dimensions, n_runs, seed0 = 360, 64, 512, 16, 876
    theta = np.linspace(0.0, 2.0 * np.pi, n_angles, endpoint=False)
    theta_deg = np.rad2deg(theta) % 360.0
    prior = empirical_macaque_prior(n_angles)
    n_train = n_angles * 4
    method_order = ["nmf_projection", "nmf_coef", "ica_relu", "ica_no_relu"]
    colors = {"nmf_projection": "#6a994e", "nmf_coef": "#8ebd6d", "ica_relu": "#b45f06", "ica_no_relu": "#4c78a8"}
    pooled = {m: [] for m in method_order}
    train_counts = []
    fit_rows = []
    for run in range(n_runs):
        seed = seed0 + run
        x = make_uniform_circle_input(theta, seed, dimensions=dimensions, radius=10.0)
        idx = np.random.default_rng([seed0, run, 4021]).choice(n_angles, n_train, replace=True, p=prior)
        train = x[idx]
        train_counts.append(np.bincount(idx, minlength=n_angles))
        model = BASE.NMF(
            n_components=units,
            init="nndsvda",
            random_state=seed,
            max_iter=1200,
            solver="cd",
            beta_loss="frobenius",
            tol=1e-4,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            coef_train = model.fit_transform(train)
            coef_eval = model.transform(x)
        del coef_train
        rays = np.nan_to_num(model.components_, nan=0.0, posinf=0.0, neginf=0.0)
        rays_unit = rays / (np.linalg.norm(rays, axis=1, keepdims=True) + 1e-12)
        pooled["nmf_coef"].append(sanitize_response(coef_eval))
        pooled["nmf_projection"].append(sanitize_response(x @ rays_unit.T))
        pooled["ica_relu"].append(fit_ica_response_from_train(train, x, units, seed, relu=True))
        pooled["ica_no_relu"].append(fit_ica_response_from_train(train, x, units, seed, relu=False))
        fit_rows.append({"run": run, "nmf_iterations": int(model.n_iter_), "n_train": n_train})

    fig = plt.figure(figsize=(17.0, 9.5), constrained_layout=False)
    gs = GridSpec(len(method_order), 5, figure=fig, left=0.095, right=0.90, top=0.92, bottom=0.08, wspace=0.42, hspace=0.70, width_ratios=[1.05, 1.16, 1.22, 1.18, 1.04])
    rdm_list = []
    data_by_method = {}
    width_cfg = BASE.WidthCfg(baseline_mode="tailmean", baseline_q=0.1, tail_frac=0.2, smooth_sigma=1.0, upsample=4)
    fi_args = SimpleNamespace(fi_smooth_sigma_deg=4.0)
    for method in method_order:
        R = np.concatenate(pooled[method], axis=1)
        pref, _, width = BASE.compute_tuning(theta, R, width_cfg)
        pref_deg = np.rad2deg(pref) % 360.0
        fi_x, fi = population_fi(R, theta, fi_args)
        D = rdm_cosine(R)
        rdm_list.append(D[::4, ::4])
        data_by_method[method] = {"R": R, "pref_deg": pref_deg, "width": np.rad2deg(width), "fi_x": fi_x, "fi": fi, "D": D}
        np.savez_compressed(
            OUTDIR / f"macaque_prior_even_circle__{method}_20260918.npz",
            theta_deg=theta_deg,
            prior_probability=prior,
            train_count_mean=np.mean(train_counts, axis=0),
            R=R,
            pref_deg=pref_deg,
            width_deg=np.rad2deg(width),
            FI_x=fi_x,
            FI=fi,
            RDM=D,
        )
    vmax = float(np.nanquantile(np.concatenate([d.ravel() for d in rdm_list]), 0.985))
    rows = []
    bins = np.linspace(0.0, 360.0, 25)
    centers = np.linspace(0.0, 360.0, 181)
    for r, method in enumerate(method_order):
        data = data_by_method[method]
        color = colors[method]
        ax0 = fig.add_subplot(gs[r, 0])
        Z = np.column_stack([np.cos(theta), np.sin(theta)])
        ax0.plot(Z[:, 0], Z[:, 1], color="0.62", lw=2.0)
        keep = np.linspace(0, n_angles - 1, 90, dtype=int)
        sizes = 15.0 + 90.0 * prior[keep] / np.max(prior)
        ax0.scatter(Z[keep, 0], Z[keep, 1], c=theta_deg[keep], s=sizes, cmap="twilight_shifted", vmin=0, vmax=360, edgecolors="white", linewidths=0.25)
        ax0.set_aspect("equal")
        ax0.set_xticks([])
        ax0.set_yticks([])
        ax0.margins(0.15)
        for spine in ax0.spines.values():
            spine.set_visible(False)
        ax0.text(-0.22, 0.5, METHOD_LABELS[method], transform=ax0.transAxes, ha="right", va="center", fontsize=11, clip_on=False)
        if r == 0:
            ax0.set_title("Even circle\nmacaque prior")

        ax1 = fig.add_subplot(gs[r, 1])
        ax1.hist(data["pref_deg"], bins=bins, color=color, alpha=0.84, edgecolor="white", linewidth=0.6)
        ax1p = ax1.twinx()
        ax1p.plot(theta_deg, normalize_curve(prior), color="0.25", lw=1.8, ls="--")
        ax1p.set_yticks([])
        ax1p.spines["top"].set_visible(False)
        ax1p.spines["right"].set_visible(False)
        ax1.set_xlim(0, 360)
        ax1.set_xticks([0, 90, 180, 270, 360])
        ax1.set_ylabel("Units")
        if r == 0:
            ax1.set_title("Preferred direction")
        clean_axis(ax1)

        ax2 = fig.add_subplot(gs[r, 2])
        ok = np.isfinite(data["pref_deg"]) & np.isfinite(data["width"])
        ax2.scatter(data["pref_deg"][ok], data["width"][ok], color=color, s=28, alpha=0.42, linewidths=0)
        mean = COMBINED.circular_running_mean(data["pref_deg"][ok], data["width"][ok], centers, 27.0)
        ax2.plot(centers, mean, color="black", lw=2.8)
        ax2.set_xlim(0, 360)
        ax2.set_ylim(bottom=0)
        ax2.set_xticks([0, 90, 180, 270, 360])
        ax2.set_ylabel("FWHM (deg)")
        if r == 0:
            ax2.set_title("Tuning widths")
        clean_axis(ax2)

        ax3 = fig.add_subplot(gs[r, 3])
        ax3.plot(data["fi_x"], normalize_curve(data["fi"]), color=color, lw=3.0)
        ax3.plot(theta_deg, normalize_curve(prior), color="0.25", lw=1.8, ls="--")
        ax3.set_xlim(0, 360)
        ax3.set_ylim(0, 1.08)
        ax3.set_xticks([0, 90, 180, 270, 360])
        ax3.set_ylabel("Norm. FI")
        if r == 0:
            ax3.set_title("Fisher information")
        clean_axis(ax3)

        ax4 = fig.add_subplot(gs[r, 4])
        D = data["D"][::4, ::4]
        ax4.imshow(D, origin="lower", cmap="viridis", vmin=0.0, vmax=vmax, extent=[0, 360, 0, 360], interpolation="nearest", aspect="equal")
        ax4.set_xticks([0, 180, 360])
        ax4.set_yticks([0, 180, 360])
        ax4.set_xlabel("Azimuth")
        ax4.set_ylabel("Azimuth")
        if r == 0:
            ax4.set_title("RDM")
        ax4.text(0.95, 0.05, f"0-{vmax:.2g}", transform=ax4.transAxes, ha="right", va="bottom", color="white", fontsize=8.5, bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=2))
        for spine in ax4.spines.values():
            spine.set_linewidth(1.5)
        if r == len(method_order) - 1:
            ax1.set_xlabel("Latent angle (deg)")
            ax2.set_xlabel("Preferred angle (deg)")
            ax3.set_xlabel("Latent angle (deg)")
        rows.append(
            {
                "method": method,
                "n_units": int(data["R"].shape[1]),
                "mean_width_deg": float(np.nanmean(data["width"])),
                "median_width_deg": float(np.nanmedian(data["width"])),
                "fi_cv": float(np.nanstd(data["fi"]) / (np.nanmean(data["fi"]) + 1e-12)),
            }
        )
    pd.DataFrame(rows).to_csv(OUTDIR / "macaque_prior_even_circle_methods_20260918_summary.csv", index=False)
    pd.DataFrame(fit_rows).to_csv(OUTDIR / "macaque_prior_even_circle_methods_20260918_fit_quality.csv", index=False)
    savefig(fig, OUTDIR / "macaque_prior_even_circle_methods_20260918")


def make_2d_toy_ellipsoid_widths() -> None:
    set_style()
    methods = ["nmf_fro", "ica_relu"]
    labels = {"nmf_fro": "NNMF", "ica_relu": "ICA-ReLU"}
    colors = {"nmf_fro": "#6a994e", "ica_relu": "#b45f06"}
    width_cfg = BASE.WidthCfg(baseline_mode="tailmean", baseline_q=0.1, tail_frac=0.2, smooth_sigma=1.0, upsample=4)
    fig = plt.figure(figsize=(17.0, 5.4), constrained_layout=False)
    gs = GridSpec(2, 5, figure=fig, left=0.06, right=0.985, top=0.88, bottom=0.13, wspace=0.44, hspace=0.52, width_ratios=[0.82, 1.20, 1.16, 1.10, 0.84])
    summary_rows = []
    rdm_arrays = []
    rdm_data_by_method = {}
    fi_by_method = {}
    for method in methods:
        with np.load(OUTDIR / f"ellipsoid_2d_azimuth_rdms__{method}.npz", allow_pickle=False) as rd:
            rdm_data_by_method[method] = {key: rd[key] for key in rd.files}
            rdm_arrays.append(rd["D_el_0p0"])
        curves = {}
        for el in [-45.0, 0.0, 45.0]:
            with np.load(OUTDIR / f"ellipsoid_2d_slice_fi__{method}__el{el:g}.npz", allow_pickle=False) as fd:
                curves[el] = (fd["azimuth"], fd["FI"])
        fi_by_method[method] = curves
    rdm_vmax = float(np.nanquantile(np.concatenate([np.ravel(D) for D in rdm_arrays]), 0.985))
    rdm_vmax = rdm_vmax if rdm_vmax > 0 else 1.0
    for r, method in enumerate(methods):
        pref = np.load(OUTDIR / f"ellipsoid_2d_pref__{method}.npz")
        az_vals = pref["az_vals"]
        el_vals = pref["el_vals"]
        R, az_vals_pooled, el_vals_pooled = pooled_ellipsoid_2d_response(method)
        if not np.allclose(np.asarray(az_vals, float), np.asarray(az_vals_pooled, float)):
            raise ValueError(f"Azimuth grid mismatch for {method}")
        if not np.allclose(np.asarray(el_vals, float), np.asarray(el_vals_pooled, float)):
            raise ValueError(f"Elevation grid mismatch for {method}")
        AZ, EL = np.meshgrid(az_vals, el_vals)
        az_flat = AZ.ravel()
        el_flat = EL.ravel()
        width_pref_az, width_az = collapsed_azimuth_widths(R, len(el_vals), len(az_vals))
        ax0 = fig.add_subplot(gs[r, 0])
        draw_latent_ellipsoid_sketch(ax0, labels[method])
        ax0.set_title("Latent ellipsoid" if r == 0 else "")
        ax1 = fig.add_subplot(gs[r, 1])
        ok = np.isfinite(pref["pref_az"]) & np.isfinite(pref["pref_el"])
        ax1.scatter(pref["pref_az"][ok] % 360.0, pref["pref_el"][ok], s=36, color=colors[method], alpha=0.66, linewidths=0)
        ax1.set_xlim(0, 360)
        ax1.set_ylim(-90, 90)
        ax1.set_xticks([0, 90, 180, 270, 360])
        ax1.set_yticks([-90, -45, 0, 45, 90])
        ax1.set_title("Preferred stimulus" if r == 0 else "")
        ax1.set_ylabel("Elevation (deg)")
        clean_axis(ax1)
        ax2 = fig.add_subplot(gs[r, 2])
        pref_az = np.asarray(pref["pref_az"], float)
        n_units = min(len(pref_az), len(width_az))
        pref_az_for_width = pref_az[:n_units] % 360.0
        width_plot = np.asarray(width_az[:n_units], float).copy()
        ok_pref = np.isfinite(pref_az_for_width)
        ok_w = ok_pref & np.isfinite(width_plot)
        ax2.scatter(pref_az_for_width[ok_w], width_plot[ok_w], s=44, color=colors[method], alpha=0.62, linewidths=0)
        centers = np.linspace(0.0, 360.0, 181)
        mean = COMBINED.circular_running_mean(pref_az_for_width[ok_w], width_plot[ok_w], centers, 45.0)
        ax2.plot(centers, mean, color="black", lw=3.0)
        ax2.set_xlim(0, 360)
        ax2.set_ylim(bottom=0)
        ax2.set_xticks([0, 90, 180, 270, 360])
        ax2.set_title("Widths collapsed over elevation" if r == 0 else "")
        ax2.set_ylabel("Azimuth FWHM (deg)")
        clean_axis(ax2)
        ax3 = fig.add_subplot(gs[r, 3])
        shared_max = max(float(np.nanmax(curves[1])) for curves in fi_by_method[method].values())
        for el, color_line in [(-45.0, "#3b6fb6"), (0.0, "#333333"), (45.0, "#c44e52")]:
            x, fi = fi_by_method[method][el]
            ax3.plot(x, fi / (shared_max + 1e-12), color=color_line, lw=2.8, label=f"{el:g} deg")
        ax3.set_xlim(0, 360)
        ax3.set_ylim(0, 1.10)
        ax3.set_xticks([0, 90, 180, 270, 360])
        ax3.set_ylabel("Norm. FI")
        ax3.set_title("Fisher information" if r == 0 else "")
        if r == 0:
            ax3.legend(frameon=False, loc="center", bbox_to_anchor=(0.56, 0.55), fontsize=8.5, handlelength=1.4)
        clean_axis(ax3)
        ax4 = fig.add_subplot(gs[r, 4])
        D = rdm_data_by_method[method]["D_el_0p0"]
        ax4.imshow(D, origin="lower", cmap="viridis", vmin=0.0, vmax=rdm_vmax, extent=[0, 360, 0, 360], aspect="equal", interpolation="nearest")
        ax4.set_xticks([0, 180, 360])
        ax4.set_yticks([0, 180, 360])
        ax4.set_xlabel("Azimuth")
        ax4.set_ylabel("Azimuth")
        ax4.set_title("RDM, 0 deg elevation" if r == 0 else "")
        ax4.text(0.95, 0.05, f"0-{rdm_vmax:.2g}", transform=ax4.transAxes, ha="right", va="bottom", color="white", fontsize=8.5, bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=2))
        for spine in ax4.spines.values():
            spine.set_linewidth(1.5)
        if r == 1:
            ax1.set_xlabel("Azimuth (deg)")
            ax2.set_xlabel("Azimuth (deg)")
            ax3.set_xlabel("Azimuth (deg)")
        summary_rows.append(
            {
                "method": method,
                "width_method": "max-over-elevation collapsed azimuth tuning, per-unit peak normalized; no-threshold units excluded from width visualization",
                "n_preferred_points": int(np.isfinite(pref["pref_az"]).sum()),
                "n_width_points": int(ok_w.sum()),
                "n_width_excluded_no_threshold": int(ok_pref.sum() - ok_w.sum()),
                "median_width_deg": float(np.nanmedian(width_plot[ok_w])),
                "mean_width_deg": float(np.nanmean(width_plot[ok_w])),
            }
        )
    pd.DataFrame(summary_rows).to_csv(OUTDIR / "toy_model_2d_ellipsoid_widths_collapsed_20260917_summary.csv", index=False)
    savefig(fig, OUTDIR / "toy_model_2d_ellipsoid_widths_collapsed_20260917")


def draw_latent_1d_sketch(ax: plt.Axes, variant: str) -> None:
    t = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False)
    if variant == "circle_ordered":
        x, y = np.cos(t), np.sin(t)
        label = "Circle"
    elif variant == "ellipse_uniform_angle":
        x, y = 1.55 * np.cos(t), 0.78 * np.sin(t)
        label = "Ellipse"
    elif variant == "ellipse_high_aspect":
        x, y = 1.82 * np.cos(t), 0.58 * np.sin(t)
        label = "Ellipse\nhigher aspect"
    else:
        raise ValueError(f"Unknown 1D sketch variant {variant!r}")
    ax.plot(x, y, color="0.52", lw=2.4, zorder=1)
    keep = np.linspace(0, t.size - 1, 90, dtype=int)
    ax.scatter(x[keep], y[keep], c=np.rad2deg(t[keep]), cmap="twilight_shifted", vmin=0, vmax=360, s=18, edgecolors="white", linewidths=0.25, zorder=2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Latent manifold")
    ax.text(0.5, -0.14, label, transform=ax.transAxes, ha="center", va="top", fontsize=10.0, color="0.25")
    ax.margins(0.18)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_pref_histogram(ax: plt.Axes, pref_deg: np.ndarray, color: str) -> None:
    bins = np.linspace(0.0, 360.0, 25)
    ax.hist(np.asarray(pref_deg)[np.isfinite(pref_deg)] % 360.0, bins=bins, color=color, alpha=0.84, edgecolor="white", linewidth=0.6)
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_ylabel("Units")
    ax.set_title("Preferred stimulus")
    clean_axis(ax)


def draw_width_scatter(ax: plt.Axes, pref_deg: np.ndarray, width_deg: np.ndarray, color: str, ylabel: str = "FWHM (deg)") -> int:
    pref_deg = np.asarray(pref_deg, float) % 360.0
    width_deg = np.asarray(width_deg, float)
    ok = np.isfinite(pref_deg) & np.isfinite(width_deg)
    ax.scatter(pref_deg[ok], width_deg[ok], s=36, color=color, alpha=0.58, linewidths=0)
    centers = np.linspace(0.0, 360.0, 181)
    mean = COMBINED.circular_running_mean(pref_deg[ok], width_deg[ok], centers, 27.0)
    ax.plot(centers, mean, color="black", lw=3.0)
    ax.set_xlim(0, 360)
    ax.set_ylim(bottom=0)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_ylabel(ylabel)
    ax.set_title("Tuning widths")
    clean_axis(ax)
    return int(ok.sum())


def draw_single_fi(ax: plt.Axes, x: np.ndarray, fi: np.ndarray, color: str) -> None:
    ax.plot(x, normalize_curve(fi), color=color, lw=3.0)
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_ylabel("Norm. FI")
    ax.set_title("Fisher information")
    clean_axis(ax)


def draw_multi_elevation_fi(ax: plt.Axes, curves: Dict[float, Tuple[np.ndarray, np.ndarray]]) -> None:
    colors = {-45.0: "#3b6fb6", 0.0: "#333333", 45.0: "#c44e52"}
    shared_max = max(float(np.nanmax(fi)) for _, fi in curves.values())
    shared_max = shared_max if shared_max > 0 else 1.0
    for el in [-45.0, 0.0, 45.0]:
        x, fi = curves[el]
        ax.plot(x, np.asarray(fi, float) / shared_max, color=colors[el], lw=2.8, label=f"{el:g} deg")
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_ylabel("Norm. FI")
    ax.set_title("Fisher information")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.57, 0.56), fontsize=8.5, handlelength=1.35, labelspacing=0.25)
    clean_axis(ax)


def draw_rdm_panel(ax: plt.Axes, D: np.ndarray, vmax: float, title: str = "RDM") -> None:
    ax.imshow(D, origin="lower", cmap="viridis", vmin=0.0, vmax=vmax, extent=[0, 360, 0, 360], aspect="equal", interpolation="nearest")
    ax.set_xticks([0, 180, 360])
    ax.set_yticks([0, 180, 360])
    ax.set_xlabel("Azimuth")
    ax.set_ylabel("Azimuth")
    ax.set_title(title)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)


def draw_input_manifold_preference_schematic(ax: plt.Axes) -> None:
    """Conceptual ellipsoid manifold with preferred points concentrated near its major axis."""
    theta = np.linspace(0.0, 2.0 * np.pi, 480, endpoint=False)
    ellipse_center = np.array([1.38, 0.0])
    major_radius = 2.95
    minor_radius = 0.92
    ellipse = ellipse_center + np.column_stack([major_radius * np.cos(theta), minor_radius * np.sin(theta)])
    ax.plot(ellipse[:, 0], ellipse[:, 1], color="0.22", lw=3.35, zorder=3)

    origin = np.array([-4.30, -1.58])
    axes = [
        np.array([3.52, 0.0]),
        np.array([2.54, 1.46]),
        np.array([0.56, 2.40]),
        np.array([2.56, -0.47]),
        np.array([1.45, 1.92]),
        np.array([1.92, -1.20]),
    ]
    labels = ["feature 1", "feature 2", "feature 3", "", "", "feature N"]
    label_xy = [
        origin + axes[0] + np.array([0.76, -0.19]),
        np.array([-2.24, -0.78]),
        origin + axes[2] + np.array([0.04, 0.32]),
        None,
        None,
        np.array([-2.76, -2.25]),
    ]
    for i, (direction, label) in enumerate(zip(axes, labels)):
        alpha = 1.0 if i < 3 else 0.46
        ax.annotate(
            "",
            xy=origin + direction,
            xytext=origin,
            arrowprops=dict(arrowstyle="-|>", lw=4.10 if i < 3 else 3.05, color="0.12", alpha=alpha, mutation_scale=25),
            zorder=1,
        )
        if label:
            ax.text(*label_xy[i], label, ha="center", va="center", fontsize=14.0, color="0.12" if i < 3 else "0.35")

    # More preferred points near the long axis than near the minor axis.
    rng = np.random.default_rng(20260920)
    major_a = rng.vonmises(mu=0.0, kappa=18.0, size=52)
    major_b = rng.vonmises(mu=np.pi, kappa=18.0, size=52)
    background = rng.uniform(0.0, 2.0 * np.pi, size=36)
    point_theta = np.concatenate([major_a, major_b, background])
    point_xy = ellipse_center + np.column_stack([major_radius * np.cos(point_theta), minor_radius * np.sin(point_theta)])
    is_major = np.r_[np.ones(104, dtype=bool), np.zeros(36, dtype=bool)]
    ax.scatter(point_xy[~is_major, 0], point_xy[~is_major, 1], s=38, color="#5f7fa6", alpha=0.58, edgecolor="white", linewidth=0.50, zorder=4)
    ax.scatter(point_xy[is_major, 0], point_xy[is_major, 1], s=58, color="#d55e00", alpha=0.80, edgecolor="white", linewidth=0.55, zorder=5)

    ax.plot(ellipse_center[0] + np.array([-major_radius, major_radius]), [0, 0], color="#d55e00", lw=3.0, ls=(0, (2.0, 2.2)), alpha=0.80, zorder=2)
    ax.text(ellipse_center[0], 0.23, "major axis", ha="center", va="bottom", fontsize=14.2, color="#a84300")
    ax.text(
        0.50,
        0.98,
        "Input manifold geometry biases where downstream units prefer to lie",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=16.0,
        color="0.08",
    )
    ax.text(
        0.825,
        0.900,
        "learned preferred directions\ncluster near the long axis",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=15.4,
        color="#a84300",
        linespacing=1.05,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 2.2},
    )
    ax.annotate(
        "",
        xy=(ellipse_center[0] + major_radius - 0.04, 0.06),
        xytext=(5.55, 1.20),
        arrowprops=dict(arrowstyle="-|>", lw=2.95, color="#a84300", mutation_scale=23, connectionstyle="arc3,rad=-0.10"),
    )
    ax.text(
        0.63,
        0.265,
        "sparse learned preferred directions also tile the rest of the manifold",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=13.0,
        color="#4d6684",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.76, "pad": 1.5},
    )
    ax.set_xlim(-4.82, 5.82)
    ax.set_ylim(-2.42, 2.08)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def high_aspect_ellipse_1d_data(method: str = "nmf_fro") -> Dict[str, np.ndarray]:
    """Load or compute a stronger-aspect 1D ellipse condition for the combined toy figure."""
    cache = OUTDIR / f"toy_model_1d_ellipse_high_aspect__{method}.npz"
    ellipse_a = 5.2
    ellipse_b = 1.55
    seed = 876
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            cached = {key: data[key] for key in data.files}
        cache_matches = (
            int(np.asarray(cached.get("seed", -1))) == seed
            and np.isclose(float(np.asarray(cached.get("ellipse_a", np.nan))), ellipse_a)
            and np.isclose(float(np.asarray(cached.get("ellipse_b", np.nan))), ellipse_b)
        )
        if cache_matches:
            return cached

    args = SimpleNamespace(
        methods=[method],
        A=360,
        D=512,
        K=64,
        n_runs=16,
        seed=seed,
        max_iter=800,
        embedding="isonormal",
        rectify="relu",
        norm="row_l2",
        rdm_metric="cosine",
        circle_radius=10.0,
        circle_uneven_warp_mode="density",
        circle_uneven_warp_amp=0.55,
        circle_uneven_warp_freq=2,
        circle_uneven_warp_phase_deg=180.0,
        circle_uneven_density_mix=0.75,
        fine_deg=1.0,
        fi_smooth_sigma_deg=4.0,
        fano=1.0,
        floor_frac=0.02,
        floor_abs=1e-9,
    )
    theta = np.linspace(0.0, 2.0 * np.pi, int(args.A), endpoint=False)
    Z = BASE.latent_ellipse(theta, a=ellipse_a, b=ellipse_b, rot_deg=0.0)
    summary = TOY.run_methods_on_1d(Z, theta, theta, args)[method]
    D_code = TOY.compute_rdm(summary["R_pool"], metric=str(args.rdm_metric))
    np.savez_compressed(
        cache,
        R_pool=summary["R_pool"],
        FI_x=summary["FI_x"],
        FI=summary["FI"],
        D_code=D_code,
        G_in=summary["G_in"],
        D_input=summary["D_input"],
        ellipse_a=np.asarray(ellipse_a),
        ellipse_b=np.asarray(ellipse_b),
        method=np.asarray(method),
        seed=np.asarray(args.seed),
        n_runs=np.asarray(args.n_runs),
        K=np.asarray(args.K),
    )
    with np.load(cache, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def combined_1d_row_data(variant: str, method: str = "nmf_fro") -> Dict[str, np.ndarray]:
    """Load the highest-run cached 1D row available for the combined figure."""
    stable_cache = OUTDIR / f"toy_model_1d_{variant}_14stable__{method}.npz"
    if stable_cache.exists():
        with np.load(stable_cache, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    expanded_cache = OUTDIR / f"toy_model_1d_{variant}_26runs__{method}.npz"
    if expanded_cache.exists():
        with np.load(expanded_cache, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}
    if variant == "ellipse_high_aspect":
        return high_aspect_ellipse_1d_data(method)
    with np.load(TOY_INPUT_DIR / f"one_d_{variant}__{method}.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def make_combined_1d_2d_toy_model_figure(
    *,
    include_input_schematic: bool = False,
    output_stem: str = "toy_model_nnmf_1d_and_2d_ellipsoid_combined_20260920",
) -> None:
    set_style()
    row_specs = [
        ("1d", "circle_ordered", "nmf_fro", "NNMF\n1D circle", "#6a994e"),
        ("1d", "ellipse_uniform_angle", "nmf_fro", "NNMF\n1D ellipse", "#6a994e"),
        ("1d", "ellipse_high_aspect", "nmf_fro", "NNMF\n1D ellipse\nhigher aspect", "#6a994e"),
        ("2d", "ellipsoid_2d", "nmf_fro", "NNMF\n2D ellipsoid", "#6a994e"),
    ]
    width_cfg = BASE.WidthCfg(baseline_mode="tailmean", baseline_q=0.1, tail_frac=0.2, smooth_sigma=1.0, upsample=4)
    one_d_data = {}
    two_d_data = {}
    rdm_display_arrays = []
    for _, variant, method, _, _ in row_specs:
        if variant != "ellipsoid_2d":
            one_d_data[(variant, method)] = combined_1d_row_data(variant, method)
            rdm_display_arrays.append(one_d_data[(variant, method)]["D_code"][::4, ::4])
        else:
            if method in two_d_data:
                continue
            with np.load(OUTDIR / f"ellipsoid_2d_pref__{method}.npz", allow_pickle=False) as pref, np.load(OUTDIR / f"ellipsoid_2d_azimuth_rdms__{method}.npz", allow_pickle=False) as rd:
                curves = {}
                for el in [-45.0, 0.0, 45.0]:
                    with np.load(OUTDIR / f"ellipsoid_2d_slice_fi__{method}__el{el:g}.npz", allow_pickle=False) as fd:
                        curves[el] = (fd["azimuth"], fd["FI"])
                two_d_data[method] = (
                    {key: pref[key] for key in pref.files},
                    {key: rd[key] for key in rd.files},
                    curves,
                )
                rdm_display_arrays.append(rd["D_el_0p0"])
    rdm_vmax = float(np.nanquantile(np.concatenate([np.ravel(D) for D in rdm_display_arrays]), 0.985))
    rdm_vmax = rdm_vmax if rdm_vmax > 0 else 1.0

    n_rows = 5 if include_input_schematic else 4
    fig_height = 16.2 if include_input_schematic else 11.0
    fig = plt.figure(figsize=(17.2, fig_height), constrained_layout=False)
    gs = GridSpec(
        n_rows,
        5,
        figure=fig,
        left=0.105,
        right=0.985,
        top=0.965,
        bottom=0.055 if include_input_schematic else 0.065,
        wspace=0.46,
        hspace=0.34 if include_input_schematic else 0.39,
        width_ratios=[0.98, 1.18, 1.20, 1.12, 0.88],
        height_ratios=[1, 1, 1, 1, 2.75] if include_input_schematic else None,
    )
    rows = []
    panel_letter_ord = ord("F")
    for r, (kind, variant, method, row_label, color) in enumerate(row_specs):
        if kind == "2d":
            ax0 = fig.add_subplot(gs[r, 0], projection="3d")
        else:
            ax0 = fig.add_subplot(gs[r, 0])
        ax1 = fig.add_subplot(gs[r, 1])
        ax2 = fig.add_subplot(gs[r, 2])
        ax3 = fig.add_subplot(gs[r, 3])
        ax4 = fig.add_subplot(gs[r, 4])
        for ax in (ax0, ax1, ax2, ax3, ax4):
            if hasattr(ax, "text2D"):
                ax.text2D(-0.16, 1.18, chr(panel_letter_ord), transform=ax.transAxes,
                          ha="left", va="top", fontsize=17, fontweight="normal",
                          clip_on=False)
            else:
                ax.text(-0.16, 1.18, chr(panel_letter_ord), transform=ax.transAxes,
                        ha="left", va="top", fontsize=17, fontweight="normal",
                        clip_on=False)
            panel_letter_ord += 1
        if kind == "1d":
            data = one_d_data[(variant, method)]
            theta = np.linspace(0.0, 2.0 * np.pi, data["R_pool"].shape[0], endpoint=False)
            pref, _, width = BASE.compute_tuning(theta, sanitize_response(data["R_pool"]), width_cfg)
            pref_deg = np.rad2deg(pref) % 360.0
            width_deg = np.rad2deg(width)
            draw_latent_1d_sketch(ax0, variant)
            draw_pref_histogram(ax1, pref_deg, color)
            n_width = draw_width_scatter(ax2, pref_deg, width_deg, color, ylabel="FWHM (deg)")
            draw_single_fi(ax3, data["FI_x"], data["FI"], color)
            draw_rdm_panel(ax4, data["D_code"][::4, ::4], rdm_vmax, title="RDM")
            rows.append({"row": row_label.replace("\n", " "), "kind": kind, "method": method, "n_preferred": int(np.isfinite(pref_deg).sum()), "n_width": n_width, "median_width_deg": float(np.nanmedian(width_deg)), "fi_peak_azimuth_deg": float(data["FI_x"][int(np.nanargmax(data["FI"]))])})
        else:
            pref_data, rdm_data, curves = two_d_data[method]
            R, az_vals_pooled, el_vals_pooled = pooled_ellipsoid_2d_response(method)
            width_pref_az, width_az = collapsed_azimuth_widths(R, len(el_vals_pooled), len(az_vals_pooled))
            pref_az = np.asarray(pref_data["pref_az"], float)
            n_units = min(len(pref_az), len(width_az))
            draw_latent_ellipsoid_3d(ax0)
            ok_pref = np.isfinite(pref_data["pref_az"]) & np.isfinite(pref_data["pref_el"])
            ax1.scatter(pref_data["pref_az"][ok_pref] % 360.0, pref_data["pref_el"][ok_pref], s=36, color=color, alpha=0.66, linewidths=0)
            ax1.set_xlim(0, 360)
            ax1.set_ylim(-90, 90)
            ax1.set_xticks([0, 90, 180, 270, 360])
            ax1.set_yticks([-90, -45, 0, 45, 90])
            ax1.set_ylabel("Elevation (deg)")
            ax1.set_title("Preferred stimulus")
            clean_axis(ax1)
            n_width = draw_width_scatter(ax2, pref_az[:n_units], width_az[:n_units], color, ylabel="Azimuth FWHM (deg)")
            draw_multi_elevation_fi(ax3, curves)
            draw_rdm_panel(ax4, rdm_data["D_el_0p0"], rdm_vmax, title="RDM, 0 deg")
            rows.append({"row": row_label.replace("\n", " "), "kind": kind, "method": method, "n_preferred": int(ok_pref.sum()), "n_width": n_width, "median_width_deg": float(np.nanmedian(width_az)), "fi_peak_azimuth_deg": float(curves[0.0][0][int(np.nanargmax(curves[0.0][1]))])})
        if hasattr(ax0, "text2D"):
            ax0.text2D(-0.24, 0.5, row_label, transform=ax0.transAxes,
                       ha="right", va="center", fontsize=12.0,
                       linespacing=1.10, clip_on=False)
        else:
            ax0.text(-0.24, 0.5, row_label, transform=ax0.transAxes,
                     ha="right", va="center", fontsize=12.0,
                     linespacing=1.10, clip_on=False)
        if r > 0:
            for ax in (ax0, ax1, ax2, ax3, ax4):
                ax.set_title("")
        if r < len(row_specs) - 1:
            for ax in (ax1, ax2, ax3, ax4):
                ax.set_xlabel("")
        else:
            ax1.set_xlabel("Azimuth (deg)")
            ax2.set_xlabel("Preferred azimuth (deg)")
            ax3.set_xlabel("Azimuth (deg)")
    if include_input_schematic:
        ax_schematic = fig.add_subplot(gs[4, :])
        draw_input_manifold_preference_schematic(ax_schematic)
        ax_schematic.text(-0.055, 1.03, "Z", transform=ax_schematic.transAxes,
                          ha="left", va="top", fontsize=17, fontweight="normal",
                          clip_on=False)
    pd.DataFrame(rows).to_csv(OUTDIR / f"{output_stem}_summary.csv", index=False)
    savefig(fig, OUTDIR / output_stem)


def make_schematic_surfaces(n: int = 36) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
    u = np.linspace(-2.2, 2.2, n)
    v = np.linspace(-1.6, 1.6, n)
    U, V = np.meshgrid(u, v)
    Z0 = 0.35 * np.sin(1.3 * U) + 0.22 * np.cos(1.9 * V)
    X1 = 0.88 * U + 0.42 * np.sin(1.25 * V)
    Y1 = 1.12 * V + 0.28 * np.sin(1.1 * U)
    Z1 = 0.75 * Z0 + 0.38 * np.sin(0.8 * U - 0.4 * V)
    X2 = 0.65 * X1 - 0.55 * Y1 + 0.18 * np.sin(Z1)
    Y2 = 0.48 * X1 + 0.82 * Y1 + 0.25 * np.sin(1.1 * X1)
    Z2 = 0.55 * Z1 + 0.44 * np.sin(0.6 * X1 + 0.8 * Y1)
    return (U, V, Z0), (X1, Y1, Z1), (X2, Y2, Z2)


def project_surface(surface, elev_deg=29.0, azim_deg=-53.0) -> np.ndarray:
    X, Y, Z = surface
    P = np.stack([X, Y, Z], axis=-1)
    az = np.deg2rad(azim_deg)
    el = np.deg2rad(elev_deg)
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1.0]])
    rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    return P @ (rx @ rz).T


def draw_surface(ax, surface, title: str, gray_bg: bool = True) -> None:
    P = project_surface(surface)
    angle = np.mod(np.arctan2(surface[1], surface[0]), 2 * np.pi)
    colors = plt.get_cmap("turbo")(angle / (2 * np.pi))
    colors[..., :3] = 0.82 * colors[..., :3] + 0.18
    polygons, fcols, depths = [], [], []
    for i in range(P.shape[0] - 1):
        for j in range(P.shape[1] - 1):
            q = P[[i, i, i + 1, i + 1], [j, j + 1, j + 1, j], :]
            polygons.append(q[:, :2])
            fcols.append(colors[i, j])
            depths.append(np.mean(q[:, 2]))
    order = np.argsort(depths)
    coll = PolyCollection([polygons[k] for k in order], facecolors=[fcols[k] for k in order], edgecolors=(0.62, 0.62, 0.62, 0.55), linewidths=0.45)
    ax.add_collection(coll)
    idxs = [(8, 10), (14, 18), (20, 24), (27, 16)]
    pts = []
    for idx in idxs:
        pts.append(P[idx[0], idx[1], :2])
    pts = np.asarray(pts)
    ax.plot(pts[:, 0], pts[:, 1], color="#111111", lw=2.2, alpha=0.85, zorder=7)
    ax.scatter(pts[:, 0], pts[:, 1], c=["#d73027", "#4575b4", "#1a9850", "#984ea3"], s=58, edgecolors="white", linewidths=1.1, zorder=8)
    xy = P[:, :, :2].reshape(-1, 2)
    lo, hi = np.nanmin(xy, axis=0), np.nanmax(xy, axis=0)
    pad = 0.09 * np.nanmax(hi - lo)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if gray_bg:
        ax.set_facecolor("#eeeeee")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, pad=3)


def draw_small_colorwheel(ax) -> None:
    n = 80
    x = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(x, x)
    R = np.hypot(X, Y)
    A = np.mod(np.arctan2(Y, X), 2 * np.pi)
    img = plt.get_cmap("turbo")(A / (2 * np.pi))
    img[..., 3] = (R <= 1).astype(float)
    ax.imshow(img, origin="lower", extent=[-1, 1, -1, 1])
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Stimulus angle", fontsize=8.8, pad=1)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_mini_rdm(ax, title: str, nonuniform: bool = False) -> None:
    theta = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    if nonuniform:
        phi = BASE.warp_angle(theta, mode="density", warp_amp=0.7, warp_freq=2, warp_phase_deg=180, density_mix=0.85)
        Z = np.column_stack([2.4 * np.cos(phi), 0.7 * np.sin(phi)])
    else:
        Z = np.column_stack([np.cos(theta), np.sin(theta)])
    D = np.sqrt(np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2))
    ax.imshow(D, origin="lower", cmap="viridis", interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9.5)
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_figure1_geometric_inheritance() -> None:
    set_style()
    surfaces = make_schematic_surfaces()
    fig = plt.figure(figsize=(13.5, 6.9), facecolor="white")
    gs = GridSpec(2, 4, figure=fig, left=0.045, right=0.975, top=0.925, bottom=0.08, wspace=0.20, hspace=0.35, width_ratios=[1, 1, 1, 0.62])
    titles = ["Input representation", "Intermediate population", "Downstream population"]
    for c, (surface, title) in enumerate(zip(surfaces, titles)):
        ax = fig.add_subplot(gs[0, c])
        draw_surface(ax, surface, title)
    for c in [0, 1]:
        fig.patches.append(FancyArrowPatch((0.285 + 0.225 * c, 0.68), (0.352 + 0.225 * c, 0.68), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=18, lw=2.2, color="0.1"))
    axw = fig.add_subplot(gs[0, 3])
    draw_small_colorwheel(axw)
    axw.text(0.5, -0.14, "Colored points denote\nmatched stimuli", transform=axw.transAxes, ha="center", va="top", fontsize=9)

    ax_text = fig.add_subplot(gs[1, 0])
    ax_text.set_facecolor("#eeeeee")
    ax_text.set_xticks([])
    ax_text.set_yticks([])
    for spine in ax_text.spines.values():
        spine.set_visible(False)
    ax_text.text(0.05, 0.78, "A. Geometric inheritance", fontsize=13, fontweight="normal", transform=ax_text.transAxes)
    ax_text.text(0.05, 0.54, "Stimulus relationships are transformed,\nbut nearby and distant pairs tend to\nremain organized by the upstream manifold.", fontsize=10.5, linespacing=1.25, transform=ax_text.transAxes)
    ax_text.text(0.05, 0.20, "The black path marks the same ordered\nstimulus section across stages.", fontsize=9.8, color="0.25", linespacing=1.25, transform=ax_text.transAxes)
    axr1 = fig.add_subplot(gs[1, 1])
    axr2 = fig.add_subplot(gs[1, 2])
    draw_mini_rdm(axr1, "Uniform geometry", nonuniform=False)
    draw_mini_rdm(axr2, "Warped geometry", nonuniform=True)
    ax_ec = fig.add_subplot(gs[1, 3])
    ax_ec.set_facecolor("#eeeeee")
    th = np.linspace(0, 360, 181)
    prior = 0.45 + 0.55 * (np.exp(-0.5 * (circular_distance_deg(th, 90) / 36) ** 2) + np.exp(-0.5 * (circular_distance_deg(th, 270) / 36) ** 2))
    prior /= np.max(prior)
    ax_ec.plot(th, prior, color="#333333", lw=2.4)
    ax_ec.fill_between(th, 0, prior, color="#999999", alpha=0.35)
    ax_ec.set_title("B. Nonuniform sampling")
    ax_ec.set_xlabel("Stimulus angle")
    ax_ec.set_ylabel("Relative prior")
    ax_ec.set_xlim(0, 360)
    ax_ec.set_xticks([0, 90, 180, 270, 360])
    ax_ec.set_yticks([])
    clean_axis(ax_ec)
    savefig(fig, OUTDIR / "figure1_geometric_inheritance_gray_effcoding_20260917")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outdir", type=Path, default=OUTDIR)
    p.add_argument("--A", type=int, default=360)
    p.add_argument("--D", type=int, default=512)
    p.add_argument("--K", type=int, default=64)
    p.add_argument("--n-runs", type=int, default=16)
    p.add_argument("--seed", type=int, default=876)
    p.add_argument("--max-iter", type=int, default=800)
    p.add_argument("--circle-radius", type=float, default=10.0)
    p.add_argument("--circle-uneven-warp-amp", type=float, default=0.55)
    p.add_argument("--circle-uneven-density-mix", type=float, default=0.75)
    p.add_argument("--ellipse-a", type=float, default=4.0)
    p.add_argument("--ellipse-b", type=float, default=2.0)
    p.add_argument("--fi-smooth-sigma-deg", type=float, default=4.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    global OUTDIR
    OUTDIR = Path(args.outdir)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    set_style()
    run_simple_diagnostics(args)
    make_combined_without_uneven()
    make_centroid_bce_only()
    make_elevation_slice_rdm_distance()
    make_2d_toy_ellipsoid_widths()
    make_figure1_geometric_inheritance()
    print(f"[done] wrote additional diagnostics to {OUTDIR.resolve()}")


if __name__ == "__main__":
    main()
