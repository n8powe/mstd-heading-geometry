#!/usr/bin/env python3
"""
Requested toy/simple model variants without editing the legacy toy scripts.

Outputs:
  1. Circle FI with ordered vs nonuniform theta-to-manifold spacing.
  2. Ellipse 1D FI with uniform-angle vs equal-arc-length point spacing.
  3. 2D ellipsoid preferred-stimulus scatter and 1D FI slices at -45/0/+45 deg.

The script imports the existing toy model functions and avoids MDS panels.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


BASE = load_module("toy_circle_base", Path(__file__).with_name("circle_warped_conic_methods_compare_pubfig.py"))
ELLIPSOID = load_module("toy_ellipsoid_base", Path(__file__).with_name("ellipsoid_manifold_methods_compare2d_prefscatter.py"))


def savefig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def set_publication_style() -> None:
    plt.rcParams.update({
        "font.size": 15,
        "axes.titlesize": 17,
        "axes.labelsize": 16,
        "axes.linewidth": 2.0,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "lines.linewidth": 3.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def stable_method_seed(method: str) -> int:
    return int(sum((i + 1) * ord(ch) for i, ch in enumerate(str(method))) % 100_000)


def variant_label(name: str) -> str:
    labels = {
        "circle_ordered": "Circle ordered",
        "circle_uneven_spacing": "Circle uneven spacing",
        "circle_randomized_theta_to_points": "Circle uneven spacing",
        "ellipse_uniform_angle": "Ellipse uniform angle",
        "ellipse_even_arclength": "Ellipse equal arc length",
    }
    return labels.get(str(name), str(name).replace("_", " "))


def method_label(method: str) -> str:
    return str(method).replace("_", " ").upper() if str(method) == "ica_relu" else str(method).replace("_", " ")


def style_axis(ax) -> None:
    ax.tick_params(width=1.8, length=7, pad=4)
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)


def compute_rdm(X_cond_x_unit: np.ndarray, metric: str = "cosine", eps: float = 1e-12) -> np.ndarray:
    X = np.nan_to_num(np.asarray(X_cond_x_unit, float), nan=0.0, posinf=0.0, neginf=0.0)
    metric = str(metric).lower()
    if X.ndim != 2:
        raise ValueError("X_cond_x_unit must be 2D")
    if metric == "euclidean":
        s = np.sum(X * X, axis=1, keepdims=True)
        D2 = np.maximum(0.0, s + s.T - 2.0 * np.einsum("ik,jk->ij", X, X))
        return np.sqrt(D2)
    if metric == "cosine":
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)
        S = np.clip(np.einsum("ik,jk->ij", Xn, Xn), -1.0, 1.0)
        return 1.0 - S
    if metric == "correlation":
        Xc = X - np.mean(X, axis=1, keepdims=True)
        Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + eps)
        S = np.clip(np.einsum("ik,jk->ij", Xn, Xn), -1.0, 1.0)
        return 1.0 - S
    raise ValueError("rdm metric must be euclidean, cosine, or correlation")


def plot_rdm_panel(
    ax,
    D: np.ndarray,
    *,
    title: str,
    vmax: float,
    tick_values: Sequence[float] = (0.0, 90.0, 180.0, 270.0, 360.0),
) -> None:
    ax.imshow(
        D,
        origin="lower",
        interpolation="nearest",
        cmap="viridis",
        vmin=0.0,
        vmax=float(vmax),
        extent=[0.0, 360.0, 0.0, 360.0],
        aspect="equal",
    )
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Azimuth (deg)")
    ax.set_xticks(list(tick_values))
    ax.set_yticks(list(tick_values))
    ax.set_xlim(0, 360)
    ax.set_ylim(0, 360)
    ax.tick_params(axis="x", rotation=45)
    style_axis(ax)


def add_rdm_colorbar(fig, axes, vmax: float, metric: str) -> None:
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin=0.0, vmax=float(vmax)))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=axes, fraction=0.026, pad=0.018)
    cb.set_label(f"{str(metric).capitalize()} distance")
    cb.ax.tick_params(width=1.6, length=5, labelsize=13)
    cb.outline.set_linewidth(1.6)


def safe_rdm_vmax(rdms: Sequence[np.ndarray]) -> float:
    vals = [float(np.nanmax(D)) for D in rdms if np.isfinite(D).any()]
    vmax = max(vals) if vals else 1.0
    return vmax if vmax > 0 else 1.0


def periodic_interp(x_deg: np.ndarray, y: np.ndarray, x_dense_deg: np.ndarray) -> np.ndarray:
    x = np.asarray(x_deg, float) % 360.0
    y = np.asarray(y, float)
    order = np.argsort(x)
    x = x[order]
    y = y[order]
    if np.unique(x).size != x.size:
        raise ValueError("Periodic interpolation needs unique theta labels")
    cs = CubicSpline(np.r_[x, 360.0], np.r_[y, y[0]], bc_type="periodic")
    return cs(np.asarray(x_dense_deg, float) % 360.0)


def circular_derivative_deg(y: np.ndarray, step_deg: float) -> np.ndarray:
    return (np.roll(y, -1) - np.roll(y, 1)) / (2.0 * float(step_deg))


def population_fi_from_curves(
    curves_units_x_cond: np.ndarray,
    theta_cond: np.ndarray,
    *,
    fine_deg: float,
    smooth_sigma_deg: float,
    fano: float,
    floor_frac: float,
    floor_abs: float,
) -> Tuple[np.ndarray, np.ndarray]:
    theta_deg = np.rad2deg(np.asarray(theta_cond, float)) % 360.0
    az_dense = np.arange(0.0, 360.0, float(fine_deg))
    dense = []
    sigma = float(smooth_sigma_deg) / float(fine_deg)
    for row in np.asarray(curves_units_x_cond, float):
        yd = periodic_interp(theta_deg, row, az_dense)
        yd = np.maximum(yd, 0.0)
        if sigma > 0:
            yd = gaussian_filter1d(yd, sigma=sigma, mode="wrap")
        dense.append(yd)
    M = np.vstack(dense)
    peaks = np.max(M, axis=1, keepdims=True)
    var = float(fano) * M + float(floor_abs) + float(floor_frac) * peaks
    dM = np.vstack([circular_derivative_deg(row, fine_deg) for row in M])
    FI = np.sum((dM * dM) / np.maximum(var, 1e-12), axis=0)
    return az_dense, FI


def ellipse_arclength_theta(n: int, a: float, b: float) -> np.ndarray:
    n_fine = max(20 * int(n), 200_000)
    th = np.linspace(0.0, 2.0 * np.pi, n_fine + 1)
    speed = np.sqrt(float(a) ** 2 * np.sin(th) ** 2 + float(b) ** 2 * np.cos(th) ** 2)
    dt = 2.0 * np.pi / n_fine
    s = np.zeros(n_fine + 1)
    s[1:] = np.cumsum(0.5 * (speed[:-1] + speed[1:]) * dt)
    return np.interp(np.linspace(0.0, s[-1], int(n), endpoint=False), s, th)


def toy_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        D=int(args.D),
        K=int(args.K),
        seed=int(args.seed),
        n_runs=int(args.n_runs),
        ambient_rot=False,
        embedding=str(args.embedding),
        rectify=str(args.rectify),
        shift_eps=1e-3,
        norm=str(args.norm),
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
        rdm_metric=str(args.rdm_metric),
        ica_var_threshold=0.99,
        ica_n_components=None,
        ica_fill_mode="subspace_random",
    )


def run_methods_on_1d(
    Z: np.ndarray,
    theta_metric: np.ndarray,
    theta_label: np.ndarray,
    args: argparse.Namespace,
) -> Dict[str, Dict]:
    base_args = toy_args(args)
    summaries: Dict[str, Dict] = {}
    for method in args.methods:
        R_runs = []
        G_runs = []
        D_runs = []
        for run_idx in range(int(args.n_runs)):
            run_seed = int(args.seed) + run_idx
            rng = np.random.default_rng([int(args.seed), run_idx, stable_method_seed(method)])
            X, G_in, D_input, _ = BASE.make_dataset(Z, theta_metric, base_args, seed=run_seed)
            res = BASE._dispatch_method(method, X, base_args, run_seed=run_seed, run_rng=rng)
            R = BASE.choose_method_response(res, response_space="auto", coef_infer_loss="frob_nnls")
            R_runs.append(R)
            G_runs.append(G_in)
            D_runs.append(D_input)
        R_pool = np.concatenate(R_runs, axis=1)
        FI_x, FI = population_fi_from_curves(
            R_pool.T,
            theta_label,
            fine_deg=float(args.fine_deg),
            smooth_sigma_deg=float(args.fi_smooth_sigma_deg),
            fano=float(args.fano),
            floor_frac=float(args.floor_frac),
            floor_abs=float(args.floor_abs),
        )
        summaries[method] = {
            "R_pool": R_pool,
            "FI_x": FI_x,
            "FI": FI,
            "FI_cv": float(np.nanstd(FI) / (np.nanmean(FI) + 1e-12)),
            "G_in": np.nanmean(np.vstack(G_runs), axis=0),
            "D_input": np.nanmean(np.stack(D_runs), axis=0),
        }
    return summaries


def make_1d_variants(args: argparse.Namespace) -> Dict[str, Dict[str, Dict]]:
    n = int(args.A)
    theta_ref = np.linspace(0, 2 * np.pi, n, endpoint=False)
    Z_circle, _ = BASE.latent_circle_warped(
        theta_ref,
        radius=float(args.circle_radius),
        circle_rot_deg=0.0,
        warp_mode="none",
        warp_amp=0.0,
        warp_freq=1,
        warp_phase_deg=0.0,
        power_compress=1.0,
        density_mix=0.0,
    )
    Z_circle_uneven, _ = BASE.latent_circle_warped(
        theta_ref,
        radius=float(args.circle_radius),
        circle_rot_deg=0.0,
        warp_mode=str(args.circle_uneven_warp_mode),
        warp_amp=float(args.circle_uneven_warp_amp),
        warp_freq=int(args.circle_uneven_warp_freq),
        warp_phase_deg=float(args.circle_uneven_warp_phase_deg),
        power_compress=1.0,
        density_mix=float(args.circle_uneven_density_mix),
    )
    theta_arc = ellipse_arclength_theta(n, float(args.ellipse_a), float(args.ellipse_b))
    variants = {
        "circle_ordered": (Z_circle, theta_ref, theta_ref),
        "circle_uneven_spacing": (Z_circle_uneven, theta_ref, theta_ref),
        "ellipse_uniform_angle": (BASE.latent_ellipse(theta_ref, a=float(args.ellipse_a), b=float(args.ellipse_b), rot_deg=0.0), theta_ref, theta_ref),
        "ellipse_even_arclength": (BASE.latent_ellipse(theta_arc, a=float(args.ellipse_a), b=float(args.ellipse_b), rot_deg=0.0), theta_ref, theta_ref),
    }
    return {name: run_methods_on_1d(Z, theta_metric, theta_label, args) for name, (Z, theta_metric, theta_label) in variants.items()}


def plot_1d_variants(outdir: Path, summaries: Dict[str, Dict[str, Dict]], args: argparse.Namespace) -> pd.DataFrame:
    rows = []
    for method in args.methods:
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), constrained_layout=True)
        axes = axes.ravel()
        rdm_by_variant = {}
        for ax, variant in zip(axes, summaries.keys()):
            s = summaries[variant][method]
            FI = s["FI"] / (np.nanmax(s["FI"]) + 1e-12)
            D_code = compute_rdm(s["R_pool"], metric=str(args.rdm_metric))
            rdm_by_variant[variant] = D_code
            ax.plot(s["FI_x"], FI, lw=3.0)
            ax.set_title(f"{variant_label(variant)}\nFI CV={s['FI_cv']:.3f}")
            ax.set_xlim(0, 360)
            ax.set_ylim(0, 1.05)
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.set_xlabel("Input label theta (deg)")
            ax.set_ylabel("Normalized FI")
            ax.grid(alpha=0.18, linewidth=0.8)
            style_axis(ax)
            rows.append({
                "variant": variant,
                "method": method,
                "fi_cv": s["FI_cv"],
                "fi_min": float(np.nanmin(s["FI"])),
                "fi_max": float(np.nanmax(s["FI"])),
                "fi_mean": float(np.nanmean(s["FI"])),
            })
            np.savez_compressed(
                outdir / f"one_d_{variant}__{method}.npz",
                FI_x=s["FI_x"],
                FI=s["FI"],
                G_in=s["G_in"],
                D_input=s["D_input"],
                D_code=D_code,
                R_pool=s["R_pool"],
            )
        fig.suptitle(f"1D toy FI variants: {method_label(method)}", fontweight="bold", fontsize=19)
        savefig(fig, outdir / f"one_d_fi_variants__{method}")

        rdm_fig, rdm_axes = plt.subplots(2, 2, figsize=(10.6, 8.2), constrained_layout=True)
        rdm_axes = rdm_axes.ravel()
        vmax = safe_rdm_vmax(list(rdm_by_variant.values()))
        for ax, variant in zip(rdm_axes, summaries.keys()):
            plot_rdm_panel(ax, rdm_by_variant[variant], title=variant_label(variant), vmax=vmax)
        add_rdm_colorbar(rdm_fig, rdm_axes.tolist(), vmax, str(args.rdm_metric))
        rdm_fig.suptitle(f"1D toy azimuth RDMs: {method_label(method)}", fontweight="bold", fontsize=19)
        savefig(rdm_fig, outdir / f"one_d_azimuth_rdms__{method}")
        np.savez_compressed(
            outdir / f"one_d_azimuth_rdms__{method}.npz",
            theta_deg=np.arange(0.0, 360.0, 360.0 / next(iter(rdm_by_variant.values())).shape[0]),
            **{f"D_{variant}": D for variant, D in rdm_by_variant.items()},
        )
    df = pd.DataFrame(rows)
    df.to_csv(outdir / "one_d_fi_variant_summary.csv", index=False)
    return df


def ellipsoid_args(args: argparse.Namespace) -> SimpleNamespace:
    ns = toy_args(args)
    ns.D = int(args.ellipsoid_D)
    ns.K = int(args.ellipsoid_K)
    ns.n_runs = int(args.ellipsoid_n_runs)
    ns.embedding = str(args.ellipsoid_embedding)
    ns.rectify = str(args.ellipsoid_rectify)
    ns.norm = str(args.ellipsoid_norm)
    ns.rdm_metric = str(args.ellipsoid_rdm_metric)
    return ns


def fi_slices_from_2d_response(Rgrid: np.ndarray, az_vals: np.ndarray, el_vals: np.ndarray, slice_els: Sequence[float], args: argparse.Namespace) -> Dict[float, Tuple[np.ndarray, np.ndarray]]:
    out = {}
    theta = np.deg2rad(np.asarray(az_vals, float))
    for el in slice_els:
        idx = int(np.argmin(np.abs(np.asarray(el_vals, float) - float(el))))
        curves = Rgrid[idx, :, :].T
        x, fi = population_fi_from_curves(
            curves,
            theta,
            fine_deg=float(args.fine_deg),
            smooth_sigma_deg=float(args.fi_smooth_sigma_deg),
            fano=float(args.fano),
            floor_frac=float(args.floor_frac),
            floor_abs=float(args.floor_abs),
        )
        out[float(el_vals[idx])] = (x, fi)
    return out


def run_ellipsoid(args: argparse.Namespace, outdir: Path) -> pd.DataFrame:
    eargs = ellipsoid_args(args)
    az_vals, el_vals, AZ, EL = ELLIPSOID.build_az_el_grid(int(args.n_az), int(args.n_el), -90.0, 90.0)
    Zgrid = ELLIPSOID.latent_ellipsoid(AZ, EL, float(args.ellipsoid_a), float(args.ellipsoid_b), float(args.ellipsoid_c), 0.0, 0.0, 0.0)
    Zflat = Zgrid.reshape(-1, 3)
    az_flat = AZ.ravel()
    el_flat = EL.ravel()
    Xflat, Xgrid, area_in, *_ = ELLIPSOID.make_dataset_2d(Zflat, AZ, EL, eargs, int(args.seed))
    rows = []

    for method in args.methods:
        pref_az_all = []
        pref_el_all = []
        slice_fi_runs: Dict[float, List[np.ndarray]] = {}
        slice_rdm_responses: Dict[float, List[np.ndarray]] = {}
        x_ref = None
        rep_R = None
        for run_idx in range(int(args.ellipsoid_n_runs)):
            run_seed = int(args.seed) + 1000 + run_idx
            rng = np.random.default_rng([int(args.seed), 12345, run_idx, stable_method_seed(method)])
            Xrun, _Xgrid_run, _area_in_run, *_rest = ELLIPSOID.make_dataset_2d(Zflat, AZ, EL, eargs, run_seed)
            res = BASE._dispatch_method(method, Xrun, eargs, run_seed=run_seed, run_rng=rng)
            R = BASE.choose_method_response(res, response_space="auto", coef_infer_loss="frob_nnls")
            if rep_R is None:
                rep_R = R
            pref_az, pref_el, _ = ELLIPSOID.compute_preferred_direction_2d(az_flat, el_flat, R, baseline_mode="min")
            pref_az_all.append(pref_az)
            pref_el_all.append(pref_el)
            Rgrid = R.reshape(AZ.shape[0], AZ.shape[1], -1)
            for el, (x, fi) in fi_slices_from_2d_response(Rgrid, az_vals, el_vals, args.slice_elevations, args).items():
                x_ref = x
                slice_fi_runs.setdefault(el, []).append(fi)
            for el_req in args.slice_elevations:
                idx = int(np.argmin(np.abs(np.asarray(el_vals, float) - float(el_req))))
                el_used = float(el_vals[idx])
                slice_rdm_responses.setdefault(el_used, []).append(Rgrid[idx, :, :])

        pref_az_all_arr = np.concatenate(pref_az_all)
        pref_el_all_arr = np.concatenate(pref_el_all)
        fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.8), constrained_layout=True)
        axes[0].scatter(
            pref_az_all_arr % 360.0,
            pref_el_all_arr,
            s=20,
            alpha=0.58,
            linewidths=0.3,
            edgecolors="white",
        )
        axes[0].set_xlim(0, 360)
        axes[0].set_ylim(-90, 90)
        axes[0].set_xticks([0, 90, 180, 270, 360])
        axes[0].set_yticks([-90, -45, 0, 45, 90])
        axes[0].set_xlabel("Preferred azimuth (deg)")
        axes[0].set_ylabel("Preferred elevation (deg)")
        axes[0].set_title("2D preferred stimulus")
        axes[0].grid(alpha=0.18, linewidth=0.8)
        style_axis(axes[0])

        for el, fis in sorted(slice_fi_runs.items()):
            mean_fi = np.nanmean(np.vstack(fis), axis=0)
            norm_fi = mean_fi / (np.nanmax(mean_fi) + 1e-12)
            axes[1].plot(x_ref, norm_fi, lw=3.0, label=f"{el:g} deg")
            rows.append({
                "method": method,
                "slice_elevation": el,
                "fi_cv": float(np.nanstd(mean_fi) / (np.nanmean(mean_fi) + 1e-12)),
                "fi_min": float(np.nanmin(mean_fi)),
                "fi_max": float(np.nanmax(mean_fi)),
                "fi_mean": float(np.nanmean(mean_fi)),
                "n_pref_points": int(np.isfinite(pref_az_all_arr).sum()),
            })
            np.savez_compressed(outdir / f"ellipsoid_2d_slice_fi__{method}__el{el:g}.npz", azimuth=x_ref, FI=mean_fi)
        axes[1].set_xlim(0, 360)
        axes[1].set_xticks([0, 90, 180, 270, 360])
        axes[1].set_xlabel("Azimuth along slice (deg)")
        axes[1].set_ylabel("Normalized FI")
        axes[1].set_title("1D FI slices")
        axes[1].grid(alpha=0.18, linewidth=0.8)
        axes[1].legend(frameon=False, loc="upper center", ncol=3)
        style_axis(axes[1])
        fig.suptitle(f"2D ellipsoid toy output: {method_label(method)}", fontweight="bold", fontsize=19)
        savefig(fig, outdir / f"ellipsoid_2d_pref_and_fi_slices__{method}")

        rdm_by_el = {}
        for el, response_runs in sorted(slice_rdm_responses.items()):
            R_pool = np.concatenate(response_runs, axis=1)
            rdm_by_el[el] = compute_rdm(R_pool, metric=str(args.rdm_metric))
        rdm_fig, rdm_axes = plt.subplots(1, len(rdm_by_el), figsize=(3.55 * len(rdm_by_el) + 1.2, 3.85), constrained_layout=True)
        rdm_axes = np.atleast_1d(rdm_axes).ravel()
        vmax = safe_rdm_vmax(list(rdm_by_el.values()))
        for ax, (el, D) in zip(rdm_axes, sorted(rdm_by_el.items())):
            plot_rdm_panel(ax, D, title=f"Elevation {el:+.0f} deg", vmax=vmax)
        add_rdm_colorbar(rdm_fig, rdm_axes.tolist(), vmax, str(args.rdm_metric))
        rdm_fig.suptitle(f"2D ellipsoid azimuth RDMs: {method_label(method)}", fontweight="bold", fontsize=19)
        savefig(rdm_fig, outdir / f"ellipsoid_2d_azimuth_rdms__{method}")
        np.savez_compressed(
            outdir / f"ellipsoid_2d_azimuth_rdms__{method}.npz",
            azimuths=az_vals,
            elevations=np.asarray(sorted(rdm_by_el.keys()), float),
            **{f"D_el_{str(el).replace('-', 'm').replace('.', 'p')}": D for el, D in sorted(rdm_by_el.items())},
        )
        np.savez_compressed(
            outdir / f"ellipsoid_2d_pref__{method}.npz",
            pref_az=pref_az_all_arr,
            pref_el=pref_el_all_arr,
            az_vals=az_vals,
            el_vals=el_vals,
            area_in=area_in,
            X_input=Xflat,
            representative_R=rep_R,
        )

    df = pd.DataFrame(rows)
    df.to_csv(outdir / "ellipsoid_2d_fi_slice_summary.csv", index=False)
    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=Path, default=Path("toy_simple_requested_variants"))
    p.add_argument("--methods", type=str, default="nmf_fro,nnls_random,nn_pca,ica_relu")
    p.add_argument("--A", type=int, default=360)
    p.add_argument("--D", type=int, default=512)
    p.add_argument("--K", type=int, default=64)
    p.add_argument("--n-runs", type=int, default=16)
    p.add_argument("--seed", type=int, default=876)
    p.add_argument("--max-iter", type=int, default=800)
    p.add_argument("--embedding", type=str, default="isonormal")
    p.add_argument("--rectify", type=str, default="relu")
    p.add_argument("--norm", type=str, default="row_l2")
    p.add_argument("--rdm-metric", type=str, default="cosine")
    p.add_argument("--circle-radius", type=float, default=10.0)
    p.add_argument("--circle-uneven-warp-mode", type=str, default="density")
    p.add_argument("--circle-uneven-warp-amp", type=float, default=0.55)
    p.add_argument("--circle-uneven-warp-freq", type=int, default=2)
    p.add_argument("--circle-uneven-warp-phase-deg", type=float, default=180.0)
    p.add_argument("--circle-uneven-density-mix", type=float, default=0.75)
    p.add_argument("--ellipse-a", type=float, default=4.0)
    p.add_argument("--ellipse-b", type=float, default=2.0)
    p.add_argument("--fine-deg", type=float, default=1.0)
    p.add_argument("--fi-smooth-sigma-deg", type=float, default=4.0)
    p.add_argument("--fano", type=float, default=1.0)
    p.add_argument("--floor-frac", type=float, default=0.02)
    p.add_argument("--floor-abs", type=float, default=1e-9)
    p.add_argument("--n-az", type=int, default=24)
    p.add_argument("--n-el", type=int, default=5)
    p.add_argument("--ellipsoid-a", type=float, default=11.5)
    p.add_argument("--ellipsoid-b", type=float, default=4.5)
    p.add_argument("--ellipsoid-c", type=float, default=11.56)
    p.add_argument("--ellipsoid-D", type=int, default=512)
    p.add_argument("--ellipsoid-K", type=int, default=64)
    p.add_argument("--ellipsoid-n-runs", type=int, default=16)
    p.add_argument("--ellipsoid-embedding", type=str, default="isonormal")
    p.add_argument("--ellipsoid-rectify", type=str, default="relu")
    p.add_argument("--ellipsoid-norm", type=str, default="row_l2")
    p.add_argument("--ellipsoid-rdm-metric", type=str, default="euclidean")
    p.add_argument("--slice-elevations", type=float, nargs="+", default=[-45.0, 0.0, 45.0])
    args = p.parse_args()
    args.methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    return args


def main() -> None:
    args = parse_args()
    set_publication_style()
    args.outdir.mkdir(parents=True, exist_ok=True)
    one_d = make_1d_variants(args)
    one_d_df = plot_1d_variants(args.outdir, one_d, args)
    ellipsoid_df = run_ellipsoid(args, args.outdir)
    with open(args.outdir / "config.json", "w", encoding="utf-8") as f:
        payload = vars(args).copy()
        payload["outdir"] = str(payload["outdir"])
        json.dump(payload, f, indent=2)
    print(f"[done] 1D rows={len(one_d_df)} 2D rows={len(ellipsoid_df)} out={args.outdir.resolve()}")


if __name__ == "__main__":
    main()
