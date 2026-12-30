#!/usr/bin/env python3
"""
Plot full 2D Fisher-style information maps over azimuth and elevation.

Rows are optic flow, MT, model MSTd, and real MSTd. Columns are:
  - azimuth sensitivity F_az,az
  - elevation sensitivity F_el,el
  - 2D area information sqrt(det(F))

Two grids are produced:
  1. Real-MSTd azimuth/elevation rate, with pole responses duplicated across azimuth.
  2. Model-layer grid, with real MSTd interpolated to the model grid.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from fullgrid_rdm_mds_models_flow_mt_allinone import (
    build_flow_features,
    build_mt_features,
    load_model_csv,
)
from stimulus_space_2d_flow_mt_model_real_mstd import (
    build_activity_matrix_for_stim,
    default_path,
    interpolate_real_to_grid,
    load_real_mstd,
    model_stim_grid_from_csv,
)

DEFAULT_FI_TUNING_SMOOTH_SIGMA_DEG = 7.5


def sanitize_name(name: str) -> str:
    name = re.sub(r"\s+", "_", str(name).strip())
    name = re.sub(r"[^A-Za-z0-9_\-]+", "", name)
    return name or "dataset"


def make_stimulus_grid(az_vals: Sequence[float], el_vals: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    stim_az: List[float] = []
    stim_el: List[float] = []
    for el in np.asarray(el_vals, float):
        for az in np.asarray(az_vals, float):
            stim_az.append(float(az) % 360.0)
            stim_el.append(float(el))
    return np.asarray(stim_az, float), np.asarray(stim_el, float)


def native_real_grid_values(real_az: np.ndarray, real_el: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    real_az = np.asarray(real_az, float) % 360.0
    real_el = np.asarray(real_el, float)
    non_pole = ~np.isclose(np.abs(real_el), 90.0)
    az_vals = np.sort(np.unique(real_az[non_pole]))
    el_vals = np.sort(np.unique(real_el))
    if az_vals.size == 0:
        az_vals = np.sort(np.unique(real_az))
    return az_vals, el_vals


def infer_uniform_step(vals: np.ndarray, fallback: float) -> float:
    vals = np.sort(np.unique(np.asarray(vals, float)))
    if vals.size < 2:
        return float(fallback)
    diffs = np.diff(vals)
    diffs = diffs[np.isfinite(diffs) & (diffs > 1e-12)]
    if diffs.size == 0:
        return float(fallback)
    return float(np.median(diffs))


def response_variance(
    cube: np.ndarray,
    noise_model: str,
    fano: float,
    rate_floor_abs: float,
    rate_floor_frac: float,
) -> np.ndarray:
    cube = np.asarray(cube, float)
    if noise_model == "const":
        return np.ones_like(cube, dtype=float)
    if noise_model != "poisson":
        raise ValueError(f"Unknown noise_model={noise_model!r}")
    peak = np.nanmax(np.maximum(cube, 0.0), axis=(0, 1), keepdims=True)
    floor = float(rate_floor_abs) + float(rate_floor_frac) * peak
    return float(fano) * np.maximum(cube, 0.0) + floor


def circular_azimuth_derivative(cube: np.ndarray, step_deg: float) -> np.ndarray:
    return (np.roll(cube, -1, axis=1) - np.roll(cube, 1, axis=1)) / (2.0 * float(step_deg))


def elevation_derivative(cube: np.ndarray, el_vals: np.ndarray) -> np.ndarray:
    el_vals = np.asarray(el_vals, float)
    if el_vals.size == 1:
        return np.zeros_like(cube, dtype=float)
    return np.gradient(cube, el_vals, axis=0, edge_order=1)


def smooth_azimuth_tuning_cube(cube: np.ndarray, az_vals: np.ndarray, sigma_deg: float) -> np.ndarray:
    """Light circular smoothing of per-unit azimuth tuning before FI derivatives."""
    sigma_deg = float(sigma_deg)
    if sigma_deg <= 0:
        return cube
    az_step = infer_uniform_step(np.asarray(az_vals, float), fallback=15.0)
    sigma_samples = sigma_deg / max(float(az_step), 1e-12)
    return gaussian_filter1d(np.asarray(cube, float), sigma=sigma_samples, axis=1, mode="wrap")


def fisher_maps_from_matrix(
    X: np.ndarray,
    az_vals: np.ndarray,
    el_vals: np.ndarray,
    *,
    noise_model: str,
    fano: float,
    rate_floor_abs: float,
    rate_floor_frac: float,
    rectify_for_fi: bool,
    tuning_smooth_sigma_deg: float = DEFAULT_FI_TUNING_SMOOTH_SIGMA_DEG,
) -> Dict[str, np.ndarray]:
    A = len(az_vals)
    E = len(el_vals)
    X = np.asarray(X, float)
    if X.shape[0] != A * E:
        raise ValueError(f"Expected {A * E} stimulus rows, got {X.shape[0]}")
    cube = X.reshape(E, A, X.shape[1])
    cube = np.where(np.isfinite(cube), cube, np.nanmean(cube, axis=(0, 1), keepdims=True))
    if rectify_for_fi:
        cube = np.maximum(cube, 0.0)

    az_step = infer_uniform_step(np.asarray(az_vals, float), fallback=45.0)
    cube = smooth_azimuth_tuning_cube(cube, np.asarray(az_vals, float), tuning_smooth_sigma_deg)
    d_az = circular_azimuth_derivative(cube, az_step)
    d_el = elevation_derivative(cube, np.asarray(el_vals, float))
    var = np.maximum(
        response_variance(cube, noise_model, fano, rate_floor_abs, rate_floor_frac),
        1e-12,
    )

    f_aa = np.nansum((d_az * d_az) / var, axis=2)
    f_ee = np.nansum((d_el * d_el) / var, axis=2)
    f_ae = np.nansum((d_az * d_el) / var, axis=2)
    det = np.maximum(f_aa * f_ee - f_ae * f_ae, 0.0)
    return {
        "F_azimuth": f_aa,
        "F_elevation": f_ee,
        "F_area": np.sqrt(det),
    }


def build_datasets(
    args: argparse.Namespace,
    stim_az: np.ndarray,
    stim_el: np.ndarray,
    az_vals: np.ndarray,
    el_vals: np.ndarray,
    real_X: np.ndarray,
) -> List[Dict]:
    grid_size = (int(args.grid_size), int(args.grid_size))
    depth_planes = [float(z) for z in args.depth_planes]
    model_df = load_model_csv(args.model_csv)
    model_X, _ = build_activity_matrix_for_stim(model_df, stim_az, stim_el)

    return [
        {
            "name": "Optic flow",
            "kind": "feature",
            "X": build_flow_features(
                stim_az,
                stim_el,
                grid_size=grid_size,
                focal_length=float(args.focal_length),
                depth_planes=depth_planes,
                speed=float(args.speed),
            ),
        },
        {
            "name": "MT",
            "kind": "rate",
            "X": build_mt_features(
                stim_az,
                stim_el,
                grid_size=grid_size,
                focal_length=float(args.focal_length),
                depth_planes=depth_planes,
                speed=float(args.speed),
                mt_num_dirs=int(args.mt_num_dirs),
                mt_speeds=[float(s) for s in args.mt_speeds],
                mt_norm=str(args.mt_norm),
            ),
        },
        {"name": args.model_label, "kind": "rate", "X": model_X},
        {"name": "Real MSTd", "kind": "rate", "X": real_X},
    ]


def compute_results(
    args: argparse.Namespace,
    datasets: List[Dict],
    az_vals: np.ndarray,
    el_vals: np.ndarray,
) -> List[Dict]:
    results: List[Dict] = []
    for dataset in datasets:
        noise_model = str(args.noise_model)
        rectify = bool(args.rectify_for_fi)
        if noise_model == "auto":
            noise_model = "const" if dataset["kind"] == "feature" else "poisson"
            rectify = dataset["kind"] != "feature"
        maps = fisher_maps_from_matrix(
            dataset["X"],
            az_vals,
            el_vals,
            noise_model=noise_model,
            fano=float(args.fi_fano),
            rate_floor_abs=float(args.rate_floor_abs),
            rate_floor_frac=float(args.rate_floor_frac),
            rectify_for_fi=rectify,
            tuning_smooth_sigma_deg=float(args.fi_tuning_smooth_sigma_deg),
        )
        results.append({
            "name": dataset["name"],
            "kind": dataset["kind"],
            "noise_model": noise_model,
            "rectify_for_fi": rectify,
            "tuning_smooth_sigma_deg": float(args.fi_tuning_smooth_sigma_deg),
            "X": dataset["X"],
            "maps": maps,
        })
    return results


def finite_range(arr: np.ndarray) -> Tuple[float, float, float]:
    vals = np.asarray(arr, float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return 0.0, 1.0, 0.0
    return float(np.nanmin(vals)), float(np.nanmax(vals)), float(np.nanmean(vals))


def plot_results(out_base: Path, title: str, results: List[Dict], az_vals: np.ndarray, el_vals: np.ndarray) -> None:
    map_keys = ["F_azimuth", "F_elevation", "F_area"]
    map_titles = ["Azimuth FI", "Elevation FI", "2D FI area"]
    n_rows = len(results)

    az_vals = np.asarray(az_vals, float)
    el_vals = np.asarray(el_vals, float)
    az_step = infer_uniform_step(az_vals, fallback=45.0)
    if el_vals.size > 1:
        el_step = infer_uniform_step(el_vals, fallback=45.0)
    else:
        el_step = 1.0
    extent = [
        float(np.nanmin(az_vals) - 0.5 * az_step),
        float(np.nanmax(az_vals) + 0.5 * az_step),
        float(np.nanmin(el_vals) - 0.5 * el_step),
        float(np.nanmax(el_vals) + 0.5 * el_step),
    ]

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })
    fig = plt.figure(figsize=(13.5, max(7.5, 2.55 * n_rows)), constrained_layout=False)
    gs = fig.add_gridspec(n_rows, 3, left=0.07, right=0.94, top=0.88, bottom=0.08, wspace=0.34, hspace=0.52)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.text(
        0.07,
        0.93,
        "Each heatmap is over the full azimuth/elevation stimulus grid. Titles and colorbars show each panel's own value range.",
        ha="left",
        va="top",
        fontsize=9,
    )

    for ri, result in enumerate(results):
        for ci, (key, map_title) in enumerate(zip(map_keys, map_titles)):
            ax = fig.add_subplot(gs[ri, ci])
            arr = np.asarray(result["maps"][key], float)
            mn, mx, _mean = finite_range(arr)
            im = ax.imshow(arr, origin="lower", aspect="auto", extent=extent, cmap="magma", vmin=mn, vmax=mx)
            ax.set_title(f"{result['name']} {map_title}\nrange {mn:.3g}-{mx:.3g}")
            ax.set_xlabel("Azimuth (deg)")
            if ci == 0:
                ax.set_ylabel("Elevation (deg)")
                ax.text(
                    -0.28,
                    0.5,
                    f"{result['name']}\n{result['noise_model']} noise",
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                    fontweight="bold",
                )
            else:
                ax.set_ylabel("")
            ax.set_xticks([0, 90, 180, 270, 360])
            ax.set_yticks([v for v in [-90, -45, 0, 45, 90] if extent[2] <= v <= extent[3]])
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            cb.set_label(key)

    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".svg"))
    plt.close(fig)


def save_results(
    outdir: Path,
    prefix: str,
    results: List[Dict],
    az_vals: np.ndarray,
    el_vals: np.ndarray,
) -> None:
    summary_rows = []
    for result in results:
        stem = f"{prefix}__{sanitize_name(result['name'])}"
        np.savez_compressed(
            outdir / f"{stem}.npz",
            az_vals=np.asarray(az_vals, float),
            el_vals=np.asarray(el_vals, float),
            X=np.asarray(result["X"], float),
            F_azimuth=result["maps"]["F_azimuth"],
            F_elevation=result["maps"]["F_elevation"],
            F_area=result["maps"]["F_area"],
            noise_model=result["noise_model"],
            rectify_for_fi=result["rectify_for_fi"],
            tuning_smooth_sigma_deg=float(result.get("tuning_smooth_sigma_deg", np.nan)),
        )
        for key, arr in result["maps"].items():
            mn, mx, mean = finite_range(arr)
            summary_rows.append({
                "figure": prefix,
                "space": result["name"],
                "map": key,
                "n_azimuths": len(az_vals),
                "n_elevations": len(el_vals),
                "n_features": result["X"].shape[1],
                "noise_model": result["noise_model"],
                "tuning_smooth_sigma_deg": float(result.get("tuning_smooth_sigma_deg", np.nan)),
                "fi_min": mn,
                "fi_max": mx,
                "fi_mean": mean,
            })
    pd.DataFrame(summary_rows).to_csv(outdir / f"{prefix}__summary.csv", index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--real-csv", type=Path, default=default_path("all_neurons_mstd.csv"))
    p.add_argument("--model-csv", type=Path, default=default_path("norm_activity_flow.csv"))
    p.add_argument("--model-label", type=str, default="Model MSTd")
    p.add_argument("--outdir", type=Path, default=Path("fullspace_2d_fisher"))
    p.add_argument("--stim-label", type=str, default="VISUAL")
    p.add_argument("--grid-size", type=int, default=15)
    p.add_argument("--focal-length", type=float, default=16.0)
    p.add_argument("--depth-planes", type=float, nargs="+", default=[2, 4, 8, 16, 32])
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--mt-num-dirs", type=int, default=8)
    p.add_argument("--mt-speeds", type=float, nargs="+", default=[2, 4, 8, 16, 32])
    p.add_argument("--mt-norm", type=str, default="l2_global", choices=["none", "sum_per_pixel", "l2_global"])
    p.add_argument("--noise-model", type=str, default="const", choices=["const", "poisson", "auto"])
    p.add_argument("--fi-fano", type=float, default=1.0)
    p.add_argument("--rate-floor-abs", type=float, default=1e-9)
    p.add_argument("--rate-floor-frac", type=float, default=0.02)
    p.add_argument("--rectify-for-fi", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fi-tuning-smooth-sigma-deg", type=float, default=DEFAULT_FI_TUNING_SMOOTH_SIGMA_DEG)
    p.add_argument("--real-outlier-mad-k", type=float, default=6.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    real_az, real_el, real_X_native, real_unit_ids = load_real_mstd(
        args.real_csv,
        stim_label=args.stim_label,
        outlier_mad_k=float(args.real_outlier_mad_k),
    )
    print(f"[real] kept {real_X_native.shape[1]} complete neurons over {real_X_native.shape[0]} native conditions")

    real_native_az_vals, real_native_el_vals = native_real_grid_values(real_az, real_el)
    down_az, down_el = make_stimulus_grid(real_native_az_vals, real_native_el_vals)
    _, _, real_X_down = interpolate_real_to_grid(real_az, real_el, real_X_native, real_native_az_vals, real_native_el_vals)
    down_datasets = build_datasets(args, down_az, down_el, real_native_az_vals, real_native_el_vals, real_X_down)
    down_results = compute_results(args, down_datasets, real_native_az_vals, real_native_el_vals)
    down_base = args.outdir / "fullspace_2d_fisher_downsampled_to_real_mstd"
    plot_results(down_base, "Full 2D Fisher-style maps: sampled at real MSTd rate", down_results, real_native_az_vals, real_native_el_vals)
    save_results(args.outdir, down_base.name, down_results, real_native_az_vals, real_native_el_vals)
    print(f"[saved] {down_base.with_suffix('.png')}")

    model_az, model_el, model_az_vals, model_el_vals = model_stim_grid_from_csv(args.model_csv)
    _, _, real_X_model = interpolate_real_to_grid(real_az, real_el, real_X_native, model_az_vals, model_el_vals)
    interp_datasets = build_datasets(args, model_az, model_el, model_az_vals, model_el_vals, real_X_model)
    interp_results = compute_results(args, interp_datasets, model_az_vals, model_el_vals)
    interp_base = args.outdir / "fullspace_2d_fisher_model_grid_real_mstd_interpolated"
    plot_results(interp_base, "Full 2D Fisher-style maps: model grid with real MSTd interpolated", interp_results, model_az_vals, model_el_vals)
    save_results(args.outdir, interp_base.name, interp_results, model_az_vals, model_el_vals)
    pd.DataFrame({"neuron_id": real_unit_ids}).to_csv(args.outdir / "real_mstd_neurons_kept.csv", index=False)
    print(f"[saved] {interp_base.with_suffix('.png')}")
    print(f"[done] wrote outputs to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
