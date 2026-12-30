#!/usr/bin/env python3
"""
Compare full 2D stimulus-space geometry for optic flow, MT, model MSTd, and real MSTd.

Outputs two matched summary figures:
  1. Model/input spaces sampled at the native real-MSTd stimulus set.
  2. The model-layer stimulus grid with real MSTd interpolated to that grid.

Each figure shows one full-grid RDM and one 2D MDS embedding per space.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from fullgrid_rdm_mds_models_flow_mt_allinone import (
    build_flow_features,
    build_mt_features,
    compute_rdm,
    load_model_csv,
    normalized_stress,
    run_mds,
)


def sanitize_name(name: str) -> str:
    name = re.sub(r"\s+", "_", str(name).strip())
    name = re.sub(r"[^A-Za-z0-9_\-]+", "", name)
    return name or "dataset"


def default_path(filename: str) -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here / filename, here.parent / filename):
        if candidate.exists():
            return candidate
    return here / filename


def circular_delta(a: np.ndarray, b: float) -> np.ndarray:
    return np.abs(((np.asarray(a, float) - float(b) + 180.0) % 360.0) - 180.0)


def robust_outlier_keep(peaks: np.ndarray, k: float = 6.0) -> np.ndarray:
    peaks = np.asarray(peaks, float)
    ok = np.isfinite(peaks)
    if np.sum(ok) < 5:
        return ok
    med = np.nanmedian(peaks[ok])
    mad = np.nanmedian(np.abs(peaks[ok] - med))
    if not np.isfinite(mad) or mad <= 1e-12:
        return ok
    robust_z = 0.6745 * (peaks - med) / mad
    return ok & (np.abs(robust_z) <= float(k))


def sorted_stimulus_table(df: pd.DataFrame) -> pd.DataFrame:
    stim = df[["Azimuth", "Elevation"]].drop_duplicates().copy()
    stim["Azimuth"] = stim["Azimuth"].astype(float) % 360.0
    stim["Elevation"] = stim["Elevation"].astype(float)
    return stim.sort_values(["Elevation", "Azimuth"]).reset_index(drop=True)


def load_real_mstd(
    path: Path,
    stim_label: str = "VISUAL",
    outlier_mad_k: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    needed = {"neuron_id", "azimuth", "elevation", "spike_rate", "stim_label"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}")

    df = df[df["stim_label"].astype(str).str.upper() == str(stim_label).upper()].copy()
    df = df.rename(
        columns={
            "neuron_id": "NeuronID",
            "azimuth": "Azimuth",
            "elevation": "Elevation",
            "spike_rate": "Response",
        }
    )
    for col in ("Azimuth", "Elevation", "Response"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["NeuronID", "Azimuth", "Elevation", "Response"])
    df["Azimuth"] = df["Azimuth"].astype(float) % 360.0
    df["Elevation"] = df["Elevation"].astype(float)
    df = df.groupby(["NeuronID", "Azimuth", "Elevation"], as_index=False)["Response"].mean()

    stim = sorted_stimulus_table(df)
    unit_ids = sorted(df["NeuronID"].unique())
    piv = (
        df.pivot_table(index=["Elevation", "Azimuth"], columns="NeuronID", values="Response", aggfunc="mean")
        .reindex(columns=unit_ids)
    )
    wanted_index = pd.MultiIndex.from_arrays(
        [stim["Elevation"].to_numpy(float), stim["Azimuth"].to_numpy(float)],
        names=["Elevation", "Azimuth"],
    )
    X = piv.reindex(wanted_index).to_numpy(float)

    complete = np.all(np.isfinite(X), axis=0)
    unit_ids = np.asarray(unit_ids, dtype=object)[complete]
    X = X[:, complete]

    keep = np.ones(X.shape[1], dtype=bool)
    stim_el = stim["Elevation"].to_numpy(float)
    for el in np.unique(stim_el):
        rows = np.isclose(stim_el, el)
        keep &= robust_outlier_keep(np.nanmax(X[rows, :], axis=0), k=outlier_mad_k)

    X = X[:, keep]
    unit_ids = unit_ids[keep]
    if X.shape[1] == 0:
        raise RuntimeError("No complete real MSTd neurons remain after filtering.")

    return (
        stim["Azimuth"].to_numpy(float),
        stim["Elevation"].to_numpy(float),
        X.astype(float),
        unit_ids,
    )


def model_stim_grid_from_csv(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = load_model_csv(path)
    az_vals = np.sort(df["Azimuth"].astype(float).mod(360.0).unique())
    el_vals = np.sort(df["Elevation"].astype(float).unique())
    stim_az: List[float] = []
    stim_el: List[float] = []
    for el in el_vals:
        for az in az_vals:
            stim_az.append(float(az))
            stim_el.append(float(el))
    return np.asarray(stim_az), np.asarray(stim_el), az_vals, el_vals


def build_activity_matrix_for_stim(
    df: pd.DataFrame,
    stim_az: np.ndarray,
    stim_el: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    df = df.copy()
    df["Azimuth"] = df["Azimuth"].astype(float) % 360.0
    df["Elevation"] = df["Elevation"].astype(float)
    unit_ids = np.asarray(sorted(df["NeuronID"].unique()), dtype=object)
    piv = (
        df.pivot_table(index=["Elevation", "Azimuth"], columns="NeuronID", values="Response", aggfunc="mean")
        .reindex(columns=unit_ids)
    )
    idx_el = piv.index.get_level_values(0).to_numpy(float)
    idx_az = piv.index.get_level_values(1).to_numpy(float)
    X_all = piv.to_numpy(float)
    col_mean = np.nanmean(X_all, axis=0)
    col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)

    X = np.zeros((len(stim_az), len(unit_ids)), dtype=float)
    for i, (az, el) in enumerate(zip(stim_az, stim_el)):
        el_vals = np.unique(idx_el)
        el_use = float(el_vals[np.argmin(np.abs(el_vals - float(el)))])
        az_vals = np.unique(idx_az[np.isclose(idx_el, el_use)])
        az_use = float(az_vals[np.argmin(circular_delta(az_vals, float(az)))])
        rows = np.where(np.isclose(idx_el, el_use) & np.isclose(idx_az, az_use))[0]
        X[i, :] = X_all[rows[0], :] if rows.size else col_mean
    X = np.where(np.isfinite(X), X, col_mean[None, :])
    return X, unit_ids


def interpolate_real_to_grid(
    source_az: np.ndarray,
    source_el: np.ndarray,
    source_X: np.ndarray,
    target_az_vals: Sequence[float],
    target_el_vals: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_az = np.asarray(source_az, float) % 360.0
    source_el = np.asarray(source_el, float)
    source_X = np.asarray(source_X, float)
    native_az = np.sort(np.unique(source_az[~np.isclose(np.abs(source_el), 90.0)]))
    native_el = np.sort(np.unique(source_el))
    target_az_vals = np.asarray(target_az_vals, float) % 360.0
    target_el_vals = np.asarray(target_el_vals, float)

    cube = np.full((len(native_el), len(native_az), source_X.shape[1]), np.nan, float)
    for ei, el in enumerate(native_el):
        rows_el = np.isclose(source_el, el)
        for ai, az in enumerate(native_az):
            rows = rows_el & np.isclose(source_az, az)
            if np.any(rows):
                cube[ei, ai, :] = np.nanmean(source_X[rows, :], axis=0)
            elif np.isclose(abs(el), 90.0) and np.any(rows_el):
                cube[ei, ai, :] = np.nanmean(source_X[rows_el, :], axis=0)

    for ei in range(cube.shape[0]):
        row_mean = np.nanmean(cube[ei], axis=0)
        row_mean = np.where(np.isfinite(row_mean), row_mean, 0.0)
        miss = ~np.isfinite(cube[ei])
        if np.any(miss):
            cube[ei][miss] = np.take(row_mean, np.where(miss)[1])

    x_ext = np.r_[native_az, 360.0]
    cube_az = np.zeros((len(native_el), len(target_az_vals), source_X.shape[1]), float)
    for ei in range(len(native_el)):
        for ni in range(source_X.shape[1]):
            y = np.maximum(cube[ei, :, ni], 0.0)
            y_ext = np.r_[y, y[0]]
            if len(native_az) >= 4:
                cube_az[ei, :, ni] = CubicSpline(x_ext, y_ext, bc_type="periodic")(target_az_vals)
            else:
                cube_az[ei, :, ni] = np.interp(target_az_vals, x_ext, y_ext)

    cube_az = np.maximum(cube_az, 0.0)
    stim_az: List[float] = []
    stim_el: List[float] = []
    rows: List[np.ndarray] = []
    for el in target_el_vals:
        for az in target_az_vals:
            stim_az.append(float(az))
            stim_el.append(float(el))
            if np.any(np.isclose(native_el, el)):
                ei = int(np.where(np.isclose(native_el, el))[0][0])
                ai = int(np.where(np.isclose(target_az_vals, az))[0][0])
                rows.append(cube_az[ei, ai, :])
                continue

            vals = np.zeros(source_X.shape[1], float)
            for ni in range(source_X.shape[1]):
                vals[ni] = np.interp(float(el), native_el, cube_az[:, int(np.where(np.isclose(target_az_vals, az))[0][0]), ni])
            rows.append(vals)

    return np.asarray(stim_az), np.asarray(stim_el), np.maximum(np.vstack(rows), 0.0)


def compute_space(
    name: str,
    X: np.ndarray,
    stim_az: np.ndarray,
    stim_el: np.ndarray,
    metric: str,
    zscore_units: bool,
    unit_norm: bool,
    mds_seed: int,
    mds_n_init: int,
    mds_max_iter: int,
) -> Dict:
    D = compute_rdm(X, metric=metric, zscore_units=zscore_units, unit_norm=unit_norm)
    Y = run_mds(D, seed=mds_seed, n_init=mds_n_init, max_iter=mds_max_iter)
    return {
        "name": name,
        "X": np.asarray(X, float),
        "D": D,
        "Y": Y,
        "stress": normalized_stress(D, Y),
        "stim_az": np.asarray(stim_az, float),
        "stim_el": np.asarray(stim_el, float),
    }


def stimulus_blocks(stim_az: np.ndarray, stim_el: np.ndarray) -> List[Dict]:
    stim_az = np.asarray(stim_az, float) % 360.0
    stim_el = np.asarray(stim_el, float)
    blocks: List[Dict] = []
    start = 0
    for i in range(1, len(stim_el) + 1):
        if i == len(stim_el) or not np.isclose(stim_el[i], stim_el[start]):
            blocks.append({
                "start": start,
                "end": i,
                "center": (start + i - 1) / 2.0,
                "el": float(stim_el[start]),
                "az": stim_az[start:i],
            })
            start = i
    return blocks


def add_rdm_stimulus_axes(ax, stim_az: np.ndarray, stim_el: np.ndarray) -> None:
    blocks = stimulus_blocks(stim_az, stim_el)
    for block in blocks[:-1]:
        edge = block["end"] - 0.5
        ax.axhline(edge, color="white", lw=0.7, alpha=0.65)
        ax.axvline(edge, color="white", lw=0.7, alpha=0.65)

    centers = [block["center"] for block in blocks]
    labels = [f"{int(round(block['el'])):+d}" for block in blocks]
    ax.set_xticks(centers)
    ax.set_xticklabels(labels)
    ax.set_yticks(centers)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Elevation block")
    ax.set_ylabel("Elevation block")

    ref = max(blocks, key=lambda b: len(np.unique(b["az"]))) if blocks else None
    if ref is None or len(np.unique(ref["az"])) <= 1:
        return

    az_vals = np.asarray(ref["az"], float)
    az_targets = (90.0, 180.0, 270.0)
    for target in az_targets:
        idx = int(np.argmin(circular_delta(az_vals, target)))
        if circular_delta(np.array([az_vals[idx]]), target)[0] <= 0.5:
            for block in blocks:
                if len(block["az"]) > idx:
                    pos = block["start"] + idx
                    ax.axhline(pos - 0.5, color="white", lw=0.35, alpha=0.23)
                    ax.axvline(pos - 0.5, color="white", lw=0.35, alpha=0.23)


def plot_mds_grid(ax, result: Dict, *, norm, cmap) -> None:
    Y = result["Y"]
    az = result["stim_az"] % 360.0
    el = result["stim_el"]
    sc = ax.scatter(Y[:, 0], Y[:, 1], c=el, cmap=cmap, norm=norm, s=28, linewidths=0.3, edgecolors="white", zorder=3)

    for e in np.sort(np.unique(el)):
        idx = np.where(np.isclose(el, e))[0]
        if idx.size > 1:
            idx = idx[np.argsort(az[idx])]
            closed = np.r_[idx, idx[0]]
            ax.plot(Y[closed, 0], Y[closed, 1], color="0.25", alpha=0.45, lw=0.8, zorder=2)

    for meridian in (0.0, 90.0, 180.0, 270.0):
        idx = np.where(circular_delta(az, meridian) < 1e-6)[0]
        if idx.size > 1:
            idx = idx[np.argsort(el[idx])]
            ax.plot(Y[idx, 0], Y[idx, 1], color="0.55", alpha=0.35, lw=0.7, zorder=1)

    mid_rows = np.where(np.isclose(el, 0.0))[0]
    for target in (0.0, 90.0, 180.0, 270.0):
        if mid_rows.size:
            i = mid_rows[np.argmin(circular_delta(az[mid_rows], target))]
            if circular_delta(np.array([az[i]]), target)[0] < 1e-6:
                ax.annotate(str(int(target)), (Y[i, 0], Y[i, 1]), xytext=(3, 3), textcoords="offset points", fontsize=7)

    ax.set_title(f"2D MDS (stress={result['stress']:.3f})")
    ax.set_xlabel("MDS1")
    ax.set_ylabel("MDS2")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.18)
    return sc


def plot_summary(out_base: Path, title: str, results: List[Dict], metric: str) -> None:
    n_rows = len(results)
    all_el = np.concatenate([r["stim_el"] for r in results])
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(vmin=float(np.nanmin(all_el)), vmax=float(np.nanmax(all_el)))

    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
    })
    fig = plt.figure(figsize=(13.5, max(8.0, 2.8 * n_rows)), constrained_layout=False)
    gs = fig.add_gridspec(n_rows, 2, left=0.08, right=0.92, top=0.88, bottom=0.11, wspace=0.34, hspace=0.48)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.text(
        0.08,
        0.93,
        "RDM conditions are ordered by elevation blocks; within every block, azimuth increases circularly. "
        "Heavy grid lines mark elevation boundaries; faint internal lines mark 90 deg azimuth steps.",
        ha="left",
        va="top",
        fontsize=9,
    )

    last_sc = None
    for ri, result in enumerate(results):
        ax_rdm = fig.add_subplot(gs[ri, 0])
        ax_mds = fig.add_subplot(gs[ri, 1])
        D = result["D"]
        finite = D[np.isfinite(D)]
        dmin = float(np.nanmin(finite)) if finite.size else 0.0
        dmax = float(np.nanmax(finite)) if finite.size else 1.0
        im = ax_rdm.imshow(D, origin="lower", interpolation="nearest", vmin=dmin, vmax=dmax, cmap="magma")
        add_rdm_stimulus_axes(ax_rdm, result["stim_az"], result["stim_el"])
        ax_rdm.set_title(f"{result['name']} RDM ({D.shape[0]} cond; range {dmin:.3g}-{dmax:.3g})")
        cb = fig.colorbar(im, ax=ax_rdm, fraction=0.046, pad=0.02)
        cb.set_label(f"{metric} distance")

        last_sc = plot_mds_grid(ax_mds, result, norm=norm, cmap=cmap)
        ax_mds.set_title(f"{result['name']} 2D MDS (stress={result['stress']:.3f})")
    if last_sc is not None:
        cax2 = fig.add_axes([0.945, 0.13, 0.012, 0.34])
        cb2 = fig.colorbar(last_sc, cax=cax2)
        cb2.set_label("Elevation")

    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300)
    fig.savefig(out_base.with_suffix(".pdf"))
    fig.savefig(out_base.with_suffix(".svg"))
    plt.close(fig)


def save_results(outdir: Path, prefix: str, results: List[Dict]) -> None:
    rows = []
    for result in results:
        stem = f"{prefix}__{sanitize_name(result['name'])}"
        np.savez_compressed(
            outdir / f"{stem}.npz",
            X=result["X"],
            D=result["D"],
            Y=result["Y"],
            stim_az=result["stim_az"],
            stim_el=result["stim_el"],
            stress=result["stress"],
        )
        rows.append({
            "figure": prefix,
            "space": result["name"],
            "n_conditions": result["D"].shape[0],
            "n_features": result["X"].shape[1],
            "rdm_min": float(np.nanmin(result["D"])),
            "rdm_max": float(np.nanmax(result["D"])),
            "rdm_mean": float(np.nanmean(result["D"])),
            "mds_stress": result["stress"],
        })
    pd.DataFrame(rows).to_csv(outdir / f"{prefix}__summary.csv", index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--real-csv", type=Path, default=default_path("all_neurons_mstd.csv"))
    p.add_argument("--model-csv", type=Path, default=default_path("norm_activity_flow.csv"))
    p.add_argument("--model-label", type=str, default="Model MSTd")
    p.add_argument("--outdir", type=Path, default=Path("stimulus_space_2d"))
    p.add_argument("--stim-label", type=str, default="VISUAL")
    p.add_argument("--grid-size", type=int, default=15)
    p.add_argument("--focal-length", type=float, default=16.0)
    p.add_argument("--depth-planes", type=float, nargs="+", default=[2, 4, 8, 16, 32])
    p.add_argument("--speed", type=float, default=4.0)
    p.add_argument("--mt-num-dirs", type=int, default=8)
    p.add_argument("--mt-speeds", type=float, nargs="+", default=[2, 4, 8, 16, 32])
    p.add_argument("--mt-norm", type=str, default="l2_global", choices=["none", "sum_per_pixel", "l2_global"])
    p.add_argument("--rdm-metric", type=str, default="cosine", choices=["cosine", "correlation", "euclidean"])
    p.add_argument("--zscore-units", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--unit-norm", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--mds-seed", type=int, default=1005)
    p.add_argument("--mds-n-init", type=int, default=12)
    p.add_argument("--mds-max-iter", type=int, default=2000)
    p.add_argument("--real-outlier-mad-k", type=float, default=6.0)
    return p.parse_args()


def build_results_for_stim(args: argparse.Namespace, stim_az: np.ndarray, stim_el: np.ndarray, real_X: np.ndarray) -> List[Dict]:
    grid_size = (int(args.grid_size), int(args.grid_size))
    depth_planes = [float(z) for z in args.depth_planes]
    model_df = load_model_csv(args.model_csv)
    X_model, _ = build_activity_matrix_for_stim(model_df, stim_az, stim_el)

    datasets = [
        ("Optic flow", build_flow_features(stim_az, stim_el, grid_size=grid_size, focal_length=args.focal_length, depth_planes=depth_planes, speed=args.speed)),
        ("MT", build_mt_features(stim_az, stim_el, grid_size=grid_size, focal_length=args.focal_length, depth_planes=depth_planes, speed=args.speed, mt_num_dirs=args.mt_num_dirs, mt_speeds=args.mt_speeds, mt_norm=args.mt_norm)),
        (args.model_label, X_model),
        ("Real MSTd", real_X),
    ]
    return [
        compute_space(
            name,
            X,
            stim_az,
            stim_el,
            args.rdm_metric,
            bool(args.zscore_units),
            bool(args.unit_norm),
            args.mds_seed,
            args.mds_n_init,
            args.mds_max_iter,
        )
        for name, X in datasets
    ]


def main() -> None:
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    real_az, real_el, real_X, real_unit_ids = load_real_mstd(
        args.real_csv,
        stim_label=args.stim_label,
        outlier_mad_k=args.real_outlier_mad_k,
    )
    print(f"[real] kept {real_X.shape[1]} complete neurons over {real_X.shape[0]} native conditions")

    down_results = build_results_for_stim(args, real_az, real_el, real_X)
    down_base = args.outdir / "stimulus_space_2d_downsampled_to_real_mstd"
    plot_summary(down_base, "2D stimulus-space geometry: sampled at real MSTd rate", down_results, args.rdm_metric)
    save_results(args.outdir, down_base.name, down_results)
    print(f"[saved] {down_base.with_suffix('.png')}")

    model_az, model_el, model_az_vals, model_el_vals = model_stim_grid_from_csv(args.model_csv)
    interp_az, interp_el, interp_real_X = interpolate_real_to_grid(real_az, real_el, real_X, model_az_vals, model_el_vals)
    if not (np.allclose(model_az, interp_az) and np.allclose(model_el, interp_el)):
        raise RuntimeError("Interpolated real MSTd grid does not align with the model grid.")

    interp_results = build_results_for_stim(args, model_az, model_el, interp_real_X)
    interp_base = args.outdir / "stimulus_space_2d_model_grid_real_mstd_interpolated"
    plot_summary(interp_base, "2D stimulus-space geometry: model grid with real MSTd interpolated", interp_results, args.rdm_metric)
    save_results(args.outdir, interp_base.name, interp_results)
    pd.DataFrame({"neuron_id": real_unit_ids}).to_csv(args.outdir / "real_mstd_neurons_kept.csv", index=False)
    print(f"[saved] {interp_base.with_suffix('.png')}")
    print(f"[done] wrote outputs to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
