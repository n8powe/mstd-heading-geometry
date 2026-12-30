#!/usr/bin/env python3
"""
fullgrid_rdm_mds_models_flow_mt_allinone.py
===========================================

Build FULL stimulus-grid (azimuth,elevation) RDMs + 2D MDS for:
  (1) Optic-flow INPUT space (flattened flow field)
  (2) Beyeler-style MT population responses (flattened MT bank)
  (3) Any number of MST/model datasets provided via --data (same CSV formats as your other scripts)

RDM METHOD (matches your other scripts)
---------------------------------------
Given a condition-by-feature matrix X (conditions x units/features):

  - fill NaNs with column means
  - optional z-score PER UNIT across conditions  (--zscore-units)
  - optional unit-norm per condition vector      (--unit-norm)
  - compute pairwise distances between conditions with pdist(metric)

Outputs
-------
outdir/
  FULLGRID_RDM_MDS_ALL.png
  FULLGRID_RDM_MDS_ALL.pdf
  <dataset>__fullgrid_rdm_mds.npz   (D, Y, stim_az, stim_el, az_vals, el_vals)

"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform

try:
    from sklearn.manifold import MDS
except Exception:
    MDS = None


# -----------------------------------------------------------------------------
# Shared IO (same file-types as widths/rdm scripts)
# -----------------------------------------------------------------------------

def _sanitize_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9_\-]+", "", name)
    return name or "dataset"

def is_all_neurons_csv(path: Path) -> bool:
    df0 = pd.read_csv(path, nrows=5)
    return {"neuron_id", "spike_rate", "azimuth", "elevation"}.issubset(df0.columns)

def load_model_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"NeuronID", "Azimuth", "Elevation", "Response"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns {sorted(missing)}. Found: {list(df.columns)}")
    for c in ["Azimuth", "Elevation", "Response"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["NeuronID", "Azimuth", "Elevation", "Response"])
    return df.groupby(["NeuronID", "Azimuth", "Elevation"], as_index=False)["Response"].mean()

def load_all_neurons_csv(path: Path, stim_label: Optional[str] = "VISUAL") -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = {"neuron_id", "azimuth", "elevation", "spike_rate"}
    if not needed.issubset(df.columns):
        raise ValueError(f"{path} does not look like all_neurons format. Found: {list(df.columns)}")

    if stim_label is not None:
        if "stim_label" not in df.columns:
            raise ValueError(f"{path} has no 'stim_label' column, but you set --stim-label.")
        df = df[df["stim_label"].astype(str).str.upper() == str(stim_label).upper()].copy()

    df = df.rename(columns={"neuron_id":"NeuronID","azimuth":"Azimuth","elevation":"Elevation","spike_rate":"Response"})
    for c in ["Azimuth", "Elevation", "Response"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["NeuronID", "Azimuth", "Elevation", "Response"])
    return df.groupby(["NeuronID", "Azimuth", "Elevation"], as_index=False)["Response"].mean()

def load_any_csv(path: Path, stim_label: Optional[str] = "VISUAL") -> pd.DataFrame:
    return load_all_neurons_csv(path, stim_label=stim_label) if is_all_neurons_csv(path) else load_model_csv(path)


# -----------------------------------------------------------------------------
# Optic flow + MT model (Beyeler-style; same conventions as your other scripts)
# -----------------------------------------------------------------------------

def az_el_to_vector(azimuth_deg: float, elevation_deg: float, magnitude: float = 4.0) -> np.ndarray:
    az = np.radians(float(azimuth_deg))
    el = np.radians(float(elevation_deg))
    x = np.cos(el) * np.cos(az)
    y = -np.sin(el)
    z = np.cos(el) * np.sin(az)
    return np.array([x, y, z], dtype=float) * float(magnitude)

def generate_optic_flow(
    v: np.ndarray,
    w: np.ndarray,
    grid_size=(15, 15),
    focal_length=16.0,
    depth_planes=(2, 4, 8, 16, 32),
    add_noise=False,
    noise_std=1.25,
) -> np.ndarray:
    v = np.array([-v[0], -v[1], v[2]], dtype=float)
    w = np.array([w[0], -w[1], -w[2]], dtype=float)
    H, W = int(grid_size[0]), int(grid_size[1])
    focal_length = float(focal_length) * (H / 15.0)
    fx = fy = focal_length
    cx = W / 2.0
    cy = H / 2.0

    x = np.linspace(0, W - 1, W)
    y = np.linspace(0, H - 1, H)
    X, Y = np.meshgrid(x, y)
    x_n = (X - cx) / fx
    y_n = (Y - cy) / fy

    u_total = np.zeros_like(X, dtype=float)
    v_total = np.zeros_like(Y, dtype=float)
    for Z in depth_planes:
        Z = float(Z)
        u_t = (v[0] + x_n * v[2]) / Z
        v_t = (v[1] + y_n * v[2]) / Z
        u_r = x_n * y_n * w[0] - (1 + x_n**2) * w[1] + y_n * w[2]
        v_r = (1 + y_n**2) * w[0] - x_n * y_n * w[1] - x_n * w[2]
        u_total += u_t + u_r
        v_total += v_t + v_r

    u_total /= max(len(depth_planes), 1)
    v_total /= max(len(depth_planes), 1)

    flow = np.stack([u_total, v_total], axis=-1)
    if add_noise:
        flow = flow + np.random.normal(0.0, float(noise_std), flow.shape)
    return flow

class BeyelerMTModel:
    def __init__(self, num_dirs=8, speeds=(2, 4, 8, 16, 32), norm_mode: str = "l2_global"):
        self.num_dirs = int(num_dirs)
        self.speeds = list(speeds)
        self.norm_mode = str(norm_mode)

        self.pref_dirs = np.linspace(-np.pi, np.pi, self.num_dirs, endpoint=False)
        self.dir_gain = 2.0
        self.s0 = 0.5
        self.sigma_log = 0.6

    def __call__(self, flow: np.ndarray) -> np.ndarray:
        mag = np.linalg.norm(flow, axis=-1)
        direc = np.arctan2(flow[..., 1], flow[..., 0])

        chans = []
        for pref_dir in self.pref_dirs:
            dir_resp = np.exp(self.dir_gain * np.cos(direc - pref_dir) - 1.0)
            for s in self.speeds:
                speed_resp = np.exp(-(np.log2((mag + self.s0) / (s + self.s0)) ** 2) / (2 * self.sigma_log**2))
                chans.append(dir_resp * speed_resp)

        mt = np.stack(chans, axis=-1)

        if self.norm_mode == "sum_per_pixel":
            denom = mt.sum(axis=-1, keepdims=True) + 1e-9
            mt = mt / denom
        elif self.norm_mode == "l2_global":
            l2 = np.sqrt(np.sum(mt**2, dtype=np.float64)) + 1e-12
            mt = mt / l2
        return mt


# -----------------------------------------------------------------------------
# RDM + MDS
# -----------------------------------------------------------------------------

def compute_rdm(X_cond_x_unit: np.ndarray, *, metric: str, zscore_units: bool, unit_norm: bool) -> np.ndarray:
    X = np.asarray(X_cond_x_unit, float)
    cm = np.nanmean(X, axis=0, keepdims=True)
    cm = np.where(np.isfinite(cm), cm, 0.0)
    X = np.where(np.isfinite(X), X, cm)

    if zscore_units:
        mu = np.mean(X, axis=0, keepdims=True)
        sd = np.std(X, axis=0, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        X = (X - mu) / sd

    if unit_norm:
        n = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
        X = X / n

    return squareform(pdist(X, metric=metric))

def classical_mds(D: np.ndarray, k: int = 2) -> np.ndarray:
    D = np.asarray(D, float)
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * (J @ D2 @ J)
    evals, evecs = np.linalg.eigh(B)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    evals_pos = np.maximum(evals[:k], 0.0)
    return evecs[:, :k] * np.sqrt(evals_pos)[None, :]

def run_mds(D: np.ndarray, *, seed: int, n_init: int, max_iter: int) -> np.ndarray:
    if MDS is None:
        return classical_mds(D, k=2)
    m = MDS(n_components=2, dissimilarity="precomputed", metric=True,
            random_state=int(seed), n_init=int(n_init), max_iter=int(max_iter),
            normalized_stress="auto")
    return np.asarray(m.fit_transform(np.asarray(D, float)), float)

def normalized_stress(D: np.ndarray, Y: np.ndarray) -> float:
    dhat = squareform(pdist(np.asarray(Y, float), metric="euclidean"))
    idx = np.triu_indices_from(D, k=1)
    num = np.linalg.norm(D[idx] - dhat[idx])
    den = np.linalg.norm(D[idx]) + 1e-12
    return float(num / den)


# -----------------------------------------------------------------------------
# Build FULL GRID
# -----------------------------------------------------------------------------

def build_stim_grid(az_step: float, el_step: float, el_min: float, el_max: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    az_vals = np.arange(0.0, 360.0, float(az_step), dtype=float)
    el_vals = np.arange(float(el_min), float(el_max) + 1e-9, float(el_step), dtype=float)
    stim_az = []
    stim_el = []
    for el in el_vals:
        for az in az_vals:
            stim_az.append(float(az))
            stim_el.append(float(el))
    return np.asarray(stim_az, float), np.asarray(stim_el, float), az_vals, el_vals

def build_flow_features(stim_az: np.ndarray, stim_el: np.ndarray, *,
                        grid_size: Tuple[int,int], focal_length: float, depth_planes: List[float],
                        speed: float) -> np.ndarray:
    S = stim_az.size
    H,W = int(grid_size[0]), int(grid_size[1])
    X = np.zeros((S, H*W*2), float)
    for i in range(S):
        v = az_el_to_vector(stim_az[i], stim_el[i], magnitude=speed)
        flow = generate_optic_flow(v=v, w=np.zeros(3), grid_size=(H,W),
                                   focal_length=focal_length, depth_planes=tuple(depth_planes),
                                   add_noise=False)
        X[i,:] = flow.reshape(-1)
    return X

def build_mt_features(stim_az: np.ndarray, stim_el: np.ndarray, *,
                      grid_size: Tuple[int,int], focal_length: float, depth_planes: List[float],
                      speed: float, mt_num_dirs: int, mt_speeds: List[float], mt_norm: str) -> np.ndarray:
    S = stim_az.size
    H,W = int(grid_size[0]), int(grid_size[1])
    mt = BeyelerMTModel(num_dirs=int(mt_num_dirs), speeds=tuple(mt_speeds), norm_mode=str(mt_norm))
    test_flow = generate_optic_flow(v=az_el_to_vector(0,0,magnitude=speed), w=np.zeros(3), grid_size=(H,W),
                                    focal_length=focal_length, depth_planes=tuple(depth_planes), add_noise=False)
    D = int(np.prod(mt(test_flow).shape))
    X = np.zeros((S, D), float)
    for i in range(S):
        v = az_el_to_vector(stim_az[i], stim_el[i], magnitude=speed)
        flow = generate_optic_flow(v=v, w=np.zeros(3), grid_size=(H,W),
                                   focal_length=focal_length, depth_planes=tuple(depth_planes),
                                   add_noise=False)
        X[i,:] = mt(flow).reshape(-1)
    return X

def build_model_features_from_csv(df_long: pd.DataFrame, stim_az: np.ndarray, stim_el: np.ndarray) -> Tuple[np.ndarray, List[str]]:
    df = df_long.copy()
    df["Azimuth"] = (df["Azimuth"].astype(float) % 360.0)
    df["Elevation"] = df["Elevation"].astype(float)

    unit_ids = sorted(df["NeuronID"].unique())
    piv = df.pivot_table(index=["Elevation","Azimuth"], columns="NeuronID", values="Response", aggfunc="mean").reindex(columns=unit_ids)
    idx_el = piv.index.get_level_values(0).to_numpy(float)
    idx_az = piv.index.get_level_values(1).to_numpy(float)
    X_all = piv.to_numpy(float)

    cm = np.nanmean(X_all, axis=0, keepdims=True)
    cm = np.where(np.isfinite(cm), cm, 0.0)
    X_all = np.where(np.isfinite(X_all), X_all, cm)

    el_vals = np.unique(idx_el)
    az_vals = np.unique(idx_az)
    az_vals.sort()

    S = stim_az.size
    X = np.zeros((S, len(unit_ids)), float)
    for i in range(S):
        el = float(stim_el[i])
        el_use = float(el_vals[int(np.argmin(np.abs(el_vals - el)))])
        az = float(stim_az[i] % 360.0)
        da = np.abs(((az_vals - az + 180.0) % 360.0) - 180.0)
        az_use = float(az_vals[int(np.argmin(da))])
        m = (np.isclose(idx_el, el_use) & np.isclose(idx_az, az_use))
        rows = np.where(m)[0]
        X[i,:] = X_all[rows[0], :] if rows.size else cm[0]
    return X, unit_ids


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def panel_label(ax, label: str):
    ax.text(-0.12, 1.03, label, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="bottom", ha="left")

def plot_all(out_png: Path, results: List[Dict], *, metric: str):
    n = len(results)
    if n == 0:
        return
    vmin = float(min(np.min(r["D"]) for r in results))
    vmax = float(max(np.max(r["D"]) for r in results))

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
    })

    fig = plt.figure(figsize=(12.8, 3.3 * n))
    gs = fig.add_gridspec(nrows=n, ncols=2, width_ratios=[1.25, 1.0], hspace=0.32, wspace=0.22)

    for i, r in enumerate(results):
        name = r["name"]
        D = r["D"]
        Y = r["Y"]
        stim_az = r["stim_az"]
        stim_el = r["stim_el"]
        az_vals = r["az_vals"]
        el_vals = r["el_vals"]
        A = len(az_vals)
        E = len(el_vals)

        ax0 = fig.add_subplot(gs[i, 0])
        im = ax0.imshow(D, origin="lower", aspect="auto", vmin=vmin, vmax=vmax)
        ax0.set_title(f"{name}  •  RDM ({D.shape[0]} cond)", fontweight="bold")
        for k in range(1, E):
            ax0.axhline(k * A - 0.5, lw=0.6, alpha=0.55)
            ax0.axvline(k * A - 0.5, lw=0.6, alpha=0.55)
        centers = (np.arange(E) * A) + (A - 1) / 2
        ax0.set_yticks(centers)
        ax0.set_yticklabels([f"{int(round(e)):+d}°" for e in el_vals], fontsize=9)
        ax0.set_xticks(centers)
        ax0.set_xticklabels([f"{int(round(e)):+d}°" for e in el_vals], fontsize=9)
        ax0.set_xlabel("Elevation blocks (az varies within)")
        ax0.set_ylabel("Elevation blocks (az varies within)")
        if i == 0:
            panel_label(ax0, "A")

        ax1 = fig.add_subplot(gs[i, 1])
        sc = ax1.scatter(Y[:, 0], Y[:, 1], s=12, c=stim_el, linewidths=0, alpha=0.90)
        ax1.set_title(f"2D MDS (stress={r['stress']:.3f})")
        ax1.set_xlabel("MDS1")
        ax1.set_ylabel("MDS2")
        ax1.set_aspect("equal", adjustable="datalim")
        ax1.grid(True, alpha=0.18)
        if i == 0:
            panel_label(ax1, "B")

    cax = fig.add_axes([0.93, 0.12, 0.012, 0.76])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(f"dissimilarity ({metric})")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", action="append", nargs=2, metavar=("NAME","CSV"), default=[],
                   help='Model dataset CSV: --data "Label" /path/to/file.csv (repeatable)')
    p.add_argument("--outdir", type=str, default="fullgrid_rdm_mds_allinone")
    p.add_argument("--stim-label", type=str, default="VISUAL", help="For all_neurons format only. Use ANY to keep all rows.")

    p.add_argument("--az-step", type=float, default=15.0)
    p.add_argument("--el-step", type=float, default=15.0)
    p.add_argument("--el-min", type=float, default=-90.0)
    p.add_argument("--el-max", type=float, default=90.0)

    p.add_argument("--include-flow", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--include-mt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--grid-size", type=int, default=15)
    p.add_argument("--focal-length", type=float, default=16.0)
    p.add_argument("--depth-planes", type=float, nargs="+", default=[2,4,8,16,32])
    p.add_argument("--speed", type=float, default=4.0)

    p.add_argument("--mt-num-dirs", type=int, default=8)
    p.add_argument("--mt-speeds", type=float, nargs="+", default=[2,4,8,16,32])
    p.add_argument("--mt-norm", type=str, default="l2_global", choices=["none","sum_per_pixel","l2_global"])

    p.add_argument("--rdm-metric", type=str, default="cosine", choices=["cosine","correlation","euclidean"])
    p.add_argument("--zscore-units", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--unit-norm", action=argparse.BooleanOptionalAction, default=False)

    p.add_argument("--mds-seed", type=int, default=1005)
    p.add_argument("--mds-n-init", type=int, default=50)
    p.add_argument("--mds-max-iter", type=int, default=5000)

    return p.parse_args()

def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    stim_label = None if (str(args.stim_label).strip().upper() == "ANY") else str(args.stim_label).strip()

    stim_az, stim_el, az_vals, el_vals = build_stim_grid(args.az_step, args.el_step, args.el_min, args.el_max)
    grid_size = (int(args.grid_size), int(args.grid_size))

    results: List[Dict] = []

    if bool(args.include_flow):
        X_flow = build_flow_features(stim_az, stim_el, grid_size=grid_size,
                                     focal_length=float(args.focal_length),
                                     depth_planes=[float(z) for z in args.depth_planes],
                                     speed=float(args.speed))
        D = compute_rdm(X_flow, metric=str(args.rdm_metric), zscore_units=bool(args.zscore_units), unit_norm=bool(args.unit_norm))
        Y = run_mds(D, seed=args.mds_seed, n_init=args.mds_n_init, max_iter=args.mds_max_iter)
        st = normalized_stress(D, Y)
        np.savez_compressed(outdir / "INPUT_Flow__fullgrid_rdm_mds.npz",
                            D=D, Y=Y, stim_az=stim_az, stim_el=stim_el, az_vals=az_vals, el_vals=el_vals)
        results.append({"name":"INPUT: optic flow", "D":D, "Y":Y, "stim_az":stim_az, "stim_el":stim_el,
                        "az_vals":az_vals, "el_vals":el_vals, "stress":st})

    if bool(args.include_mt):
        X_mt = build_mt_features(stim_az, stim_el, grid_size=grid_size,
                                 focal_length=float(args.focal_length),
                                 depth_planes=[float(z) for z in args.depth_planes],
                                 speed=float(args.speed),
                                 mt_num_dirs=int(args.mt_num_dirs),
                                 mt_speeds=[float(s) for s in args.mt_speeds],
                                 mt_norm=str(args.mt_norm))
        D = compute_rdm(X_mt, metric=str(args.rdm_metric), zscore_units=bool(args.zscore_units), unit_norm=bool(args.unit_norm))
        Y = run_mds(D, seed=args.mds_seed, n_init=args.mds_n_init, max_iter=args.mds_max_iter)
        st = normalized_stress(D, Y)
        np.savez_compressed(outdir / "MT_Beyeler__fullgrid_rdm_mds.npz",
                            D=D, Y=Y, stim_az=stim_az, stim_el=stim_el, az_vals=az_vals, el_vals=el_vals)
        results.append({"name":f"MT: Beyeler ({args.mt_norm})", "D":D, "Y":Y, "stim_az":stim_az, "stim_el":stim_el,
                        "az_vals":az_vals, "el_vals":el_vals, "stress":st})

    for name, csv_path in (args.data or []):
        path = Path(csv_path)
        df = load_any_csv(path, stim_label=stim_label)
        X_model, unit_ids = build_model_features_from_csv(df, stim_az=stim_az, stim_el=stim_el)

        D = compute_rdm(X_model, metric=str(args.rdm_metric), zscore_units=bool(args.zscore_units), unit_norm=bool(args.unit_norm))
        Y = run_mds(D, seed=args.mds_seed, n_init=args.mds_n_init, max_iter=args.mds_max_iter)
        st = normalized_stress(D, Y)

        name_clean = _sanitize_name(name)
        np.savez_compressed(outdir / f"{name_clean}__fullgrid_rdm_mds.npz",
                            D=D, Y=Y, stim_az=stim_az, stim_el=stim_el, az_vals=az_vals, el_vals=el_vals,
                            unit_ids=np.array(unit_ids, dtype=object))
        results.append({"name":f"MODEL: {name}", "D":D, "Y":Y, "stim_az":stim_az, "stim_el":stim_el,
                        "az_vals":az_vals, "el_vals":el_vals, "stress":st})

    out_png = outdir / "FULLGRID_RDM_MDS_ALL.png"
    plot_all(out_png, results, metric=str(args.rdm_metric))
    print(f"[OK] wrote {out_png} and {out_png.with_suffix('.pdf')}")
    print(f"[OK] wrote per-dataset .npz files in {outdir}")

if __name__ == "__main__":
    main()
