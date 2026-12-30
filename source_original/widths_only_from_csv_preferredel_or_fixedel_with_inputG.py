#!/usr/bin/env python3
"""
widths_only_from_csv_preferredel.py
===================================

Widths-only script (PD + FWHM plots) that implements the *width-method fix* used in:

  comprehensive_analysis_zscore_flags_v4_fig3_panels_sum_match_comprehensive_keepfi_v12_width_method_fix.py

Core idea
---------
Instead of collapsing across elevations first (which can create spiky azimuth profiles and
artificially tiny widths for some model units), widths are computed using one of:

  1) preferred_el (recommended): for each unit, find the (az,el) location of its global max,
     then compute FWHM on that *preferred elevation ring* (optionally averaging ±band rings).
  2) collapse_max (old): y(az)=max_el response
  3) collapse_mean: y(az)=mean_el response

The FWHM itself is computed on a circular azimuth axis using:
  - periodic interpolation to a fine azimuth grid (0..360, step=--width-fine-deg)
  - baseline-subtracted half-max threshold (p10/min/median)
  - contiguous above-threshold region around the peak (wrap-safe)

This matches the v12 "width method fix" implementation. See citations in that file for the API and logic.

Accepted input CSV formats
--------------------------
1) Long-form "model" CSV:
   Columns: NeuronID, Azimuth, Elevation, Response

2) all_neurons_mstd.csv-style:
   Columns include: neuron_id, azimuth, elevation, spike_rate, stim_label
   - default filter stim_label == "VISUAL" (override with --stim-label ANY)

Outputs (per dataset)
---------------------
  outdir/NAME__widths_hist.png
  outdir/NAME__width_vs_pdaz.png
  outdir/NAME__width_summary.csv

Plus:
  outdir/widths_summary_across_datasets.csv

python widths_only_from_csv_preferredel_or_fixedel_with_inputG.py ^
  --data "Real MSTd" all_neurons_mstd.csv ^
  --data "Norm Uniform Flow" norm_activity_flow.csv ^
  --data "Unnorm Uniform Flow" unnorm_activity_flow.csv ^
  --data "Macaque Flow" norm_activity_macaque.csv ^
  --data "Noise Flow" norm_activity_noise.csv ^
  --outdir widths_inputG ^
  --width-method preferred_el ^
  --G-source input ^
  --geom-intrinsic-cos 


"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
# -----------------------------------------------------------------------------
# Reading
# -----------------------------------------------------------------------------

def _sanitize_name(name: str) -> str:
    name = name.strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9_\-]+", "", name)
    return name or "dataset"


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
        raise ValueError(
            f"{path} does not look like all_neurons format. "
            f"Expected at least {sorted(needed)} but found {list(df.columns)}"
        )

    if stim_label is not None:
        if "stim_label" not in df.columns:
            raise ValueError(f"{path} has no 'stim_label' column, but you set --stim-label.")
        df = df[df["stim_label"] == stim_label].copy()

    df = df.rename(
        columns={
            "neuron_id": "NeuronID",
            "azimuth": "Azimuth",
            "elevation": "Elevation",
            "spike_rate": "Response",
        }
    )

    for c in ["Azimuth", "Elevation", "Response"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["NeuronID", "Azimuth", "Elevation", "Response"])

    return df.groupby(["NeuronID", "Azimuth", "Elevation"], as_index=False)["Response"].mean()


def load_any_csv(path: Path, stim_label: Optional[str] = "VISUAL") -> pd.DataFrame:
    df0 = pd.read_csv(path, nrows=5)
    if {"neuron_id", "spike_rate", "azimuth", "elevation"}.issubset(df0.columns):
        return load_all_neurons_csv(path, stim_label=stim_label)
    return load_model_csv(path)


def df_to_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List]:
    unit_ids = sorted(df["NeuronID"].unique())
    pivot = (
        df.pivot_table(index=["Elevation", "Azimuth"], columns="NeuronID", values="Response", aggfunc="mean")
        .reindex(columns=unit_ids)
        .sort_index(level=["Elevation", "Azimuth"])
    )
    elev = pivot.index.get_level_values("Elevation").to_numpy(float)
    az = pivot.index.get_level_values("Azimuth").to_numpy(float)
    stim = np.column_stack([az, elev])
    X = pivot.to_numpy(float)
    return stim, X, unit_ids


# -----------------------------------------------------------------------------
# PD (vector sum on sphere)
# -----------------------------------------------------------------------------

def _az_el_to_vec_deg(az_deg, el_deg):
    az = np.deg2rad(az_deg)
    el = np.deg2rad(el_deg)
    x = np.cos(el) * np.cos(az)
    y = -np.sin(el)
    z = np.cos(el) * np.sin(az)
    v = np.stack([x, y, z], axis=-1)
    v /= (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
    return v


def preferred_directions(stim: np.ndarray, M: np.ndarray):
    stim = np.asarray(stim, float)
    M = np.asarray(M, float)
    V = _az_el_to_vec_deg(stim[:, 0], stim[:, 1])  # [S,3]
    W = np.maximum(M, 0.0)
    vec = V.T @ W  # [3,N]
    vec /= (np.linalg.norm(vec, axis=0, keepdims=True) + 1e-12)
    x, y, z = vec[0], vec[1], vec[2]
    pd_az = (np.degrees(np.arctan2(z, x)) + 360.0) % 360.0
    pd_el = -np.degrees(np.arcsin(np.clip(y, -1.0, 1.0)))
    return pd_az, pd_el


# -----------------------------------------------------------------------------
# Width: v12 "width method fix" implementation
# -----------------------------------------------------------------------------

def _wrap_deg(a):
    return (a + 360.0) % 360.0


def _interp_cross(x0, y0, x1, y1, ythr):
    if y1 == y0:
        return x0
    t = (ythr - y0) / (y1 - y0)
    return x0 + t * (x1 - x0)


def _circular_interp_0_360(az_deg: np.ndarray, y: np.ndarray, fine_deg: float = 0.5):
    """Periodic linear interpolation onto az_fine in [0,360)."""
    az = (np.asarray(az_deg, float) % 360.0).copy()
    y = np.asarray(y, float).copy()
    order = np.argsort(az)
    az, y = az[order], y[order]

    good = np.isfinite(az) & np.isfinite(y)
    az, y = az[good], y[good]
    if az.size < 2:
        az_fine = np.arange(0.0, 360.0, float(fine_deg))
        return az_fine, np.full_like(az_fine, np.nan, dtype=float)

    az_ext = np.concatenate([az[-1:] - 360.0, az, az[:1] + 360.0])
    y_ext = np.concatenate([y[-1:], y, y[:1]])

    az_fine = np.arange(0.0, 360.0, float(fine_deg))
    y_fine = np.interp(az_fine, az_ext, y_ext)
    return az_fine, y_fine


def _baseline_1d(y: np.ndarray, mode: str = "p10", pct: float = 10.0):
    y = np.asarray(y, float)
    if mode == "min":
        return float(np.nanmin(y))
    if mode == "median":
        return float(np.nanmedian(y))
    if mode == "p10":
        return float(np.nanpercentile(y, pct))
    return float(np.nanmin(y))


def _fwhm_from_az_profile(
    az_vals: np.ndarray,
    y_az: np.ndarray,
    *,
    fine_deg: float = 0.5,
    rectify: bool = True,
    use_baseline: bool = True,
    baseline_mode: str = "p10",
    baseline_pct: float = 10.0,
    min_dynamic_range: float = 1e-3,
):
    """FWHM on a circular azimuth axis for a single 1D tuning curve."""
    y = np.asarray(y_az, float)
    if rectify:
        y = np.maximum(y, 0.0)

    az_fine, y_fine = _circular_interp_0_360(az_vals, y, fine_deg=fine_deg)
    if not np.isfinite(y_fine).any():
        return np.nan

    peak_val = float(np.nanmax(y_fine))
    if not np.isfinite(peak_val) or peak_val <= 0:
        return np.nan

    if use_baseline:
        base = _baseline_1d(y_fine, mode=baseline_mode, pct=baseline_pct)
        dr = peak_val - base
        if not np.isfinite(base) or dr <= float(min_dynamic_range):
            return np.nan
        thr = base + 0.5 * dr
    else:
        thr = 0.5 * peak_val

    peak_idx = int(np.nanargmax(y_fine))
    peak_az = float(az_fine[peak_idx])
    shift = -peak_az

    az_shift = ((az_fine + shift + 180.0) % 360.0) - 180.0
    sidx = np.argsort(az_shift)
    az_shift = az_shift[sidx]
    y_shift = y_fine[sidx]

    above = y_shift >= thr
    if not np.any(above):
        return np.nan

    i0 = int(np.argmin(np.abs(az_shift)))

    ir = i0
    while ir + 1 < len(az_shift) and above[ir + 1]:
        ir += 1
    xR = _interp_cross(
        az_shift[ir], y_shift[ir],
        az_shift[min(ir + 1, len(az_shift) - 1)], y_shift[min(ir + 1, len(y_shift) - 1)],
        thr
    )

    il = i0
    while il - 1 >= 0 and above[il - 1]:
        il -= 1
    xL = _interp_cross(
        az_shift[max(il - 1, 0)], y_shift[max(il - 1, 0)],
        az_shift[il], y_shift[il],
        thr
    )

    return float(np.clip(_wrap_deg(xR - xL), 0.0, 360.0))


def fwhm_beyeler_style(
    stim: np.ndarray,
    M: np.ndarray,
    *,
    width_method: str = "preferred_el",
    fine_deg: float = 0.5,
    rectify: bool = True,
    use_baseline: bool = True,
    baseline_mode: str = "p10",
    baseline_pct: float = 10.0,
    min_dynamic_range: float = 1e-3,
    preferred_el_band: int = 0,
    fixed_elevation: float = 0.0,
):
    """
    Compute per-unit FWHM along azimuth with better-defined elevation handling.

    width_method:
      - 'fixed_el'     : compute FWHM on a user-chosen elevation ring (nearest available)
      - 'collapse_max'  : y(az) = max_el response (old behavior; can be artificially sharp)
      - 'collapse_mean' : y(az) = mean_el response
      - 'preferred_el'  : pick each unit's preferred elevation (global max over az×el),
                          then compute FWHM on that elevation ring (optionally averaging ±band).
    """
    stim = np.asarray(stim, float)
    M = np.asarray(M, float)

    az_vals = np.unique(stim[:, 0] % 360.0)
    el_vals = np.unique(stim[:, 1])
    A, E = len(az_vals), len(el_vals)

    az_to_i = {v: i for i, v in enumerate(az_vals)}
    el_to_i = {v: i for i, v in enumerate(el_vals)}
    N = M.shape[1]

    cube = np.full((E, A, N), np.nan, float)
    for (az, el), row in zip(stim, M):
        cube[el_to_i[float(el)], az_to_i[float(az % 360.0)], :] = row

    widths = np.full(N, np.nan, float)

    for n in range(N):
        y_EA = cube[:, :, n]

        if width_method == "collapse_max":
            y_az = np.nanmax(y_EA, axis=0)
        elif width_method == "collapse_mean":
            y_az = np.nanmean(y_EA, axis=0)
        elif width_method == "fixed_el":
            # Use the elevation ring nearest to the requested fixed_elevation
            el_idx = int(np.argmin(np.abs(el_vals - float(fixed_elevation))))
            y_az = y_EA[el_idx, :]
        elif width_method == "preferred_el":
            if not np.isfinite(y_EA).any():
                continue
            idx = int(np.nanargmax(y_EA))
            el_idx = idx // A
            lo = max(0, el_idx - int(preferred_el_band))
            hi = min(E, el_idx + int(preferred_el_band) + 1)
            y_az = np.nanmean(y_EA[lo:hi, :], axis=0)
        else:
            raise ValueError(f"Unknown width_method: {width_method}")

        widths[n] = _fwhm_from_az_profile(
            az_vals, y_az,
            fine_deg=fine_deg,
            rectify=rectify,
            use_baseline=use_baseline,
            baseline_mode=baseline_mode,
            baseline_pct=baseline_pct,
            min_dynamic_range=min_dynamic_range,
        )

    return widths




# -----------------------------------------------------------------------------
# Input-manifold magnification from optic-flow Jacobian (Beyeler-style flow)
# -----------------------------------------------------------------------------

def az_el_to_vector(azimuth_deg: float, elevation_deg: float, magnitude: float = 4.0) -> np.ndarray:
    """
    Heading direction unit vector scaled by magnitude.
    Matches the convention used in your fig1b and fig4 scripts.
    """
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
    focal_length: float = 16.0,
    depth_planes=(2, 4, 8, 16, 32),
    add_noise: bool = False,
    noise_std: float = 1.25,
) -> np.ndarray:
    """
    Pinhole motion-field equation averaged across depth planes.
    Same structure as your fig1b / fig4 helper scripts (pure translation when w=0).
    Returns flow with shape (H,W,2).
    """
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

def flow_vector_for_heading(
    az_deg: float,
    el_deg: float,
    *,
    grid_size=(15, 15),
    focal_length: float = 16.0,
    depth_planes=(2, 4, 8, 16, 32),
    flow_mag: float = 4.0,
    normalize_vector: bool = True,
) -> np.ndarray:
    v = az_el_to_vector(az_deg, el_deg, magnitude=flow_mag)
    w = np.zeros(3, dtype=float)  # pure translation
    flow = generate_optic_flow(v, w, grid_size=grid_size, focal_length=focal_length, depth_planes=depth_planes, add_noise=False)
    vec = flow.reshape(-1).astype(np.float64)
    if normalize_vector:
        vec = vec / (np.linalg.norm(vec) + 1e-12)
    return vec

def input_ring_metric_G(
    az_vals_deg: np.ndarray,
    *,
    elevation_deg: float,
    grid_size=(15, 15),
    focal_length: float = 16.0,
    depth_planes=(2, 4, 8, 16, 32),
    flow_mag: float = 4.0,
    normalize_vector: bool = True,
    intrinsic_cos: bool = True,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate input-manifold magnification on an azimuth ring at fixed elevation:
      G_input(az) ~ || d y / d theta ||^2
    where y is the flattened optic-flow vector (optionally L2-normalized).

    Uses circular finite differences on the azimuth grid.
    """
    az = (np.asarray(az_vals_deg, float) % 360.0)
    order = np.argsort(az)
    az = az[order]
    A = az.size
    if A < 3:
        return az, np.full_like(az, np.nan, dtype=float)

    # step
    diffs = np.diff(np.r_[az, az[0] + 360.0])
    step_deg = float(np.median(diffs))
    dtheta = np.deg2rad(step_deg)
    if intrinsic_cos:
        dtheta = max(eps, float(np.cos(np.deg2rad(float(elevation_deg))) * dtheta))
    else:
        dtheta = max(eps, dtheta)

    Y = np.stack([
        flow_vector_for_heading(
            float(a), float(elevation_deg),
            grid_size=grid_size,
            focal_length=focal_length,
            depth_planes=depth_planes,
            flow_mag=flow_mag,
            normalize_vector=normalize_vector,
        ) for a in az
    ], axis=0)  # (A, D)

    dY = (np.roll(Y, -1, axis=0) - np.roll(Y, 1, axis=0)) / (2.0 * dtheta)
    G = np.sum(dY * dY, axis=1)
    return az, G

# -----------------------------------------------------------------------------
# Population-manifold magnification G(az) on an elevation ring
# -----------------------------------------------------------------------------

def _preprocess_condition_vectors(X_cond_by_unit: np.ndarray, *, zscore_units: bool, unit_norm: bool) -> np.ndarray:
    """
    X_cond_by_unit: shape (A, N) where rows are conditions (az positions on a fixed elevation ring),
                    columns are units.
    """
    X = np.asarray(X_cond_by_unit, float)
    # fill NaNs with column means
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

    return X

def _pairwise_distance(u: np.ndarray, v: np.ndarray, metric: str) -> float:
    if metric == "euclidean":
        return float(np.linalg.norm(u - v))
    if metric == "cosine":
        du = np.linalg.norm(u) + 1e-12
        dv = np.linalg.norm(v) + 1e-12
        return float(1.0 - (u @ v) / (du * dv))
    if metric == "correlation":
        u0 = u - np.mean(u)
        v0 = v - np.mean(v)
        du = np.linalg.norm(u0) + 1e-12
        dv = np.linalg.norm(v0) + 1e-12
        return float(1.0 - (u0 @ v0) / (du * dv))
    raise ValueError("geom_metric must be one of: euclidean, cosine, correlation")

def population_ring_metric_G(
    az_vals_deg: np.ndarray,
    X_ring_az_by_unit: np.ndarray,
    *,
    elevation_deg: float,
    geom_metric: str = "euclidean",
    zscore_units: bool = True,
    unit_norm: bool = False,
    intrinsic_cos: bool = True,
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Estimate local magnification G(az) ~ ||dX/dtheta||^2 on a circular azimuth ring.

    Returns:
      az_vals_deg (A,)
      G_vals (A,)  (aligned to az_vals_deg samples)
    """
    az = (np.asarray(az_vals_deg, float) % 360.0)
    order = np.argsort(az)
    az = az[order]
    X = np.asarray(X_ring_az_by_unit, float)[order, :]

    X = _preprocess_condition_vectors(X, zscore_units=zscore_units, unit_norm=unit_norm)

    A = az.shape[0]
    if A < 3:
        return az, np.full_like(az, np.nan, dtype=float)

    # step in radians, assume regular grid but compute median diff
    diffs = np.diff(np.r_[az, az[0] + 360.0])
    step_deg = float(np.median(diffs))
    dtheta = np.deg2rad(step_deg)

    # intrinsic coordinate correction: tangent displacement in az direction scales by cos(phi)
    if intrinsic_cos:
        dtheta = max(eps, float(np.cos(np.deg2rad(float(elevation_deg))) * dtheta))
    else:
        dtheta = max(eps, dtheta)

    # adjacent distances on the ring
    d2 = np.zeros(A, float)
    for i in range(A):
        j = (i + 1) % A
        d = _pairwise_distance(X[i], X[j], geom_metric)
        d2[i] = d * d

    # assign G at each az sample as average of incoming/outgoing edge d^2 / dtheta^2
    G = np.zeros(A, float)
    for i in range(A):
        d2_prev = d2[(i - 1) % A]
        d2_next = d2[i]
        G[i] = 0.5 * (d2_prev + d2_next) / (dtheta * dtheta + eps)

    return az, G

def plot_width_vs_inv_sqrtG(
    out_png: Path,
    inv_sqrtG: np.ndarray,
    widths: np.ndarray,
    title: str,
):
    ok = np.isfinite(inv_sqrtG) & np.isfinite(widths)
    fig = plt.figure(figsize=(8.8, 6.3))
    plt.scatter(inv_sqrtG[ok], widths[ok], s=12, alpha=0.6)
    plt.title(title, fontweight="bold")
    plt.xlabel(r"$1/\sqrt{G}$  (arb. units)")
    plt.ylabel("FWHM width (deg)")
    plt.grid(True, alpha=0.25)
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), dpi=250, bbox_inches="tight")

    plt.close(fig)

def plot_G_ring_curve(out_png: Path, az_deg: np.ndarray, G: np.ndarray, title: str):
    ok = np.isfinite(az_deg) & np.isfinite(G)
    fig = plt.figure(figsize=(9, 4.5))
    plt.plot(az_deg[ok], G[ok], linewidth=2.0)
    plt.title(title, fontweight="bold")
    plt.xlabel("Azimuth (deg)")
    plt.ylabel(r"$G(\mathrm{az}) \approx ||dX/d\theta||^2$")
    plt.xlim(0, 360)
    plt.grid(True, alpha=0.25)
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), dpi=250, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Running mean overlay + plots
# -----------------------------------------------------------------------------

def circular_running_mean_by_az(
    az_deg: np.ndarray,
    y: np.ndarray,
    *,
    step_deg: float = 15.0,
    window_deg: float = 45.0,
    min_n: int = 3,
):
    az = np.asarray(az_deg, float) % 360.0
    y = np.asarray(y, float)
    ok = np.isfinite(az) & np.isfinite(y)
    az = az[ok]
    y = y[ok]

    centers = np.arange(0.0, 360.0, step_deg)
    half = 0.5 * float(window_deg)
    means = np.full_like(centers, np.nan, dtype=float)

    for i, c in enumerate(centers):
        d = np.abs(((az - c + 180.0) % 360.0) - 180.0)
        m = d <= half
        if int(np.sum(m)) >= int(min_n):
            means[i] = float(np.nanmean(y[m]))
    return centers, means


def plot_width_hist(out_png: Path, widths: np.ndarray, title: str):
    w = widths[np.isfinite(widths)]
    fig = plt.figure(figsize=(8, 6))
    plt.hist(w, bins=30, alpha=0.85, edgecolor="black")
    plt.title(title, fontweight="bold")
    plt.xlabel("FWHM width (deg)")
    plt.ylabel("Count")
    plt.grid(True, alpha=0.25)
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_width_vs_pdaz(out_png: Path, pd_az: np.ndarray, widths: np.ndarray, title: str, *, runavg_step: float = 15.0, runavg_window: float = 45.0):
    ok = np.isfinite(pd_az) & np.isfinite(widths)
    fig = plt.figure(figsize=(9, 6.5))
    plt.scatter(pd_az[ok], widths[ok], s=10, alpha=0.6)
    c, m = circular_running_mean_by_az(pd_az[ok], widths[ok], step_deg=runavg_step, window_deg=runavg_window)
    plt.plot(c, m, linewidth=2.5)
    plt.title(title, fontweight="bold")
    plt.xlabel("Preferred azimuth (deg)")
    plt.ylabel("FWHM width (deg)")
    plt.xlim(0, 360)
    plt.grid(True, alpha=0.25)
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), dpi=250, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# CLI + main
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", action="append", nargs=2, metavar=("NAME", "CSV"), required=True,
                   help='Add a dataset: --data "Label" /path/to/file.csv (repeatable)')
    p.add_argument("--outdir", type=str, default="widths_only_out")

    p.add_argument("--stim-label", type=str, default="VISUAL",
                   help="For all_neurons format only: which stim_label to keep. Use ANY to keep all rows.")

    # Width params (match v12 script interface)
    p.add_argument("--width-method", type=str, default="preferred_el",
                   choices=["preferred_el", "fixed_el", "collapse_max", "collapse_mean"])
    p.add_argument("--width-preferred-el-band", type=int, default=0)
    p.add_argument("--width-fixed-elevation", type=float, default=0.0,
                   help="Used when --width-method fixed_el: elevation ring (deg). Nearest available elevation will be used.")
    p.add_argument("--width-fine-deg", type=float, default=0.5)
    p.add_argument("--width-rectify", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--width-use-baseline", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--width-baseline-mode", type=str, default="p10", choices=["min", "median", "p10"])
    p.add_argument("--width-baseline-pct", type=float, default=10.0)
    p.add_argument("--width-min-dynamic-range", type=float, default=1e-3)


    # Geometry / magnification plot (width vs 1/sqrt(G))
    p.add_argument("--geom-metric", type=str, default="euclidean", choices=["euclidean","cosine","correlation"],
                   help="Distance metric for condition vectors when estimating population-manifold magnification G(az).")
    p.add_argument("--geom-zscore-units", action=argparse.BooleanOptionalAction, default=True,
                   help="Z-score each unit across azimuth conditions on the ring before computing distances for G.")
    p.add_argument("--geom-unit-norm", action=argparse.BooleanOptionalAction, default=False,
                   help="L2-normalize each condition vector before computing distances for G.")
    p.add_argument("--geom-intrinsic-cos", action=argparse.BooleanOptionalAction, default=True,
                   help="Use intrinsic azimuth arc scaling by cos(elevation) when estimating G.")
    p.add_argument("--geom-plot", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--G-source", type=str, default="pop", choices=["pop","input"])
                   #, help="Which magnification G to use for width-vs-1/sqrt(G) plot: "
                   #     "'pop' uses population responses; 'input' uses optic-flow input manifold Jacobian (Beyeler-style flow).")
    # Input-manifold (optic-flow) G settings (only used when --G-source input)
    p.add_argument("--flow-grid-size", type=int, nargs=2, default=[15, 15],
                   help="Optic-flow generator grid size (H W) for input-manifold G.")
    p.add_argument("--flow-focal-length", type=float, default=16.0,
                   help="Optic-flow generator focal length (matches fig1b/fig4 scripts).")
    p.add_argument("--flow-depth-planes", type=float, nargs="+", default=[2, 4, 8, 16, 32],
                   help="Depth planes used to average optic flow.")
    p.add_argument("--flow-mag", type=float, default=4.0,
                   help="Translation magnitude for optic-flow generator.")
    p.add_argument("--flow-normalize-vector", action=argparse.BooleanOptionalAction, default=True,
                   help="If True, L2-normalize flattened flow vector before computing input-manifold Jacobian.")

                   #help="If True, output width vs 1/sqrt(G) scatter and per-ring G(az) curves.")

    # Running mean overlay
    p.add_argument("--runavg-step", type=float, default=15.0)
    p.add_argument("--runavg-window", type=float, default=45.0)

    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    stim_label = None if (args.stim_label.strip().upper() == "ANY") else args.stim_label.strip()

    summary_rows = []

    for name, csv_path in args.data:
        name_clean = _sanitize_name(name)
        path = Path(csv_path)

        df = load_any_csv(path, stim_label=stim_label)
        stim, X, unit_ids = df_to_matrix(df)

        pd_az, pd_el = preferred_directions(stim, X)

        widths = fwhm_beyeler_style(
            stim, X,
            width_method=args.width_method,
            fine_deg=args.width_fine_deg,
            rectify=args.width_rectify,
            use_baseline=args.width_use_baseline,
            baseline_mode=args.width_baseline_mode,
            baseline_pct=args.width_baseline_pct,
            min_dynamic_range=args.width_min_dynamic_range,
            preferred_el_band=args.width_preferred_el_band,
            fixed_elevation=args.width_fixed_elevation,
        )


        # --- Population-manifold magnification G(az) on each elevation ring ---
        # We compute G for all available elevation rings (from the dataset), then
        # assign each unit a G value at its PD_az on the ring used for its width calculation.
        az_unique = np.unique(stim[:, 0] % 360.0)
        el_unique = np.unique(stim[:, 1])
        A = len(az_unique)

        # Build cube (E, A, N) similarly to fwhm_beyeler_style for reuse
        az_to_i = {v: i for i, v in enumerate(az_unique)}
        el_to_i = {v: i for i, v in enumerate(el_unique)}
        N = X.shape[1]
        cube = np.full((len(el_unique), len(az_unique), N), np.nan, float)
        for (az, el), row in zip(stim, X):
            cube[el_to_i[float(el)], az_to_i[float(az % 360.0)], :] = row

        # Precompute G(az) curves per elevation (population or input)
        G_by_el = {}
        az_sorted_ref = None
        for elv in el_unique:
            if str(args.G_source) == "input":
                az_sorted, G = input_ring_metric_G(
                    az_unique,
                    elevation_deg=float(elv),
                    grid_size=tuple(int(x) for x in args.flow_grid_size),
                    focal_length=float(args.flow_focal_length),
                    depth_planes=[float(z) for z in args.flow_depth_planes],
                    flow_mag=float(args.flow_mag),
                    normalize_vector=bool(args.flow_normalize_vector),
                    intrinsic_cos=bool(args.geom_intrinsic_cos),
                )
            else:
                az_sorted, G = population_ring_metric_G(
                    az_unique, cube[el_to_i[float(elv)], :, :],
                    elevation_deg=float(elv),
                    geom_metric=args.geom_metric,
                    zscore_units=bool(args.geom_zscore_units),
                    unit_norm=bool(args.geom_unit_norm),
                    intrinsic_cos=bool(args.geom_intrinsic_cos),
                )
            G_by_el[float(elv)] = (az_sorted, G)
            az_sorted_ref = az_sorted

            if bool(args.geom_plot):
                plot_G_ring_curve(
                    outdir / f"{name_clean}__G_ring_el{float(elv):+g}.png",
                    az_sorted, G,
                    title=f"{name}  •  G(az) on elevation {float(elv):+g}°",
                )

        # Determine which elevation ring to use for each unit (match width-method choice)
        unit_el_for_G = np.full(N, np.nan, float)
        if args.width_method == "fixed_el":
            # nearest available ring
            el_idx = int(np.argmin(np.abs(el_unique - float(args.width_fixed_elevation))))
            unit_el_for_G[:] = float(el_unique[el_idx])
        elif args.width_method == "preferred_el":
            for n in range(N):
                y_EA = cube[:, :, n]
                if not np.isfinite(y_EA).any():
                    continue
                idx = int(np.nanargmax(y_EA))
                el_idx = idx // A
                unit_el_for_G[n] = float(el_unique[el_idx])
        else:
            # collapse methods: no single ring; default to nearest to 0 (common choice)
            el_idx = int(np.argmin(np.abs(el_unique - 0.0)))
            unit_el_for_G[:] = float(el_unique[el_idx])

        # Assign G at each unit's PD_az
        G_at_pd = np.full(N, np.nan, float)
        inv_sqrtG = np.full(N, np.nan, float)
        for n in range(N):
            elv = float(unit_el_for_G[n]) if np.isfinite(unit_el_for_G[n]) else np.nan
            if not np.isfinite(elv) or elv not in G_by_el:
                continue
            az_sorted, G = G_by_el[elv]
            if not np.isfinite(pd_az[n]) or not np.isfinite(G).any():
                continue
            # nearest az sample
            az0 = float(pd_az[n] % 360.0)
            j = int(np.argmin(np.abs(((az_sorted - az0 + 180.0) % 360.0) - 180.0)))
            g = float(G[j])
            if np.isfinite(g) and g > 0:
                G_at_pd[n] = g
                inv_sqrtG[n] = 1.0 / np.sqrt(g)

        if bool(args.geom_plot):
            plot_width_vs_inv_sqrtG(
                outdir / f"{name_clean}__width_vs_inv_sqrtG.png",
                inv_sqrtG, widths,
                title=f"{name}  •  FWHM width vs 1/sqrt(G) (G_source={args.G_source})",
            )

        per_unit = pd.DataFrame({
            "NeuronID": unit_ids,
            "PD_az_deg": pd_az,
            "PD_el_deg": pd_el,
            "FWHM_width_deg": widths,
            "G_at_PD": G_at_pd,
            "inv_sqrtG_at_PD": inv_sqrtG,
            "G_ring_elevation_used": unit_el_for_G,

            "width_method": args.width_method,
            "width_preferred_el_band": int(args.width_preferred_el_band),
            "width_fixed_elevation": float(args.width_fixed_elevation),
            "width_fixed_elevation": float(args.width_fixed_elevation),
            "width_fine_deg": float(args.width_fine_deg),
            "width_rectify": bool(args.width_rectify),
            "width_use_baseline": bool(args.width_use_baseline),
            "width_baseline_mode": args.width_baseline_mode,
            "width_baseline_pct": float(args.width_baseline_pct),
            "width_min_dynamic_range": float(args.width_min_dynamic_range),
        })
        per_unit.to_csv(outdir / f"{name_clean}__width_summary.csv", index=False)

        plot_width_hist(outdir / f"{name_clean}__widths_hist.png", widths, title=f"{name}  •  FWHM width distribution")
        plot_width_vs_pdaz(
            outdir / f"{name_clean}__width_vs_pdaz.png",
            pd_az, widths,
            title=f"{name}  •  FWHM width vs preferred azimuth",
            runavg_step=args.runavg_step,
            runavg_window=args.runavg_window,
        )

        w = widths[np.isfinite(widths)]
        summary_rows.append({
            "dataset": name,
            "csv": str(path),
            "n_units": int(len(unit_ids)),
            "n_units_finite_width": int(np.isfinite(widths).sum()),
            "width_mean_deg": float(np.nanmean(w)) if w.size else np.nan,
            "width_median_deg": float(np.nanmedian(w)) if w.size else np.nan,
            "width_p10_deg": float(np.nanpercentile(w, 10)) if w.size else np.nan,
            "width_p90_deg": float(np.nanpercentile(w, 90)) if w.size else np.nan,
            "inv_sqrtG_mean": float(np.nanmean(inv_sqrtG[np.isfinite(inv_sqrtG)])) if np.isfinite(inv_sqrtG).any() else np.nan,
            "width_vs_inv_sqrtG_pearson": float(np.corrcoef(inv_sqrtG[np.isfinite(inv_sqrtG)&np.isfinite(widths)], widths[np.isfinite(inv_sqrtG)&np.isfinite(widths)])[0,1]) if (np.isfinite(inv_sqrtG)&np.isfinite(widths)).sum()>=5 else np.nan,

            "stim_label_filter": args.stim_label,
            "width_method": args.width_method,
            "width_preferred_el_band": int(args.width_preferred_el_band),
            "width_fixed_elevation": float(args.width_fixed_elevation),
            "width_fixed_elevation": float(args.width_fixed_elevation),
            "width_fine_deg": float(args.width_fine_deg),
            "width_rectify": bool(args.width_rectify),
            "width_use_baseline": bool(args.width_use_baseline),
            "width_baseline_mode": args.width_baseline_mode,
            "width_baseline_pct": float(args.width_baseline_pct),
            "width_min_dynamic_range": float(args.width_min_dynamic_range),
        })

        print(f"[OK] {name}: saved plots + CSV to {outdir}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(outdir / "widths_summary_across_datasets.csv", index=False)
    print(f"\nSaved dataset summary: {outdir / 'widths_summary_across_datasets.csv'}")


if __name__ == "__main__":
    main()
