#!/usr/bin/env python3
"""
fi_only_from_csv.py
===================

Compute and plot Fisher Information (FI) tuning curves vs azimuth for any number of datasets.

This script is a standalone extraction of the FI pipeline used in:
  comprehensive_analysis_zscore_flags_v4_fig3_panels_sum_match_comprehensive_keepfi_add_elpm45_rdmmds_v3_pipeline_runavgwidth.py

Key behaviors (matched)
-----------------------
Two FI implementations are supported (same as the comprehensive script):

1) noise_model="poisson"  (Figure-2-style dense additive-floor FI)
   - For a fixed elevation slice, take each unit's azimuth tuning on the coarse azimuth samples.
   - Periodic cubic spline interpolate each unit to a dense grid (fine_deg).
   - Rectify to >=0, optionally smooth on the fine grid (fine_smooth_sigma_deg).
   - Compute FI with finite-difference derivative and a Poisson-like denominator with additive floor:
       Var[r] = fano * max(r,0) + (rate_floor_abs + rate_floor_frac * peak_unit)
   - Sum across units. Optionally normalize curve by its max.

2) noise_model="const"  (spline derivative + constant noise variance)
   - Periodic cubic spline per unit, compute derivative from spline directly,
     FI = sum(dr^2)/noise_var (and/or with per-unit denom per script).

Inputs
------
Same CSV formats as your widths/RDM scripts:
- Model long-form: NeuronID, Azimuth, Elevation, Response
- all_neurons_mstd.csv style: neuron_id, azimuth, elevation, spike_rate, stim_label
  (defaults to stim_label=="VISUAL"; override with --stim-label ANY)

CLI uses repeated:
  --data "NAME" /path/to/file.csv

Outputs
-------
outdir/fi_curves.png                 (all datasets overlayed; one panel per elevation)
outdir/fi_curves__ELeqXX.png         (one per elevation)
outdir/fi_summary.csv                (per dataset × elevation: correlations vs reference, etc.)
outdir/fi_curves__ELeqXX.npz         (saved arrays: az, FI per dataset)

Example
-------
python fi_only_from_csv.py \
  --data "Real MSTd" all_neurons_mstd.csv \
  --data "Norm model" norm_activity_macaque.csv \
  --outdir fi_out \
  --fi-elevations -45 0 45 \
  --fi-noise-model poisson \
  --fi-fine-deg 1 \
  --fi-fine-smooth-sigma-deg 4 \
  --normalize-fi-curve
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, interp1d
from scipy.ndimage import gaussian_filter1d
from scipy.stats import spearmanr, pearsonr


# -----------------------------------------------------------------------------
# Reading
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

    df = df.rename(columns={
        "neuron_id": "NeuronID",
        "azimuth": "Azimuth",
        "elevation": "Elevation",
        "spike_rate": "Response",
    })
    for c in ["Azimuth", "Elevation", "Response"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["NeuronID", "Azimuth", "Elevation", "Response"])
    return df.groupby(["NeuronID", "Azimuth", "Elevation"], as_index=False)["Response"].mean()


def load_any_csv(path: Path, stim_label: Optional[str] = "VISUAL") -> pd.DataFrame:
    return load_all_neurons_csv(path, stim_label=stim_label) if is_all_neurons_csv(path) else load_model_csv(path)


def df_to_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List]:
    unit_ids = sorted(df["NeuronID"].unique())
    pivot = df.pivot_table(index=["Elevation", "Azimuth"], columns="NeuronID", values="Response", aggfunc="mean")
    pivot = pivot.reindex(columns=unit_ids).sort_index(level=["Elevation", "Azimuth"])
    elev = pivot.index.get_level_values("Elevation").to_numpy(float)
    az = pivot.index.get_level_values("Azimuth").to_numpy(float)
    stim = np.column_stack([az, elev])
    X = pivot.to_numpy(float)
    return stim, X, unit_ids


def zscore_units_across_stimuli(X: np.ndarray) -> np.ndarray:
    mu = np.nanmean(X, axis=0, keepdims=True)
    sd = np.nanstd(X, axis=0, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd



# -----------------------------------------------------------------------------
# Strict REAL neuron filtering (matches make_fig2_v3 logic)
# -----------------------------------------------------------------------------

def robust_outlier_keep(peaks: np.ndarray, k: float) -> np.ndarray:
    peaks = np.asarray(peaks, float)
    med = np.nanmedian(peaks)
    mad = np.nanmedian(np.abs(peaks - med)) + 1e-12
    thresh = med + float(k) * 1.4826 * mad
    return np.isfinite(peaks) & (peaks <= thresh)


def strict_real_filter_df(
    df_long: pd.DataFrame,
    *,
    elevations: List[float],
    azimuths: np.ndarray,
    outlier_mad_k: float = 6.0,
) -> pd.DataFrame:
    """
    Replicate the "strict grid + common neurons + MAD outlier union" filtering used for REAL MSTd in
    the make_fig2_v3-style scripts:

      - Restrict to specified elevations and azimuths
      - For each elevation: keep only neurons with complete azimuth coverage (no missing az)
      - Intersect neuron IDs across elevations
      - Remove outliers by peak firing rate (MAD threshold) per elevation, union removed across elevations

    Returns a filtered long-form df with the same columns as input.
    """
    df = df_long.copy()
    df = df[df["Elevation"].isin(list(elevations))].copy()
    df = df[df["Azimuth"].isin(list(azimuths))].copy()

    # per elevation pivot to neuron x az
    piv = {}
    idx_sets = []
    for el in elevations:
        M = df[df["Elevation"] == float(el)].pivot_table(
            index="NeuronID", columns="Azimuth", values="Response", aggfunc="mean"
        ).reindex(columns=azimuths)
        M = M.dropna(axis=0, how="any")
        piv[float(el)] = M
        idx_sets.append(set(M.index.values))

    common_ids = set.intersection(*idx_sets) if idx_sets else set()
    if len(common_ids) == 0:
        # If nothing survives, return empty but well-formed df
        return df.iloc[0:0].copy()

    common_ids = np.array(sorted(list(common_ids)))
    keep_global = np.ones(common_ids.shape[0], dtype=bool)

    for el in elevations:
        M = piv[float(el)].loc[common_ids].values.astype(float)
        peaks = np.nanmax(M, axis=1)
        keep_el = robust_outlier_keep(peaks, k=float(outlier_mad_k))
        keep_global &= keep_el

    kept_ids = set(common_ids[keep_global].tolist())
    df = df[df["NeuronID"].isin(kept_ids)].copy()
    return df


# -----------------------------------------------------------------------------
# FI: Figure-2-style dense additive-floor (poisson-like)
# -----------------------------------------------------------------------------

def periodic_spline_dense(az_deg: np.ndarray, y: np.ndarray, az_dense: np.ndarray) -> np.ndarray:
    az_deg = np.asarray(az_deg, float) % 360.0
    order = np.argsort(az_deg)
    x = az_deg[order]
    yy = np.asarray(y, float)[order]
    x_ext = np.r_[x, 360.0]
    y_ext = np.r_[yy, yy[0]]
    cs = CubicSpline(x_ext, y_ext, bc_type="periodic")
    return cs(az_dense)


def circular_derivative(y: np.ndarray, step_deg: float) -> np.ndarray:
    y = np.asarray(y, float)
    return (np.roll(y, -1) - np.roll(y, 1)) / (2.0 * step_deg)


def compute_population_fi_from_dense(M_dense: np.ndarray, *, fano: float, floor_abs: float, floor_frac: float, step_deg: float) -> np.ndarray:
    """M_dense: (units x az_dense). Returns FI(az_dense)."""
    M_dense = np.asarray(M_dense, float)
    peaks = np.max(M_dense, axis=1, keepdims=True)
    floor = float(floor_abs) + float(floor_frac) * peaks
    var = float(fano) * np.maximum(M_dense, 0.0) + floor
    dr = np.stack([circular_derivative(M_dense[i], step_deg=step_deg) for i in range(M_dense.shape[0])], axis=0)
    return np.sum((dr ** 2) / np.maximum(var, 1e-12), axis=0)


def compute_fi_profile_dense_additive(
    stim: np.ndarray,
    X: np.ndarray,
    *,
    target_el: float,
    fine_deg: float,
    fine_smooth_sigma_deg: float,
    fano: float,
    rate_floor_abs: float,
    rate_floor_frac: float,
    normalize_curve: bool,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Returns (az_dense, FI, el_used)."""
    stim = np.asarray(stim, float)
    X = np.asarray(X, float)

    els = np.unique(stim[:, 1])
    el_pick = float(els[int(np.argmin(np.abs(els - float(target_el))))])
    mask = np.isclose(stim[:, 1], el_pick)
    stim_el = stim[mask]
    X_el = X[mask]  # [S_el, N]

    az = (stim_el[:, 0] % 360.0)
    az_u = np.unique(az); az_u.sort()

    N = X_el.shape[1]
    ring = np.zeros((N, az_u.size), float)
    for j, a in enumerate(az_u):
        rows = X_el[np.isclose(az, a)]
        if rows.ndim == 1:
            rows = rows[None, :]
        ring[:, j] = np.nanmean(rows, axis=0)

    az_dense = np.arange(0.0, 360.0, float(fine_deg))
    dense_curves = []
    for i in range(N):
        yd = periodic_spline_dense(az_u, ring[i, :], az_dense)
        yd = np.maximum(yd, 0.0)
        if fine_smooth_sigma_deg and float(fine_smooth_sigma_deg) > 0:
            yd = gaussian_filter1d(yd, sigma=float(fine_smooth_sigma_deg)/float(fine_deg), mode="wrap")
        dense_curves.append(yd)
    dense_curves = np.stack(dense_curves, axis=0)  # [N, A_dense]

    fi = compute_population_fi_from_dense(
        dense_curves,
        fano=float(fano),
        floor_abs=float(rate_floor_abs),
        floor_frac=float(rate_floor_frac),
        step_deg=float(fine_deg),
    )

    if normalize_curve:
        mx = float(np.nanmax(fi)) if np.isfinite(fi).any() else 1.0
        if mx > 0:
            fi = fi / mx
    return az_dense, fi, el_pick


# -----------------------------------------------------------------------------
# FI: Spline derivative + noise models ("const" / "poisson" denom form)
# -----------------------------------------------------------------------------

def compute_fisher_information_at_elevation(
    stim: np.ndarray,
    X: np.ndarray,
    *,
    elevation: float,
    noise_model: str,
    noise_var: float,
    fano: float,
    fine_deg: float,
    coarse_smooth_sigma_samples: float,
    fine_smooth_sigma_deg: float,
    dr_smooth_sigma_deg: Optional[float],
    profile_smooth_sigma_deg: float,
    rate_floor_frac: float,
    rate_floor_abs: float,
    rectify: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns (az_hi, FI)."""
    stim = np.asarray(stim, float)
    X = np.asarray(X, float)

    mask = np.abs(stim[:, 1] - float(elevation)) < 1e-3
    azimuths_data = stim[mask, 0].astype(float)
    responses_data = X[mask, :].astype(float)
    if azimuths_data.size == 0:
        raise ValueError(f"No stimuli found at elevation={elevation:g}°")

    order = np.argsort(azimuths_data)
    azimuths_data = azimuths_data[order]
    responses_data = responses_data[order, :]

    az_hi = np.arange(0.0, 360.0, float(fine_deg))
    n_units = responses_data.shape[1]
    R = np.zeros((az_hi.size, n_units), float)
    dR = np.zeros((az_hi.size, n_units), float)

    az_base = np.asarray(azimuths_data, float)
    if az_base[0] != 0.0:
        az_base = (az_base - az_base[0]) % 360.0
        order2 = np.argsort(az_base)
        az_base = az_base[order2]
        responses_data = responses_data[order2, :]

    for i in range(n_units):
        y = responses_data[:, i].astype(float)
        if not np.all(np.isfinite(y)):
            continue

        if coarse_smooth_sigma_samples and coarse_smooth_sigma_samples > 0:
            y = gaussian_filter1d(y, sigma=coarse_smooth_sigma_samples, mode="wrap")

        if az_base[-1] < 360.0 - 1e-6:
            az_fit = np.concatenate([az_base, [360.0]])
            y_fit = np.concatenate([y, [y[0]]])
        else:
            az_fit, y_fit = az_base, y

        try:
            cs = CubicSpline(az_fit, y_fit, bc_type="periodic")
            r = cs(az_hi)
            dr = cs(az_hi, 1)
        except Exception:
            az_wrapped = np.concatenate([az_fit - 360, az_fit, az_fit + 360])
            y_wrapped = np.concatenate([y_fit, y_fit, y_fit])
            f = interp1d(az_wrapped, y_wrapped, kind="cubic", bounds_error=False, fill_value="extrapolate")
            r = f(az_hi)
            dr = np.gradient(r, az_hi)

        if fine_smooth_sigma_deg and fine_smooth_sigma_deg > 0:
            r = gaussian_filter1d(r, sigma=float(fine_smooth_sigma_deg)/float(fine_deg), mode="wrap")

        if dr_smooth_sigma_deg is None:
            dr_smooth_sigma_deg = fine_smooth_sigma_deg
        if dr_smooth_sigma_deg and dr_smooth_sigma_deg > 0:
            dr = gaussian_filter1d(dr, sigma=float(dr_smooth_sigma_deg)/float(fine_deg), mode="wrap")

        if rectify:
            r = np.maximum(r, 0.0)

        R[:, i] = r
        dR[:, i] = dr

    if noise_model == "poisson":
        peaks = np.nanmax(R, axis=0)
        peaks = np.where(np.isfinite(peaks), peaks, 0.0)
        floors = np.maximum(float(rate_floor_abs), float(rate_floor_frac) * peaks)
        denom = float(fano) * np.maximum(R, floors[None, :])
        FI = np.nansum((dR ** 2) / np.maximum(denom, 1e-12), axis=1)
    elif noise_model == "const":
        FI = np.nansum(dR ** 2, axis=1) / float(noise_var)
    else:
        raise ValueError(f"Unknown noise_model={noise_model!r}")

    if profile_smooth_sigma_deg and profile_smooth_sigma_deg > 0:
        FI = gaussian_filter1d(FI, sigma=float(profile_smooth_sigma_deg)/float(fine_deg), mode="wrap")

    return az_hi, FI


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------

def plot_by_dataset(out_png: Path, out_svg: Path, dataset_name: str, elevs: List[float], az_by_el: Dict[float, np.ndarray],
                    fi_by_el: Dict[float, np.ndarray], *, normalize_across_elevs: bool = True):
    """
    One panel per dataset: plot FI curves for multiple elevations on the same axes.
    If normalize_across_elevs=True, all elevations are normalized by a SINGLE max across elevations
    (for that dataset).
    """
    fig = plt.figure(figsize=(7.2, 5.2))
    ax = fig.add_subplot(1,1,1)

    # normalize across elevations (single max)
    scale = 1.0
    if normalize_across_elevs:
        mx = 0.0
        for el in elevs:
            fi = fi_by_el.get(el)
            if fi is None: 
                continue
            m = float(np.nanmax(fi)) if np.isfinite(fi).any() else 0.0
            mx = max(mx, m)
        scale = mx if mx > 0 else 1.0

    for el in elevs:
        az = az_by_el[el]
        fi = fi_by_el.get(el)
        if fi is None:
            continue
        ax.plot(az, fi/scale, linewidth=2.4, alpha=0.85, label=f"el={el:g}°")

    ax.set_title(f"{dataset_name} • Fisher information by elevation", fontweight="bold")
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("FI (normalized across elevations)" if normalize_across_elevs else "FI")
    ax.set_xlim(0, 360)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=10, framealpha=0.9, loc="upper right")

    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    fig.savefig(out_svg, dpi=250, bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# CLI + main
# -----------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", action="append", nargs=2, metavar=("NAME","CSV"), required=True,
                   help='Add a dataset: --data "Label" /path/to/file.csv (repeatable)')
    p.add_argument("--outdir", type=str, default="fi_out")

    p.add_argument("--stim-label", type=str, default="VISUAL",
                   help="For all_neurons format only: which stim_label to keep. Use ANY to keep all rows.")
    p.add_argument("--ref-name", type=str, default=None,
                   help='Which dataset NAME to treat as reference for correlations (default: first --data).')

    p.add_argument(
        "--fi-elevations",
        type=float,
        nargs="+",
        default=[0.0],
        help="Elevation(s) (deg) at which to compute FI. Nearest available ring is used.",
    )

    p.add_argument(
        "--strict-real-filter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If True, apply strict real-neuron filtering (complete azimuth grid + common IDs + MAD outliers) to all_neurons datasets.",
    )
    p.add_argument(
        "--strict-real-azimuths",
        type=float,
        nargs="+",
        default=[0, 45, 90, 135, 180, 225, 270, 315],
        help="Azimuth grid used for strict real filtering (deg).",
    )
    p.add_argument(
        "--strict-real-outlier-mad-k",
        type=float,
        default=6.0,
        help="MAD outlier threshold multiplier for strict real filtering.",
    )

    p.add_argument("--zscore-fi", action=argparse.BooleanOptionalAction, default=False,
                   help="Z-score per unit before FI computation (default False). If enabled, recommend noise_model='const' and rectify=False.")

    p.add_argument("--fi-noise-model", type=str, default="poisson", choices=["poisson","const"],
                   help="FI noise model. 'poisson' uses dense additive-floor method; 'const' uses spline-derivative method with constant noise variance.")
    p.add_argument("--noise-var", type=float, default=1.0, help="Noise variance for fi-noise-model=const.")
    p.add_argument("--fi-fano", type=float, default=1.0, help="Fano factor for Poisson-like FI.")
    p.add_argument("--fi-rate-floor-frac", type=float, default=0.02)
    p.add_argument("--fi-rate-floor-abs", type=float, default=1e-9)

    p.add_argument("--fi-fine-deg", type=float, default=1.0, help="Fine azimuth grid step (deg).")
    p.add_argument("--fi-coarse-smooth-sigma-samples", type=float, default=0.1,
                   help="Coarse (sample-index) smoothing before spline (const method only).")
    p.add_argument("--fi-fine-smooth-sigma-deg", type=float, default=4.0,
                   help="Fine-grid smoothing sigma in degrees (poisson dense method uses this; const uses it on r).")
    p.add_argument("--fi-dr-smooth-sigma-deg", type=float, default=0.5,
                   help="Extra smoothing on derivative (const method only).")
    p.add_argument("--fi-profile-smooth-sigma-deg", type=float, default=0.5,
                   help="Smoothing on FI curve (const method only).")
    p.add_argument("--fi-rectify", action=argparse.BooleanOptionalAction, default=True,
                   help="Rectify interpolated rates to >=0 before FI. If you z-score, set --no-fi-rectify.")

    p.add_argument("--normalize-fi-curve", action=argparse.BooleanOptionalAction, default=True,
                   help="Normalize each FI curve by its max for plotting/comparisons.")

    return p.parse_args()


def main():
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    stim_label = None if str(args.stim_label).upper() == "ANY" else str(args.stim_label)
    elevs_req = [float(e) for e in args.fi_elevations]
    ref_name = args.ref_name or args.data[0][0]

    # Load datasets
    datasets = []
    for name, csv_path in args.data:
        df = load_any_csv(Path(csv_path), stim_label=stim_label)
        stim, X, unit_ids = df_to_matrix(df)
        if bool(args.zscore_fi):
            X = zscore_units_across_stimuli(X)
        datasets.append((name, Path(csv_path), stim, X))

    # For each elevation compute FI curves (store by dataset so we can plot per dataset)
    az_by_el: Dict[float, np.ndarray] = {}
    # fi_by_el_dataset[dataset][elevation] = fi
    fi_by_dataset: Dict[str, Dict[float, np.ndarray]] = {name: {} for name,_,_,_ in datasets}
    summary_rows = []

    # Precompute: for each dataset, optionally strict-filter if all_neurons type
    # We re-load as long-form for strict filtering to ensure we filter neurons BEFORE pivoting.
    filtered_cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}  # name -> (stim, X)

    strict_az = np.array([float(a) for a in args.strict_real_azimuths], dtype=float)
    for name, csv_path in [(n, p) for n,p,_,_ in datasets]:
        df_long = load_any_csv(Path(csv_path), stim_label=stim_label)
        if bool(args.strict_real_filter) and is_all_neurons_csv(Path(csv_path)):
            df_long = strict_real_filter_df(
                df_long,
                elevations=elevs_req,
                azimuths=strict_az,
                outlier_mad_k=float(args.strict_real_outlier_mad_k),
            )
        stim, X, _ = df_to_matrix(df_long)
        if bool(args.zscore_fi):
            X = zscore_units_across_stimuli(X)
        filtered_cache[name] = (stim, X)

    for el in elevs_req:
        az_ref = None
        for name, _, _, _ in datasets:
            stim, X = filtered_cache[name]
            if args.fi_noise_model == "poisson":
                az, fi, el_used = compute_fi_profile_dense_additive(
                    stim, X,
                    target_el=el,
                    fine_deg=float(args.fi_fine_deg),
                    fine_smooth_sigma_deg=float(args.fi_fine_smooth_sigma_deg),
                    fano=float(args.fi_fano),
                    rate_floor_abs=float(args.fi_rate_floor_abs),
                    rate_floor_frac=float(args.fi_rate_floor_frac),
                    normalize_curve=False,  # we'll normalize across elevations later
                )
            else:
                az, fi = compute_fisher_information_at_elevation(
                    stim, X,
                    elevation=el,
                    noise_model=str(args.fi_noise_model),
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

            # align az grids
            if az_ref is None:
                az_ref = az
            else:
                if az.shape != az_ref.shape or np.max(np.abs(az - az_ref)) > 1e-6:
                    fi = np.interp(az_ref, az, fi)
                    az = az_ref

            fi_by_dataset[name][el] = fi

        az_by_el[el] = az_ref

    # Normalize FI across elevations for each dataset and write plots
    # Also write per-elevation .npz files as before, but now post-normalization per dataset.
    summary_rows = []
    for name in fi_by_dataset:
        # compute shared max across elevations
        mx = 0.0
        for el in elevs_req:
            fi = fi_by_dataset[name].get(el)
            if fi is None:
                continue
            m = float(np.nanmax(fi)) if np.isfinite(fi).any() else 0.0
            mx = max(mx, m)
        scale = mx if mx > 0 else 1.0

        # save plot
        plot_by_dataset(
            outdir / f"{_sanitize_name(name)}__fi_by_elevation.png",
            outdir / f"{_sanitize_name(name)}__fi_by_elevation.svg",
            dataset_name=name,
            elevs=elevs_req,
            az_by_el=az_by_el,
            fi_by_el={el: fi_by_dataset[name][el] for el in elevs_req if el in fi_by_dataset[name]},
            normalize_across_elevs=True,
        )

        # save arrays (normalized across elevations)
        for el in elevs_req:
            fi = fi_by_dataset[name].get(el)
            if fi is None:
                continue
            fi_by_dataset[name][el] = fi / scale

        # summary rows: correlations vs reference (after normalization across elevations)
    ref_name = ref_name
    for el in elevs_req:
        ref_fi = fi_by_dataset.get(ref_name, {}).get(el)
        for name in fi_by_dataset:
            fi = fi_by_dataset[name].get(el)
            if fi is None or ref_fi is None:
                rho = r = rmse = np.nan
            elif name == ref_name:
                rho = r = rmse = np.nan
            else:
                ok = np.isfinite(fi) & np.isfinite(ref_fi)
                if ok.sum() < 10:
                    rho = r = rmse = np.nan
                else:
                    rho = float(spearmanr(ref_fi[ok], fi[ok]).correlation)
                    r = float(pearsonr(ref_fi[ok], fi[ok])[0])
                    rmse = float(np.sqrt(np.mean((ref_fi[ok] - fi[ok])**2)))
            summary_rows.append({
                "elevation_req": el,
                "ref_name": ref_name,
                "dataset": name,
                "noise_model": args.fi_noise_model,
                "zscore_fi": bool(args.zscore_fi),
                "normalize_across_elevs": True,
                "strict_real_filter": bool(args.strict_real_filter),
                "strict_real_outlier_mad_k": float(args.strict_real_outlier_mad_k),
                "spearman_vs_ref": rho,
                "pearson_vs_ref": r,
                "rmse_vs_ref": rmse,
            })

    # Save a combined NPZ per elevation containing all datasets (normalized across elevations per dataset)
    for el in elevs_req:
        az = az_by_el[el]
        payload = {"az": az}
        for name in fi_by_dataset:
            if el in fi_by_dataset[name]:
                payload[name] = fi_by_dataset[name][el]
        np.savez_compressed(outdir / f"fi_curves__ELeq{int(round(el))}.npz", **payload)
    pd.DataFrame(summary_rows).to_csv(outdir / "fi_summary.csv", index=False)
    print(f"[OK] Wrote FI figures + summary to {outdir}")


if __name__ == "__main__":
    main()


"""
python fi_only_from_csv_strictreal_datasetpanels.py ^
  --data "Real MSTd" all_neurons_mstd.csv ^
  --data "Norm Uniform Flow" norm_activity_flow.csv ^
  --data "Unnorm Uniform Flow" unnorm_activity_flow.csv ^
  --data "Macaque Flow" norm_activity_macaque.csv ^
  --data "Noise Flow" norm_activity_noise.csv ^
  --outdir fi_out ^
  --fi-elevations -45 0 45 ^
  --fi-noise-model const ^
  --fi-fine-deg 1 ^
  --fi-fine-smooth-sigma-deg 4 ^
  --normalize-fi-curve
"""