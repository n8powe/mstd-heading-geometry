#!/usr/bin/env python3
"""Follow-up publication figures for RDM grid, population activity, and skewness.

Outputs:
  1. RDMs on the native MSTd stimulus grid for optic flow, MT, principal MSTd
     model variants, and recorded MSTd neurons.
  2. Population activity prediction: lateral headings versus forward/backward.
  3. Tuning-curve skewness/non-Gaussianity analysis for model and MSTd neurons.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu, wilcoxon
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
CMAP_RDM = "viridis"
COLORS = {
    "Optic flow": "#595959",
    "MT": "#4C78A8",
    "Uniform-L2": "#1B9E77",
    "MSTd neurons": "#D95F02",
    "Uniform": "#7570B3",
    "Macaque": "#E7298A",
    "Noise": "#666666",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 12.5,
        "axes.titlesize": 14.5,
        "axes.labelsize": 13.5,
        "axes.linewidth": 2.0,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 11.5,
        "lines.linewidth": 3.0,
        "xtick.major.width": 1.8,
        "ytick.major.width": 1.8,
        "xtick.major.size": 6,
        "ytick.major.size": 6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax: plt.Axes, *, grid: bool = True) -> None:
    ax.tick_params(width=1.8, length=6, pad=3)
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)
    if grid:
        ax.grid(True, color="0.90", lw=0.9, zorder=0)


def clean_axis(ax: plt.Axes, *, grid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    style_axis(ax, grid=grid)


def panel_label(ax: plt.Axes, label: str, x: float = -0.14, y: float = 1.10) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=16, fontweight="bold", color="0.12")


def save_all(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.12)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.12)
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def load_npz(path: Path) -> Dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def cosine_rdm(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    return squareform(pdist(Xn, metric="cosine"))


def match_full_grid_rows(
    X: np.ndarray,
    az_vals: np.ndarray,
    el_vals: np.ndarray,
    stim_az: np.ndarray,
    stim_el: np.ndarray,
) -> np.ndarray:
    X = np.asarray(X, float).reshape(len(el_vals), len(az_vals), -1)
    rows = []
    for az, el in zip(stim_az, stim_el):
        ai = int(np.argmin(np.abs(((az_vals - float(az) + 180.0) % 360.0) - 180.0)))
        ei = int(np.argmin(np.abs(el_vals - float(el))))
        rows.append(X[ei, ai])
    return np.vstack(rows)


def rdm_block_ticks(stim_el: np.ndarray) -> Tuple[List[float], List[str]]:
    stim_el = np.asarray(stim_el, float)
    ticks = []
    labels = []
    for el in np.unique(stim_el):
        if np.isclose(abs(el), 90.0):
            continue
        idx = np.where(np.isclose(stim_el, el))[0]
        ticks.append(float(np.mean(idx)))
        labels.append(f"{el:+.0f}" if el != 0 else "0")
    return ticks, labels


def make_rdm_grid_figure(outdir: Path) -> pd.DataFrame:
    flow_grid = load_npz(outdir / "fullspace_rdm_downsampled__Optic_flow.npz")
    flow_full = load_npz(outdir / "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz")
    mt_full = load_npz(outdir / "flow_mt_fullspace_rdm_fisher_no_mds__MT.npz")
    model_l2 = load_npz(outdir / "fullspace_rdm_downsampled__Model_MSTd_Uniform-L2.npz")
    model_uniform = load_npz(outdir / "fullspace_rdm_downsampled__Model_MSTd_Uniform.npz")
    model_macaque = load_npz(outdir / "fullspace_rdm_downsampled__Model_MSTd_Macaque_Sampled_Flow.npz")
    real = load_npz(outdir / "fullspace_rdm_downsampled__Real_MSTd.npz")

    stim_az = flow_grid["stim_az"]
    stim_el = flow_grid["stim_el"]
    flow_X = match_full_grid_rows(flow_full["X"], flow_full["az_vals"], flow_full["el_vals"], stim_az, stim_el)
    mt_X = match_full_grid_rows(mt_full["X"], mt_full["az_vals"], mt_full["el_vals"], stim_az, stim_el)
    flow_D = cosine_rdm(flow_X)
    mt_D = cosine_rdm(mt_X)
    rdms = {
        "Optic flow": flow_D,
        "MT": mt_D,
        "MSTd neurons": np.asarray(real["RDM"], float),
        "Uniform": np.asarray(model_uniform["RDM"], float),
        "Macaque": np.asarray(model_macaque["RDM"], float),
        "Uniform-L2": np.asarray(model_l2["RDM"], float),
    }

    fig, axes = plt.subplots(2, 3, figsize=(10.9, 7.1), constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=0.035, h_pad=0.045, wspace=0.035, hspace=0.06)
    ticks, ticklabels = rdm_block_ticks(stim_el)
    rows = []
    for i, (ax, (label, D)) in enumerate(zip(axes.ravel(), rdms.items())):
        row, col = divmod(i, 3)
        vmax = float(np.nanmax(D)) if np.isfinite(D).any() else 1.0
        im = ax.imshow(
            D,
            origin="lower",
            cmap=CMAP_RDM,
            interpolation="nearest",
            vmin=0,
            vmax=vmax,
        )
        ax.set_title(label, pad=5)
        ax.set_xticks(ticks, ticklabels if row == 1 else [], rotation=0)
        ax.set_yticks(ticks, ticklabels if col == 0 else [])
        ax.set_xlabel("MSTd grid" if row == 1 else "")
        if col == 0:
            ax.set_ylabel("MSTd grid")
        else:
            ax.set_ylabel("")
        style_axis(ax, grid=False)
        ax.tick_params(labelsize=10.5, width=1.7, length=5, pad=2)
        cax = inset_axes(ax, width="30%", height="4.5%", loc="lower right", borderpad=0.85)
        cax.set_facecolor((1, 1, 1, 0.74))
        cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, vmax])
        cb.ax.set_xticklabels(["0", f"{vmax:.2g}"])
        cb.ax.tick_params(width=1.2, length=3, labelsize=8.5, pad=1)
        cb.outline.set_linewidth(1.0)
        rows.append({"representation": label, "rdm_max": vmax, "n_stimuli": D.shape[0]})
    save_all(fig, outdir / "mstd_grid_rdm_four_representations")

    mats = {}
    for label, D in rdms.items():
        safe = label.replace(" ", "_").replace("-", "m")
        mats[f"RDM_{safe}"] = D
    np.savez_compressed(
        outdir / "mstd_grid_rdm_four_representations.npz",
        stim_az=stim_az,
        stim_el=stim_el,
        **mats,
    )
    return pd.DataFrame(rows)


def load_response_npz(outdir: Path, key: str) -> Dict[str, np.ndarray]:
    return load_npz(outdir / f"model_real_combined__{key}_fisher.npz")


def response_grid(data: Dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray(data["X"], float).reshape(len(data["el_vals"]), len(data["az_vals"]), -1)


def unit_normalize_grid(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float)
    denom = np.nanmean(R.reshape(-1, R.shape[-1]), axis=0, keepdims=True)
    denom = np.where(np.isfinite(denom) & (denom > 1e-12), denom, 1.0)
    return R / denom.reshape(1, 1, -1)


def circular_indices(az_vals: np.ndarray, targets: Sequence[float]) -> List[int]:
    out = []
    for target in targets:
        out.append(int(np.argmin(np.abs(((az_vals - float(target) + 180.0) % 360.0) - 180.0))))
    return out


def bootstrap_ci_mean(x: np.ndarray, rng: np.random.Generator, n_boot: int = 5000) -> Tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    if x.size == 1:
        return float(x[0]), float(x[0]), float(x[0])
    idx = rng.integers(0, x.size, size=(int(n_boot), x.size))
    vals = np.nanmean(x[idx], axis=1)
    return float(np.nanmean(x)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def wilcoxon_greater(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 5:
        return np.nan
    try:
        return float(wilcoxon(x[ok], y[ok], alternative="greater").pvalue)
    except ValueError:
        return np.nan


def make_population_activity_figure(outdir: Path, rng: np.random.Generator) -> pd.DataFrame:
    datasets = [
        ("Uniform-L2", "Uniform-L2", COLORS["Uniform-L2"]),
        ("Macaque", "Macaque", COLORS["Macaque"]),
        ("Uniform", "Uniform", COLORS["Uniform"]),
        ("MSTd neurons", "Real_MSTd", COLORS["MSTd neurons"]),
    ]
    loaded = [(label, load_response_npz(outdir, key), color) for label, key, color in datasets]
    fig = plt.figure(figsize=(13.2, 8.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.05, 1.05], height_ratios=[1.0, 1.0])
    rows = []

    ax = fig.add_subplot(gs[0, 0])
    first_label, first_data, _ = loaded[2]
    Rn = unit_normalize_grid(response_grid(first_data))
    pop_map = np.nanmean(Rn, axis=2)
    im = ax.imshow(pop_map, origin="lower", aspect="auto", cmap="viridis",
                   extent=[0, 360, first_data["el_vals"].min() - 22.5, first_data["el_vals"].max() + 22.5])
    ax.set_title("Uniform model activity", fontweight="bold")
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([-90, -45, 0, 45, 90])
    style_axis(ax, grid=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cb.set_label("Unit-normalized mean")
    cb.ax.tick_params(width=1.5, length=5, labelsize=10.5)
    panel_label(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    curve_cache = []
    for label, data, color in loaded:
        Rn = unit_normalize_grid(response_grid(data))
        ei = int(np.argmin(np.abs(data["el_vals"] - 0.0)))
        curve = np.nanmean(Rn[ei], axis=1)
        curve = curve / (np.nanmean(curve) + 1e-12)
        sum_curve = np.nansum(Rn[ei], axis=1)
        sum_curve = sum_curve / (np.nanmean(sum_curve) + 1e-12)
        max_curve = np.nanmax(Rn[ei], axis=1)
        max_curve = max_curve / (np.nanmean(max_curve) + 1e-12)
        curve_cache.append((label, data["az_vals"], sum_curve, max_curve, color))
        ax.plot(np.r_[data["az_vals"], 360.0], np.r_[curve, curve[0]], color=color, label=label)
        for target, tag in [(0, "lateral"), (90, "forward"), (180, "lateral"), (270, "backward")]:
            idx = circular_indices(data["az_vals"], [target])[0]
            rows.append({
                "dataset": label,
                "measure": "mean_population_curve",
                "azimuth_deg": float(data["az_vals"][idx]),
                "heading_class": tag,
                "relative_population_activity": float(curve[idx]),
            })
            rows.append({
                "dataset": label,
                "measure": "sum_population_curve",
                "azimuth_deg": float(data["az_vals"][idx]),
                "heading_class": tag,
                "relative_population_activity": float(sum_curve[idx]),
            })
            rows.append({
                "dataset": label,
                "measure": "max_population_curve",
                "azimuth_deg": float(data["az_vals"][idx]),
                "heading_class": tag,
                "relative_population_activity": float(max_curve[idx]),
            })
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel("Azimuth at 0 elevation (deg)")
    ax.set_ylabel("Mean\n(rel. mean)")
    ax.set_title("Mean activity", fontweight="bold")
    clean_axis(ax)
    handles, legend_labels = ax.get_legend_handles_labels()
    panel_label(ax, "B")

    ax = fig.add_subplot(gs[0, 2])
    for label, az_vals, sum_curve, _, color in curve_cache:
        ax.plot(np.r_[az_vals, 360.0], np.r_[sum_curve, sum_curve[0]], color=color, label=label)
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel("Azimuth at 0 elevation (deg)")
    ax.set_ylabel("Sum\n(rel. mean)")
    ax.set_title("Summed activity", fontweight="bold")
    clean_axis(ax)
    panel_label(ax, "C")

    ax = fig.add_subplot(gs[1, 1])
    for label, az_vals, _, max_curve, color in curve_cache:
        ax.plot(np.r_[az_vals, 360.0], np.r_[max_curve, max_curve[0]], color=color, label=label)
    ax.set_xlim(0, 360)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_xlabel("Azimuth at 0 elevation (deg)")
    ax.set_ylabel("Max\n(rel. mean)")
    ax.set_title("Max activity", fontweight="bold")
    clean_axis(ax)
    panel_label(ax, "D")

    ax = fig.add_subplot(gs[1, 2])
    y_max = 0.0
    x_positions = np.arange(len(loaded))
    width = 0.34
    for i, (label, data, color) in enumerate(loaded):
        Rn = unit_normalize_grid(response_grid(data))
        ei = int(np.argmin(np.abs(data["el_vals"] - 0.0)))
        lat_idx = circular_indices(data["az_vals"], [0, 180])
        fb_idx = circular_indices(data["az_vals"], [90, 270])
        lateral = np.nanmean(Rn[ei, lat_idx, :], axis=0)
        fb = np.nanmean(Rn[ei, fb_idx, :], axis=0)
        diff = lateral - fb
        m_lat, l_lat, h_lat = bootstrap_ci_mean(lateral, rng)
        m_fb, l_fb, h_fb = bootstrap_ci_mean(fb, rng)
        p = wilcoxon_greater(lateral, fb)
        ax.bar(i - width / 2, m_lat, width=width, color=color, alpha=0.85, label="Lateral" if i == 0 else None)
        ax.bar(i + width / 2, m_fb, width=width, color=color, alpha=0.35, edgecolor=color, linewidth=1.8,
               label="Forward/backward" if i == 0 else None)
        ax.errorbar([i - width / 2, i + width / 2], [m_lat, m_fb],
                    yerr=[[m_lat - l_lat, m_fb - l_fb], [h_lat - m_lat, h_fb - m_fb]],
                    fmt="none", ecolor="0.15", elinewidth=1.6, capsize=4)
        y = max(m_lat, m_fb, h_lat, h_fb) * 1.08
        y_max = max(y_max, y)
        ax.text(i, y, f"p={p:.2g}" if np.isfinite(p) else "p=n/a", ha="center", va="bottom", fontsize=9.5)
        rows.extend([
            {"dataset": label, "measure": "unit_contrast_summary", "contrast": "lateral", "mean": m_lat, "ci_low": l_lat, "ci_high": h_lat, "n_units": int(np.isfinite(lateral).sum())},
            {"dataset": label, "measure": "unit_contrast_summary", "contrast": "forward_backward", "mean": m_fb, "ci_low": l_fb, "ci_high": h_fb, "n_units": int(np.isfinite(fb).sum())},
            {"dataset": label, "measure": "unit_contrast_test", "contrast": "lateral_gt_forward_backward", "mean_difference": float(np.nanmean(diff)), "p_wilcoxon_greater": p, "n_units": int(np.isfinite(diff).sum())},
        ])
    ax.set_ylim(0, y_max * 1.18 if y_max > 0 else None)
    ax.set_xticks(x_positions, ["Uniform-\nL2", "Macaque", "Uniform", "MSTd\nneurons"])
    ax.set_ylabel("Activity\n(unit norm.)")
    ax.set_title("Per-unit contrast", fontweight="bold")
    clean_axis(ax)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    panel_label(ax, "E")

    legend_ax = fig.add_subplot(gs[1, 0])
    legend_ax.axis("off")
    legend_ax.legend(handles, legend_labels, frameon=False, loc="center", ncol=1)
    save_all(fig, outdir / "model_population_lateral_activity_prediction_with_macaque")
    return pd.DataFrame(rows)


def make_mt_activity_figure(outdir: Path) -> pd.DataFrame:
    data = load_npz(outdir / "flow_mt_fullspace_rdm_fisher_no_mds__MT.npz")
    R = response_grid(data)
    Rn = unit_normalize_grid(R)
    az_vals = np.asarray(data["az_vals"], float)
    el_vals = np.asarray(data["el_vals"], float)
    ei = int(np.argmin(np.abs(el_vals - 0.0)))

    mean_map = np.nanmean(Rn, axis=2)
    mean_curve = np.nanmean(Rn[ei], axis=1)
    max_curve = np.nanmax(Rn[ei], axis=1)
    sum_curve = np.nansum(Rn[ei], axis=1)

    fig, axes = plt.subplots(1, 4, figsize=(15.2, 3.9), constrained_layout=True)

    ax = axes[0]
    im = ax.imshow(
        mean_map,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        extent=[0, 360, el_vals.min() - 22.5, el_vals.max() + 22.5],
    )
    ax.set_title("MT model activity", fontweight="bold")
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([-90, -45, 0, 45, 90])
    style_axis(ax, grid=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.025)
    cb.set_label("Unit-normalized\nmean")
    cb.ax.tick_params(width=1.5, length=5, labelsize=10.5)
    panel_label(ax, "A")

    panels = [
        ("B", "Mean activity", "Mean activity\n(unit norm.)", mean_curve, COLORS["MT"]),
        ("C", "Max activity", "Max activity\n(unit norm.)", max_curve, "#2B6CB0"),
        ("D", "Summed activity", "Summed activity\n(unit norm.)", sum_curve, "#319795"),
    ]
    for ax, (letter, title, ylabel, curve, color) in zip(axes[1:], panels):
        ax.plot(np.r_[az_vals, 360.0], np.r_[curve, curve[0]], color=color)
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.set_xlabel("Azimuth at 0 elevation (deg)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        clean_axis(ax)
        panel_label(ax, letter)

    rows = []
    for measure, curve in [
        ("mean_population_curve", mean_curve),
        ("max_population_curve", max_curve),
        ("sum_population_curve", sum_curve),
    ]:
        for target, tag in [(0, "lateral"), (90, "forward"), (180, "lateral"), (270, "backward")]:
            idx = circular_indices(az_vals, [target])[0]
            rows.append({
                "dataset": "MT",
                "measure": measure,
                "azimuth_deg": float(az_vals[idx]),
                "heading_class": tag,
                "activity": float(curve[idx]),
            })

    np.savez_compressed(
        outdir / "mt_model_population_activity.npz",
        az_vals=az_vals,
        el_vals=el_vals,
        mean_map=mean_map,
        mean_curve=mean_curve,
        max_curve=max_curve,
        sum_curve=sum_curve,
    )
    save_all(fig, outdir / "mt_model_population_activity")
    return pd.DataFrame(rows)


def smooth_ring(y: np.ndarray, sigma_deg: float, az_step: float) -> np.ndarray:
    return gaussian_filter1d(np.asarray(y, float), sigma=float(sigma_deg) / float(az_step), mode="wrap")


def circular_distance_grid(az_vals: np.ndarray, center: float) -> np.ndarray:
    return ((np.asarray(az_vals, float) - float(center) + 180.0) % 360.0) - 180.0


def fit_symmetric_gaussian(offsets: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float, float]:
    offsets = np.asarray(offsets, float)
    y = np.asarray(y, float)
    y = y / (np.nanmax(y) + 1e-12)
    sigmas = np.linspace(12.0, 180.0, 300)
    best = None
    for sigma in sigmas:
        pred = np.exp(-0.5 * (offsets / sigma) ** 2)
        amp = float(np.dot(y, pred) / (np.dot(pred, pred) + 1e-12))
        pred = np.clip(amp, 0, None) * pred
        sse = float(np.nansum((y - pred) ** 2))
        if best is None or sse < best[0]:
            best = (sse, pred, sigma)
    assert best is not None
    sst = float(np.nansum((y - np.nanmean(y)) ** 2))
    r2 = 1.0 - best[0] / (sst + 1e-12)
    return best[1], float(best[2]), float(r2)


def tuning_shape_metrics(
    data: Dict[str, np.ndarray],
    label: str,
    smooth_sigma_deg: float,
    min_amp_frac: float,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    R = response_grid(data)
    az_vals = np.asarray(data["az_vals"], float)
    ei = int(np.argmin(np.abs(np.asarray(data["el_vals"], float) - 0.0)))
    curves = R[ei]
    az_step = float(np.median(np.diff(az_vals)))
    rows = []
    aligned_curves = []
    fits = []
    offsets_ref = None
    global_amp = np.nanmedian(np.nanmax(curves, axis=0) - np.nanmin(curves, axis=0))
    min_amp = float(min_amp_frac) * (global_amp if np.isfinite(global_amp) and global_amp > 0 else 1.0)
    for unit_idx in range(curves.shape[1]):
        y = smooth_ring(curves[:, unit_idx], smooth_sigma_deg, az_step)
        y = np.nan_to_num(y, nan=float(np.nanmin(y)) if np.isfinite(y).any() else 0.0)
        amp = float(np.nanmax(y) - np.nanmin(y))
        if amp <= min_amp:
            continue
        peak_idx = int(np.nanargmax(y))
        peak_az = float(az_vals[peak_idx])
        offsets = circular_distance_grid(az_vals, peak_az)
        order = np.argsort(offsets)
        offsets_s = offsets[order]
        yy = y[order] - float(np.nanmin(y))
        yy = np.maximum(yy, 0.0)
        if np.nansum(yy) <= 1e-12:
            continue
        weights = yy / np.nansum(yy)
        mu = float(np.nansum(weights * offsets_s))
        sd = float(np.sqrt(np.nansum(weights * (offsets_s - mu) ** 2)))
        skew = float(np.nansum(weights * ((offsets_s - mu) / (sd + 1e-12)) ** 3))
        mirror = yy[::-1]
        asym = float(np.nansum(np.abs(yy - mirror)) / (np.nansum(yy + mirror) + 1e-12))
        fit, sigma, r2 = fit_symmetric_gaussian(offsets_s, yy)
        yy_norm = yy / (np.nanmax(yy) + 1e-12)
        aligned_curves.append(yy_norm)
        fits.append(fit / (np.nanmax(fit) + 1e-12))
        offsets_ref = offsets_s
        rows.append({
            "dataset": label,
            "unit_index": unit_idx,
            "peak_azimuth_deg": peak_az,
            "weighted_skewness": skew,
            "abs_weighted_skewness": abs(skew),
            "asymmetry_index": asym,
            "gaussian_sigma_deg": sigma,
            "symmetric_gaussian_r2": r2,
            "amplitude": amp,
        })
    arrays = {
        "offsets": np.asarray(offsets_ref if offsets_ref is not None else [], float),
        "aligned_curves": np.vstack(aligned_curves) if aligned_curves else np.empty((0, 0)),
        "gaussian_fits": np.vstack(fits) if fits else np.empty((0, 0)),
    }
    return pd.DataFrame(rows), arrays


def bootstrap_ci_median(x: np.ndarray, rng: np.random.Generator, n_boot: int = 5000) -> Tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, np.nan
    idx = rng.integers(0, x.size, size=(int(n_boot), x.size))
    vals = np.nanmedian(x[idx], axis=1)
    return float(np.nanmedian(x)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def choose_example(metrics: pd.DataFrame, arrays: Dict[str, np.ndarray], quantile: float) -> Tuple[np.ndarray, np.ndarray]:
    if metrics.empty or arrays["aligned_curves"].size == 0:
        return np.array([]), np.array([])
    order = np.argsort(metrics["abs_weighted_skewness"].to_numpy())
    idx = order[int(np.clip(round(quantile * (len(order) - 1)), 0, len(order) - 1))]
    return arrays["aligned_curves"][idx], arrays["gaussian_fits"][idx]


def make_skewness_figure(outdir: Path, rng: np.random.Generator, smooth_sigma_deg: float) -> pd.DataFrame:
    specs = [
        ("Uniform-L2", "Uniform-L2", COLORS["Uniform-L2"]),
        ("Uniform", "Uniform", COLORS["Uniform"]),
        ("Macaque", "Macaque", COLORS["Macaque"]),
        ("Noise", "Noise", COLORS["Noise"]),
        ("MSTd neurons", "Real_MSTd", COLORS["MSTd neurons"]),
    ]
    short_labels = {
        "Uniform-L2": "U-L2",
        "Uniform": "Uniform",
        "Macaque": "Macaque",
        "Noise": "Noise",
        "MSTd neurons": "MSTd",
    }
    metric_frames = []
    arrays_by_label: Dict[str, Dict[str, np.ndarray]] = {}
    for label, key, _ in specs:
        df, arrays = tuning_shape_metrics(load_response_npz(outdir, key), label, smooth_sigma_deg, 0.02)
        metric_frames.append(df)
        arrays_by_label[label] = arrays
    metrics = pd.concat(metric_frames, ignore_index=True)
    offsets = next((arrays["offsets"] for arrays in arrays_by_label.values() if arrays["offsets"].size), np.array([]))

    fig = plt.figure(figsize=(12.8, 7.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.0, 1.0])

    ax = fig.add_subplot(gs[0, 0])
    for label, arrays, color, q in [
        ("Uniform-L2", arrays_by_label["Uniform-L2"], COLORS["Uniform-L2"], 0.90),
        ("MSTd neurons", arrays_by_label["MSTd neurons"], COLORS["MSTd neurons"], 0.90),
    ]:
        curve, fit = choose_example(metrics[metrics["dataset"] == label], arrays, q)
        if curve.size:
            ax.plot(offsets, curve, color=color, lw=3.0, label=label)
            ax.plot(offsets, fit, color=color, lw=2.0, ls=":", alpha=0.9)
    ax.set_title("Peak-aligned example curves", fontweight="bold")
    ax.set_xlabel("Offset from peak (deg)")
    ax.set_ylabel("Normalized response")
    ax.set_xlim(-180, 180)
    ax.set_xticks([-180, -90, 0, 90, 180])
    clean_axis(ax)
    ax.legend(frameon=False, loc="upper right")
    panel_label(ax, "A")

    ax = fig.add_subplot(gs[0, 1])
    bins = np.linspace(-2.5, 2.5, 31)
    for label, _, color in specs:
        vals = metrics.loc[metrics["dataset"] == label, "weighted_skewness"].to_numpy(float)
        ax.hist(vals[np.isfinite(vals)], bins=bins, density=True, histtype="step", lw=2.8, color=color, label=label)
    ax.axvline(0, color="0.25", lw=1.3, ls=":")
    ax.set_title("Signed tuning skewness", fontweight="bold")
    ax.set_xlabel("Weighted skewness")
    ax.set_ylabel("Density")
    clean_axis(ax)
    ax.legend(frameon=False, loc="upper left", fontsize=9.0)
    panel_label(ax, "B")

    ax = fig.add_subplot(gs[0, 2])
    for i, (label, _, color) in enumerate(specs):
        vals = metrics.loc[metrics["dataset"] == label, "abs_weighted_skewness"].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        x = rng.normal(i, 0.045, size=vals.size)
        if vals.size > 600:
            keep = rng.choice(vals.size, size=600, replace=False)
            x_plot, vals_plot = x[keep], vals[keep]
        else:
            x_plot, vals_plot = x, vals
        ax.scatter(x_plot, vals_plot, s=14, color=color, alpha=0.25, linewidth=0)
        med, lo, hi = bootstrap_ci_median(vals, rng)
        ax.errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt="o", color="0.05", ms=7, lw=2.0, capsize=5)
    ax.set_xticks(np.arange(len(specs)), [short_labels[label] for label, _, _ in specs], rotation=22, ha="right")
    ax.tick_params(axis="x", labelsize=10.5)
    ax.set_ylabel("|weighted skewness|")
    ax.set_title("Skewness magnitude", fontweight="bold")
    clean_axis(ax)
    panel_label(ax, "C")

    ax = fig.add_subplot(gs[1, 0])
    for i, (label, _, color) in enumerate(specs):
        vals = metrics.loc[metrics["dataset"] == label, "symmetric_gaussian_r2"].to_numpy(float)
        vals = vals[np.isfinite(vals)]
        x = rng.normal(i, 0.045, size=vals.size)
        if vals.size > 600:
            keep = rng.choice(vals.size, size=600, replace=False)
            x_plot, vals_plot = x[keep], vals[keep]
        else:
            x_plot, vals_plot = x, vals
        ax.scatter(x_plot, vals_plot, s=14, color=color, alpha=0.25, linewidth=0)
        med, lo, hi = bootstrap_ci_median(vals, rng)
        ax.errorbar(i, med, yerr=[[med - lo], [hi - med]], fmt="o", color="0.05", ms=7, lw=2.0, capsize=5)
    ax.set_xticks(np.arange(len(specs)), [short_labels[label] for label, _, _ in specs], rotation=22, ha="right")
    ax.tick_params(axis="x", labelsize=10.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Symmetric Gaussian fit", fontweight="bold")
    ax.set_ylabel(r"$R^2$")
    clean_axis(ax)
    panel_label(ax, "D")

    ax = fig.add_subplot(gs[1, 1])
    for label, _, color in specs:
        sub = metrics[metrics["dataset"] == label]
        plot_sub = sub
        if len(plot_sub) > 700:
            plot_sub = plot_sub.sample(n=700, random_state=17)
        ax.scatter(plot_sub["abs_weighted_skewness"], plot_sub["symmetric_gaussian_r2"], s=16, color=color, alpha=0.18, linewidth=0)
    ax.set_xlabel("|weighted skewness|")
    ax.set_ylabel(r"Symmetric Gaussian $R^2$")
    ax.set_title("Skewness and non-Gaussianity", fontweight="bold")
    clean_axis(ax)
    panel_label(ax, "E")

    ax = fig.add_subplot(gs[1, 2])
    ax.set_axis_off()
    summary_rows = []
    lines = []
    for label, _, _ in specs:
        sub = metrics[metrics["dataset"] == label]
        med_abs, lo_abs, hi_abs = bootstrap_ci_median(sub["abs_weighted_skewness"].to_numpy(float), rng)
        med_r2, lo_r2, hi_r2 = bootstrap_ci_median(sub["symmetric_gaussian_r2"].to_numpy(float), rng)
        lines.append(f"{short_labels[label]}: |skew| {med_abs:.2f}, R2 {med_r2:.2f}")
        summary_rows.append({"dataset": label, "metric": "abs_weighted_skewness", "median": med_abs, "ci_low": lo_abs, "ci_high": hi_abs, "n_units": len(sub)})
        summary_rows.append({"dataset": label, "metric": "symmetric_gaussian_r2", "median": med_r2, "ci_low": lo_r2, "ci_high": hi_r2, "n_units": len(sub)})
    real_vals = metrics.loc[metrics["dataset"] == "MSTd neurons", "abs_weighted_skewness"].dropna()
    lines.append("")
    lines.append("vs MSTd |skew| p:")
    test_rows = []
    for label, _, _ in specs:
        if label == "MSTd neurons":
            continue
        vals = metrics.loc[metrics["dataset"] == label, "abs_weighted_skewness"].dropna()
        if len(vals) and len(real_vals):
            u = mannwhitneyu(vals, real_vals, alternative="two-sided")
            p_val = float(u.pvalue)
            lines.append(f"{short_labels[label]}: {p_val:.2g}")
        else:
            p_val = np.nan
        test_rows.append({
            "dataset": f"{label}_vs_MSTd",
            "metric": "abs_weighted_skewness_mannwhitney",
            "median": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "n_units": int(len(vals) + len(real_vals)),
            "p_value": p_val,
        })
    ax.text(0.02, 0.98, "\n".join(lines), ha="left", va="top", fontsize=11.0, linespacing=1.45)
    panel_label(ax, "F", x=-0.04, y=1.05)

    save_all(fig, outdir / "mstd_tuning_skewness_analysis")
    metrics.to_csv(outdir / "mstd_tuning_skewness_unit_metrics.csv", index=False)
    summary = pd.DataFrame(summary_rows)
    summary["p_value"] = np.nan
    summary = pd.concat([summary, pd.DataFrame(test_rows)], ignore_index=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=Path, default=PUB)
    p.add_argument("--seed", type=int, default=9917)
    p.add_argument("--skew-smooth-sigma-deg", type=float, default=7.5)
    args = p.parse_args()
    setup_style()
    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(int(args.seed))

    rdm_summary = make_rdm_grid_figure(args.outdir)
    activity_summary = make_population_activity_figure(args.outdir, rng)
    mt_activity_summary = make_mt_activity_figure(args.outdir)
    skew_summary = make_skewness_figure(args.outdir, rng, float(args.skew_smooth_sigma_deg))

    rdm_summary.to_csv(args.outdir / "mstd_grid_rdm_four_representations_summary.csv", index=False)
    activity_summary.to_csv(args.outdir / "model_population_lateral_activity_prediction_with_macaque_summary.csv", index=False)
    mt_activity_summary.to_csv(args.outdir / "mt_model_population_activity_summary.csv", index=False)
    skew_summary.to_csv(args.outdir / "mstd_tuning_skewness_summary.csv", index=False)
    manifest = {
        "script": str(Path(__file__).resolve()),
        "outputs": [
            "mstd_grid_rdm_four_representations",
            "model_population_lateral_activity_prediction_with_macaque",
            "mt_model_population_activity",
            "mstd_tuning_skewness_analysis",
        ],
        "inputs": [
            "flow_mt_fullspace_rdm_fisher_no_mds__MT.npz",
            "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz",
            "fullspace_rdm_downsampled__Optic_flow.npz",
            "fullspace_rdm_downsampled__Model_MSTd_Uniform-L2.npz",
            "fullspace_rdm_downsampled__Model_MSTd_Uniform.npz",
            "fullspace_rdm_downsampled__Model_MSTd_Macaque_Sampled_Flow.npz",
            "fullspace_rdm_downsampled__Real_MSTd.npz",
            "model_real_combined__Uniform-L2_fisher.npz",
            "model_real_combined__Uniform_fisher.npz",
            "model_real_combined__Macaque_fisher.npz",
            "model_real_combined__Noise_fisher.npz",
            "model_real_combined__Real_MSTd_fisher.npz",
        ],
        "skew_smooth_sigma_deg": float(args.skew_smooth_sigma_deg),
    }
    (args.outdir / "rdm_activity_skewness_followup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[done] wrote follow-up figures to {args.outdir.resolve()}")


if __name__ == "__main__":
    main()
