#!/usr/bin/env python3
"""Receptive-field visualizations from actual MST model W matrices.

This script uses the canonical Beyeler MT model and MST-layer basis/readout
weights W, where each MST unit is a row over the flattened MT representation
``15 x 15 x 8 directions x 5 speeds``.

It deliberately avoids substituting the older response-only marginal fit when
W is unavailable. If the exact W files for a publication model were not copied
into this project, pass them explicitly with ``--model LABEL:PATH`` or regenerate
a clearly labeled basis with ``--refit-missing``.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
SCRIPT_DIR = ROOT / "common_run_scripts"
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
PIPELINE_DIRS = [
    SCRIPT_DIR,
    ROOT / "PaperFigures2" / "All_Figures_Updated",
    ROOT / "Finalized_paper_figures_scripts",
]

TARGETS = [
    ("Right", 0.0, 0.0),
    ("Forward", 90.0, 0.0),
    ("Left", 180.0, 0.0),
    ("Backward", 270.0, 0.0),
]
DEFAULT_MODEL_SEARCH = {
    "Uniform-L2": [
        "flow_W_all_nmf_runs.npy",
        "norm_flow_W_all_nmf_runs.npy",
        "uniform_l2_W_all_nmf_runs.npy",
        "Uniform-L2_W_all_nmf_runs.npy",
    ],
    "Macaque": [
        "macaque_W_all_nmf_runs.npy",
        "macaque_stats_W_all_nmf_runs.npy",
        "real_W_all_nmf_runs.npy",
        "NormMacaque_W_all_nmf_runs.npy",
    ],
}


@dataclass
class ModelSpec:
    label: str
    w_path: Optional[Path]
    refit_kind: Optional[str] = None


def import_pipeline():
    for d in PIPELINE_DIRS:
        if d.exists():
            sys.path.insert(0, str(d))
    try:
        import mst_pipeline_beyeler_norm as pipe
        return pipe
    except Exception as exc:
        raise RuntimeError(
            "Could not import mst_pipeline_beyeler_norm.py from the original script folders."
        ) from exc


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 13.5,
        "axes.titlesize": 14.5,
        "axes.labelsize": 13.5,
        "axes.linewidth": 2.0,
        "xtick.labelsize": 11.5,
        "ytick.labelsize": 11.5,
        "xtick.major.width": 1.9,
        "ytick.major.width": 1.9,
        "xtick.major.size": 6.0,
        "ytick.major.size": 6.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax: plt.Axes, *, grid: bool = False) -> None:
    ax.tick_params(width=1.9, length=6.0, pad=3)
    for spine in ax.spines.values():
        spine.set_linewidth(2.0)
    if grid:
        ax.grid(True, color="0.88", lw=0.9, zorder=0)


def panel_label(ax: plt.Axes, label: str, x: float = -0.12, y: float = 1.10) -> None:
    ax.text(
        x, y, label, transform=ax.transAxes, ha="left", va="top",
        fontsize=17, fontweight="bold", color="0.08"
    )


def fmt_angle(deg: float) -> str:
    val = int(np.round(float(deg))) % 360
    return str(val)


def save_all(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.10)
    fig.savefig(out_base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def find_default_w(label: str, extra_dirs: Sequence[Path]) -> Optional[Path]:
    names = DEFAULT_MODEL_SEARCH.get(label, [])
    roots = [ROOT / "weights", PUB, SCRIPT_DIR, ROOT, *extra_dirs]
    for root in roots:
        for name in names:
            p = root / name
            if p.exists():
                return p
    return None


def parse_model_spec(raw: str) -> ModelSpec:
    if ":" not in raw:
        raise ValueError("--model must be LABEL:PATH")
    label, path = raw.split(":", 1)
    return ModelSpec(label=label.strip(), w_path=Path(path).expanduser())


def load_w(path: Path) -> np.ndarray:
    W = np.load(path, allow_pickle=True)
    if isinstance(W, np.lib.npyio.NpzFile):
        keys = list(W.files)
        preferred = [k for k in keys if k.lower() in {"w_all", "w", "components", "components_"}]
        key = preferred[0] if preferred else keys[0]
        arr = np.asarray(W[key], float)
    else:
        arr = np.asarray(W, float)
    if arr.ndim != 2:
        raise ValueError(f"W must be 2D, got {arr.shape} in {path}")
    if arr.shape[1] != 15 * 15 * 8 * 5:
        raise ValueError(f"W must have 9000 MT features, got {arr.shape} in {path}")
    return arr


def safe_project(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    W = np.asarray(W, float)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        R = X @ W.T
    return np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)


def build_mt_grid(pipe, mt_model, az_vals: np.ndarray, el_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rows = []
    headings = []
    for el in el_vals:
        for az in az_vals:
            v = pipe.az_el_to_vector(float(az), float(el), magnitude=4.0)
            flow = pipe.generate_optic_flow(
                v=v,
                w=np.zeros(3),
                grid_size=(15, 15),
                focal_length=16,
                depth_planes=[2, 4, 8, 16, 32],
                add_noise=False,
            )
            mt = np.asarray(mt_model(flow), float).reshape(-1)
            rows.append(np.nan_to_num(mt, nan=0.0, posinf=0.0, neginf=0.0))
            headings.append(v)
    return np.asarray(rows, float), np.asarray(headings, float)


def refit_w(
    pipe,
    label: str,
    refit_kind: str,
    outdir: Path,
    n_train: int,
    n_components: int,
    n_runs: int,
    nmf_max_iter: int,
    seed: int,
) -> Path:
    rng_state = np.random.get_state()
    np.random.seed(seed)
    mt_model = pipe.BeyelerMTModel(num_dirs=8, speeds=[2, 4, 8, 16, 32], norm_mode="l2_global")
    if refit_kind == "uniform_l2":
        samples, headings = pipe.generate_dataset(
            mt_model, N=n_train, mode="flow", save_examples=False
        )
    elif refit_kind == "intrinsic_flow_area":
        if not hasattr(pipe, "generate_dataset") or "intrinsic_flow_area" not in (
            getattr(pipe.generate_dataset, "__doc__", "") or ""
        ):
            raise RuntimeError(
                "The imported pipeline does not expose intrinsic_flow_area sampling. "
                "Pass the exact macaque/intrinsic W file with --model Macaque:/path/to/W.npy."
            )
        samples, headings = pipe.generate_dataset(
            mt_model,
            N=n_train,
            mode="flow",
            save_examples=False,
            heading_sampling="intrinsic_flow_area",
            intrinsic_prior_npz=str(outdir / "actual_w_rf_intrinsic_prior_grid_5deg.npz"),
        )
    else:
        raise ValueError(f"Unknown refit kind: {refit_kind}")
    X_flat = samples.reshape(samples.shape[0], -1)
    W_all, _, contrib = pipe.run_nmf_analysis(
        X_flat,
        headings,
        n_components=n_components,
        n_runs=n_runs,
        compute_strict_delta=True,
        delta_on="train",
        nmf_max_iter=nmf_max_iter,
    )
    np.random.set_state(rng_state)
    out = outdir / f"{label.lower().replace(' ', '_').replace('-', 'm')}_{refit_kind}_W_all_nmf_runs.npy"
    np.save(out, W_all.astype(np.float32))
    np.save(out.with_name(out.stem + "_contrib.npy"), np.asarray(contrib, np.float32))
    return out


def heading_from_vec(v: np.ndarray) -> Tuple[float, float]:
    vn = np.asarray(v, float)
    vn = vn / (np.linalg.norm(vn) + 1e-12)
    az = float(np.degrees(np.arctan2(vn[2], vn[0])) % 360.0)
    el = float(-np.degrees(np.arcsin(vn[1])))
    return az, el


def angular_distance_deg(a_az: float, a_el: float, b_az: float, b_el: float) -> float:
    def vec(az, el):
        ar = np.deg2rad(az)
        er = np.deg2rad(el)
        return np.array([np.cos(er) * np.cos(ar), -np.sin(er), np.cos(er) * np.sin(ar)])
    c = float(np.clip(np.dot(vec(a_az, a_el), vec(b_az, b_el)), -1.0, 1.0))
    return float(np.rad2deg(np.arccos(c)))


def unit_preferences(W_all: np.ndarray, X_eval: np.ndarray, headings: np.ndarray) -> pd.DataFrame:
    R = safe_project(X_eval, W_all)
    rows = []
    for unit in range(W_all.shape[0]):
        r = np.nan_to_num(R[:, unit], nan=0.0, posinf=0.0, neginf=0.0)
        vec_sum = np.sum(r[:, None] * headings, axis=0)
        az, el = heading_from_vec(vec_sum)
        peak_idx = int(np.nanargmax(r))
        peak_az, peak_el = heading_from_vec(headings[peak_idx])
        amp = float(np.nanmax(r) - np.nanmin(r))
        rows.append({
            "unit": unit,
            "vector_sum_azimuth_deg": az,
            "vector_sum_elevation_deg": el,
            "argmax_azimuth_deg": peak_az,
            "argmax_elevation_deg": peak_el,
            "amplitude": amp,
            "mean_response": float(np.nanmean(r)),
            "response_max": float(np.nanmax(r)),
        })
    return pd.DataFrame(rows)


def select_units(pref: pd.DataFrame, targets=TARGETS) -> pd.DataFrame:
    selected = []
    used: set[int] = set()
    for name, az, el in targets:
        sub = pref.copy()
        sub = sub[~sub["unit"].isin(used)].copy()
        sub["target"] = name
        sub["target_azimuth_deg"] = az
        sub["target_elevation_deg"] = el
        sub["target_distance_deg"] = [
            angular_distance_deg(a, e, az, el)
            for a, e in zip(sub["vector_sum_azimuth_deg"], sub["vector_sum_elevation_deg"])
        ]
        sub["score"] = sub["target_distance_deg"] - 4.0 * np.log1p(np.maximum(sub["amplitude"], 0.0))
        row = sub.sort_values(["target_distance_deg", "score"]).iloc[0]
        selected.append(row)
        used.add(int(row["unit"]))
    return pd.DataFrame(selected)


def reshape_unit_w(w: np.ndarray) -> np.ndarray:
    return np.asarray(w, float).reshape(15, 15, 8, 5)


def rf_summaries(w: np.ndarray, directions: np.ndarray, speeds: np.ndarray) -> Dict[str, np.ndarray]:
    W4 = reshape_unit_w(w)
    absw = np.abs(W4)
    spatial_mass = absw.sum(axis=(2, 3))
    signed_spatial = W4.sum(axis=(2, 3))
    velocity_mass = W4.sum(axis=(0, 1))
    # W4 is H,W,D,S; basis convenience below is D,S.
    vx = np.sum(W4 * (np.cos(directions)[None, None, :, None] * speeds[None, None, None, :]), axis=(2, 3))
    vy = np.sum(W4 * (np.sin(directions)[None, None, :, None] * speeds[None, None, None, :]), axis=(2, 3))
    return {
        "W4": W4,
        "spatial_mass": spatial_mass,
        "signed_spatial": signed_spatial,
        "velocity_mass": velocity_mass,
        "preferred_vx": vx,
        "preferred_vy": vy,
    }


def generate_reverse_correlation(
    pipe,
    mt_model,
    W_sel: np.ndarray,
    n_samples: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    accum = np.zeros((len(W_sel), 15, 15, 2), float)
    weight_sum = np.zeros(len(W_sel), float)
    responses = []
    flows = []
    for _ in range(n_samples):
        az = rng.uniform(0.0, 360.0)
        el = rng.uniform(-85.0, 85.0)
        mag = rng.uniform(3.0, 6.0)
        yaw = rng.uniform(-0.1, 0.1)
        v = pipe.az_el_to_vector(az, el, magnitude=mag)
        flow = pipe.generate_optic_flow(
            v=v,
            w=np.array([rng.uniform(-0.1, 0.1), yaw, rng.uniform(-0.1, 0.1)]),
            grid_size=(15, 15),
            focal_length=16,
            depth_planes=[2, 4, 8, 16, 32],
            add_noise=False,
        )
        mt = np.asarray(mt_model(flow), float).reshape(-1)
        mt = np.nan_to_num(mt, nan=0.0, posinf=0.0, neginf=0.0)
        resp = safe_project(mt[None, :], W_sel)[0]
        responses.append(resp)
        flows.append(flow)
    responses = np.asarray(responses, float)
    flows = np.asarray(flows, float)
    for ui in range(len(W_sel)):
        r = responses[:, ui]
        thr = np.quantile(r, 0.80)
        weights = np.maximum(r - thr, 0.0)
        s = float(weights.sum())
        if s <= 1e-12:
            weights = np.maximum(r - np.min(r), 0.0)
            s = float(weights.sum())
        if s > 1e-12:
            accum[ui] = np.tensordot(weights / s, flows, axes=(0, 0))
            weight_sum[ui] = s
    return accum, weight_sum


def plot_velocity_channels(ax: plt.Axes, vel: np.ndarray, directions: np.ndarray, speeds: np.ndarray, title: str):
    vals = np.asarray(vel, float)
    scale = np.nanmax(np.abs(vals)) + 1e-12
    xs, ys, cs, ss = [], [], [], []
    for di, theta in enumerate(directions):
        for si, sp in enumerate(speeds):
            val = vals[di, si] / scale
            xs.append(sp * np.cos(theta))
            ys.append(sp * np.sin(theta))
            cs.append(val)
            ss.append(46 + 260 * np.sqrt(abs(val)))
    sc = ax.scatter(xs, ys, c=cs, s=ss, cmap="PRGn", vmin=-1, vmax=1, edgecolors="0.15", linewidth=0.6)
    for sp in speeds:
        ax.add_patch(plt.Circle((0, 0), sp, color="0.82", fill=False, lw=1.0, zorder=0))
    ax.axhline(0, color="0.25", lw=1.2)
    ax.axvline(0, color="0.25", lw=1.2)
    ax.set_xlim(-35, 35)
    ax.set_ylim(-35, 35)
    ax.set_aspect("equal")
    ax.set_xticks([-32, 0, 32])
    ax.set_yticks([-32, 0, 32])
    ax.set_xlabel("Local vx")
    ax.set_ylabel("Local vy")
    ax.set_title(title, fontweight="bold", pad=7)
    style_axis(ax, grid=False)
    return sc


def plot_preferred_velocity_field(ax: plt.Axes, summary: Dict[str, np.ndarray], title: str, *, show_labels=True):
    mass = np.asarray(summary["spatial_mass"], float)
    vx = np.asarray(summary["preferred_vx"], float)
    vy = np.asarray(summary["preferred_vy"], float)
    mmax = float(np.nanmax(mass)) + 1e-12
    im = ax.imshow(mass / mmax, origin="upper", cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    y, x = np.mgrid[0:15, 0:15]
    mag = np.sqrt(vx * vx + vy * vy)
    keep = mag > np.nanpercentile(mag, 55)
    qscale = max(float(np.nanpercentile(mag, 95)), 1e-12)
    ax.quiver(
        x[keep], y[keep], vx[keep] / qscale, -vy[keep] / qscale,
        color="white", angles="xy", scale_units="xy", scale=0.55,
        width=0.008, headwidth=4.3, headlength=5.2, headaxislength=4.8
    )
    ax.set_title(title, fontweight="bold", pad=7)
    ax.set_xticks([0, 7, 14])
    ax.set_yticks([0, 7, 14])
    if show_labels:
        ax.set_xlabel("Retinal x")
        ax.set_ylabel("Retinal y")
    else:
        ax.set_xticklabels([])
        ax.set_yticklabels([])
    style_axis(ax, grid=False)
    return im


def plot_flow_quiver(ax: plt.Axes, flow: np.ndarray, title: str):
    speed = np.sqrt(np.sum(flow * flow, axis=-1))
    smax = float(np.nanmax(speed)) + 1e-12
    im = ax.imshow(speed / smax, origin="upper", cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
    y, x = np.mgrid[0:flow.shape[0], 0:flow.shape[1]]
    step = 2
    ax.quiver(
        x[::step, ::step], y[::step, ::step],
        flow[::step, ::step, 0], -flow[::step, ::step, 1],
        color="white", angles="xy", scale_units="xy", scale=0.9,
        width=0.009, headwidth=4.2, headlength=5.0, headaxislength=4.6
    )
    ax.set_title(title, fontweight="bold", pad=7)
    ax.set_xticks([0, 7, 14])
    ax.set_yticks([0, 7, 14])
    ax.set_xlabel("Retinal x")
    ax.set_ylabel("Retinal y")
    style_axis(ax, grid=False)
    return im


def plot_heading_tuning(ax: plt.Axes, W: np.ndarray, X_eval: np.ndarray, az_vals: np.ndarray, el_vals: np.ndarray, unit: int):
    R = safe_project(X_eval, W[int(unit)][None, :])[:, 0]
    R = R.reshape(len(el_vals), len(az_vals))
    Rn = R - np.nanmin(R)
    Rn = Rn / (np.nanmax(Rn) + 1e-12)
    im = ax.imshow(
        Rn,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=1,
        extent=[az_vals.min(), az_vals.max() + np.median(np.diff(az_vals)), el_vals.min() - 22.5, el_vals.max() + 22.5],
    )
    ax.set_xlabel("Azimuth")
    ax.set_ylabel("Elevation")
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([-90, -45, 0, 45, 90])
    ax.set_title("Heading response", fontweight="bold", pad=7)
    style_axis(ax, grid=False)
    return im


def compact_figure(outdir: Path, selected: pd.DataFrame, summaries: Dict[Tuple[str, int], Dict[str, np.ndarray]]) -> None:
    labels = selected["model"].drop_duplicates().tolist()
    fig, axes = plt.subplots(
        len(labels), len(TARGETS), figsize=(13.3, 3.2 * len(labels)),
        squeeze=False, constrained_layout=True
    )
    letters = iter("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    for ri, label in enumerate(labels):
        sub = selected[selected["model"] == label].set_index("target")
        for ci, (target, _, _) in enumerate(TARGETS):
            ax = axes[ri, ci]
            row = sub.loc[target]
            unit = int(row["unit"])
            title = (
                f"{target}\nunit {unit}, PD "
                f"{fmt_angle(row['vector_sum_azimuth_deg'])}/{int(np.round(row['vector_sum_elevation_deg']))}"
            )
            plot_preferred_velocity_field(ax, summaries[(label, unit)], title, show_labels=False)
            if ci != 0:
                ax.set_ylabel("")
            if ri != len(labels) - 1:
                ax.set_xlabel("")
            if ci == 0:
                ax.text(-0.36, 0.5, label, transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=15, fontweight="bold")
            panel_label(ax, next(letters), x=-0.16, y=1.12)
    save_all(fig, outdir / "mstd_model_actual_w_preferred_velocity_fields")


def detail_figures(
    detail_dir: Path,
    label: str,
    W_all: np.ndarray,
    selected: pd.DataFrame,
    X_eval: np.ndarray,
    az_vals: np.ndarray,
    el_vals: np.ndarray,
    summaries: Dict[Tuple[str, int], Dict[str, np.ndarray]],
    reverse_flows: np.ndarray,
) -> None:
    directions = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    speeds = np.asarray([2, 4, 8, 16, 32], float)
    for local_i, (_, row) in enumerate(selected.iterrows()):
        unit = int(row["unit"])
        fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.45), constrained_layout=True)
        plot_heading_tuning(axes[0], W_all, X_eval, az_vals, el_vals, unit)
        plot_preferred_velocity_field(axes[1], summaries[(label, unit)], "W-derived velocity field")
        plot_velocity_channels(axes[2], summaries[(label, unit)]["velocity_mass"], directions, speeds, "MT channel weights")
        plot_flow_quiver(axes[3], reverse_flows[local_i], "Reverse-correlated flow")
        for letter, ax in zip("ABCD", axes):
            panel_label(ax, letter, x=-0.18, y=1.12)
        stem = label.lower().replace(" ", "_").replace("-", "m")
        target = str(row["target"]).lower()
        save_all(fig, detail_dir / f"{stem}_unit{unit:03d}_{target}_actual_w_rf")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=PUB)
    parser.add_argument("--detail-subdir", default="mstd_model_actual_w_receptive_fields")
    parser.add_argument("--model", action="append", default=[], help="Model as LABEL:PATH_TO_W.npy/.npz. Repeatable.")
    parser.add_argument("--search-dir", action="append", default=[], type=Path)
    parser.add_argument(
        "--refit-missing", choices=["none", "uniform", "intrinsic", "both"], default="none",
        help="Regenerate missing W files from the canonical Beyeler/NMF pipeline with explicit labels."
    )
    parser.add_argument("--n-train", type=int, default=6000)
    parser.add_argument("--n-components", type=int, default=64)
    parser.add_argument("--n-runs", type=int, default=14)
    parser.add_argument("--nmf-max-iter", type=int, default=1400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--reverse-corr-samples", type=int, default=1800)
    args = parser.parse_args()

    setup_style()
    pipe = import_pipeline()
    args.outdir.mkdir(parents=True, exist_ok=True)
    detail_dir = args.outdir / args.detail_subdir
    detail_dir.mkdir(parents=True, exist_ok=True)

    specs: List[ModelSpec] = [parse_model_spec(x) for x in args.model]
    if not specs:
        for label in ["Uniform-L2", "Macaque"]:
            specs.append(ModelSpec(label=label, w_path=find_default_w(label, args.search_dir)))

    if args.refit_missing in {"uniform", "both"}:
        for spec in specs:
            if spec.label == "Uniform-L2" and spec.w_path is None:
                spec.refit_kind = "uniform_l2"
    if args.refit_missing in {"intrinsic", "both"}:
        for spec in specs:
            if spec.label == "Macaque" and spec.w_path is None:
                spec.refit_kind = "intrinsic_flow_area"

    az_vals = np.arange(0, 360, 15.0)
    el_vals = np.asarray([-90, -45, 0, 45, 90], float)
    mt_model = pipe.BeyelerMTModel(num_dirs=8, speeds=[2, 4, 8, 16, 32], norm_mode="l2_global")
    X_eval, headings = build_mt_grid(pipe, mt_model, az_vals, el_vals)

    all_selected = []
    all_summaries: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    source_rows = []
    skipped = []
    directions = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    speeds = np.asarray([2, 4, 8, 16, 32], float)

    for spec in specs:
        w_path = spec.w_path
        if w_path is not None and not w_path.exists():
            raise FileNotFoundError(w_path)
        if w_path is None and spec.refit_kind is not None:
            w_path = refit_w(
                pipe, spec.label, spec.refit_kind, args.outdir, args.n_train,
                args.n_components, args.n_runs, args.nmf_max_iter, args.seed
            )
        if w_path is None:
            skipped.append(spec.label)
            continue

        W_all = load_w(w_path)
        pref = unit_preferences(W_all, X_eval, headings)
        chosen = select_units(pref)
        chosen["model"] = spec.label
        chosen["w_path"] = str(w_path)
        chosen["refit_kind"] = spec.refit_kind or "loaded"
        all_selected.append(chosen)

        W_sel = W_all[chosen["unit"].to_numpy(int)]
        reverse_flows, reverse_weight_sum = generate_reverse_correlation(
            pipe, mt_model, W_sel, n_samples=args.reverse_corr_samples, seed=args.seed + 100
        )
        for local_i, (_, row) in enumerate(chosen.iterrows()):
            unit = int(row["unit"])
            summary = rf_summaries(W_all[unit], directions, speeds)
            all_summaries[(spec.label, unit)] = summary
            np.savez_compressed(
                detail_dir / f"{spec.label.lower().replace(' ', '_').replace('-', 'm')}_unit{unit:03d}_actual_w_rf_source.npz",
                W_unit=W_all[unit],
                spatial_mass=summary["spatial_mass"],
                signed_spatial=summary["signed_spatial"],
                velocity_mass=summary["velocity_mass"],
                preferred_vx=summary["preferred_vx"],
                preferred_vy=summary["preferred_vy"],
                reverse_correlation_flow=reverse_flows[local_i],
                az_vals=az_vals,
                el_vals=el_vals,
                X_eval_unit_response=safe_project(X_eval, W_all[unit][None, :])[:, 0],
                mt_directions_rad=directions,
                mt_speeds=speeds,
            )
            source_rows.append({
                **row.to_dict(),
                "reverse_corr_weight_sum": float(reverse_weight_sum[local_i]),
            })
        detail_figures(detail_dir, spec.label, W_all, chosen, X_eval, az_vals, el_vals, all_summaries, reverse_flows)

    if not all_selected:
        msg = (
            "No W matrices were available. Pass exact model weights with "
            "--model Uniform-L2:/path/to/flow_W_all_nmf_runs.npy and/or "
            "--model Macaque:/path/to/macaque_W_all_nmf_runs.npy, or rerun with "
            "--refit-missing uniform/both to regenerate clearly labeled W files."
        )
        (args.outdir / "mstd_model_actual_w_receptive_fields_missing_weights.txt").write_text(msg + "\n")
        raise SystemExit(msg)

    selected_df = pd.concat(all_selected, ignore_index=True)
    source_df = pd.DataFrame(source_rows)
    selected_df.to_csv(args.outdir / "mstd_model_actual_w_receptive_fields_selected_units.csv", index=False)
    source_df.to_csv(args.outdir / "mstd_model_actual_w_receptive_fields_source_index.csv", index=False)
    compact_figure(args.outdir, selected_df, all_summaries)
    manifest = {
        "script": str(Path(__file__).resolve()),
        "canonical_pipeline": "mst_pipeline_beyeler_norm.BeyelerMTModel",
        "mt_shape": "15 x 15 x 8 directions x 5 speeds",
        "outputs": [
            "mstd_model_actual_w_preferred_velocity_fields.png/pdf/svg",
            f"{args.detail_subdir}/*_actual_w_rf.png/pdf/svg",
            "mstd_model_actual_w_receptive_fields_selected_units.csv",
            "mstd_model_actual_w_receptive_fields_source_index.csv",
        ],
        "skipped_models_missing_w": skipped,
        "models": selected_df[["model", "w_path", "refit_kind"]].drop_duplicates().to_dict("records"),
        "reverse_correlation": {
            "samples": int(args.reverse_corr_samples),
            "sampling": "random analytic heading/elevation/translation magnitude/yaw, passed through BeyelerMTModel",
            "weighting": "top-20-percent response excess above the unit response 80th percentile",
        },
    }
    (args.outdir / "mstd_model_actual_w_receptive_fields_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"[done] wrote actual-W RF outputs to {args.outdir}")
    if skipped:
        print("[warn] skipped missing W models:", ", ".join(skipped))


if __name__ == "__main__":
    main()
