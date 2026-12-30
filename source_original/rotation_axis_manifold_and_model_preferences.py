#!/usr/bin/env python3
"""Rotation optic-flow manifold and model-predicted rotation-axis preferences.

This replaces the earlier input-component preference plot, which treated signed
velocity components as if they were biological units. Here, predicted
preferences are computed by applying saved MST-like NMF weights to rotation-only
MT responses and using the 3D vector-sum preference definition from the
Gu/Takahashi/Beyeler protocol.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import gridspec
from scipy.spatial.distance import pdist, squareform

from mst_pipeline_beyeler_norm import BeyelerMTModel, generate_optic_flow


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
WEIGHTS = ROOT / "weights"


AXIS_PLANES = {
    "pitch-roll": {
        "vectors": lambda t: np.column_stack([np.cos(t), np.zeros_like(t), np.sin(t)]),
        "labels": [(0, "Pitch up"), (90, "Roll down"), (180, "Pitch down"), (270, "Roll up")],
    },
    "pitch-yaw": {
        "vectors": lambda t: np.column_stack([np.cos(t), np.sin(t), np.zeros_like(t)]),
        "labels": [(0, "Pitch up"), (90, "Yaw right"), (180, "Pitch down"), (270, "Yaw left")],
    },
    "yaw-roll": {
        "vectors": lambda t: np.column_stack([np.zeros_like(t), np.cos(t), np.sin(t)]),
        "labels": [(0, "Yaw right"), (90, "Roll down"), (180, "Yaw left"), (270, "Roll up")],
    },
}

MODEL_SPECS = [
    ("Uniform-L2", WEIGHTS / "flow_W_all_nmf_runs.npy", "#1B9E77"),
    ("Macaque statistics", WEIGHTS / "macaque_W_all_nmf_runs.npy", "#E7298A"),
    ("Uniform", WEIGHTS / "real_W_all_nmf_runs.npy", "#7570B3"),
    ("Noise", WEIGHTS / "noise_W_all_nmf_runs.npy", "#555555"),
]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 12.0,
        "axes.titlesize": 13.0,
        "axes.labelsize": 12.0,
        "axes.titleweight": "normal",
        "axes.linewidth": 1.55,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(1.55)
    ax.tick_params(direction="out", width=1.4, length=4.7, pad=3)


def panel(ax: plt.Axes, label: str, x: float = -0.17, y: float = 1.08) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="top",
            fontsize=15, fontweight="normal")


def save_all(fig: plt.Figure, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=420 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def axis_from_az_el(az_deg: float, el_deg: float) -> np.ndarray:
    """Beyeler/Takahashi rotation-axis convention.

    0/180 azimuth at 0 elevation are pitch-up/down; 90/270 are roll;
    +90/-90 elevation are yaw right/left.
    """
    az = math.radians(float(az_deg))
    el = math.radians(float(el_deg))
    axis = np.array([
        math.cos(el) * math.cos(az),  # pitch component
        math.sin(el),                 # yaw component
        math.cos(el) * math.sin(az),  # roll component
    ], dtype=float)
    return axis / (np.linalg.norm(axis) + 1e-12)


def axis_to_az_el(axis: np.ndarray) -> tuple[float, float]:
    axis = np.asarray(axis, float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)
    az = math.degrees(math.atan2(axis[2], axis[0])) % 360.0
    el = math.degrees(math.asin(np.clip(axis[1], -1.0, 1.0)))
    return az, el


def make_26_axis_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    azimuths = np.arange(0.0, 360.0, 45.0)
    samples: list[tuple[float, float]] = []
    for el in [-90.0, -45.0, 0.0, 45.0, 90.0]:
        if abs(el) == 90.0:
            samples.append((0.0, el))
        else:
            samples.extend((float(az), el) for az in azimuths)
    az = np.array([a for a, _ in samples], dtype=float)
    el = np.array([e for _, e in samples], dtype=float)
    axes = np.stack([axis_from_az_el(a, e) for a, e in samples], axis=0)
    return az, el, axes


def rotation_flow_from_axis(axis: np.ndarray, omega_deg_s: float = 20.0) -> np.ndarray:
    # mst_pipeline_beyeler_norm.generate_optic_flow flips w[1:3] internally; pass
    # the physical axis through that pipeline so the feature layout matches weights.
    omega_rad_s = math.radians(float(omega_deg_s))
    return generate_optic_flow(
        v=np.zeros(3),
        w=np.asarray(axis, float) * omega_rad_s,
        grid_size=(15, 15),
        focal_length=16,
        depth_planes=[2, 4, 8, 16, 32],
        add_noise=False,
    )


def rotation_flow_matrix(axes: np.ndarray) -> np.ndarray:
    return np.stack([rotation_flow_from_axis(axis).reshape(-1) for axis in axes], axis=0)


def rotation_mt_matrix(axes: np.ndarray, norm_mode: str = "l2_global") -> np.ndarray:
    mt = BeyelerMTModel(num_dirs=8, speeds=[2, 4, 8, 16, 32], norm_mode=norm_mode)
    rows = []
    for axis in axes:
        rows.append(mt(rotation_flow_from_axis(axis)).reshape(-1))
    return np.vstack(rows)


def classical_mds(D: np.ndarray, n_components: int = 2) -> np.ndarray:
    D2 = np.asarray(D, float) ** 2
    row_mean = D2.mean(axis=1, keepdims=True)
    col_mean = D2.mean(axis=0, keepdims=True)
    B = -0.5 * (D2 - row_mean - col_mean + D2.mean())
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1]
    vals = np.maximum(vals[order[:n_components]], 0.0)
    vecs = vecs[:, order[:n_components]]
    return vecs * np.sqrt(vals)[None, :]


def orient_ring_mds(Y: np.ndarray) -> np.ndarray:
    Y = np.asarray(Y, float) - np.mean(Y, axis=0, keepdims=True)
    n = Y.shape[0]
    idx0, idx90, idx180, idx270 = 0, n // 4, n // 2, (3 * n) // 4
    basis = np.stack([Y[idx0] - Y[idx180], Y[idx90] - Y[idx270]], axis=1)
    if abs(np.linalg.det(basis)) > 1e-12:
        Q, _ = np.linalg.qr(basis)
        Y = Y @ Q
    if Y[idx0, 0] < Y[idx180, 0]:
        Y[:, 0] *= -1
    if Y[idx90, 1] < Y[idx270, 1]:
        Y[:, 1] *= -1
    return Y


def rdm_for(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    return squareform(pdist(np.asarray(X, float), metric=metric))


def vector_sum_preferences(R: np.ndarray, axes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preferred rotation axis by response-weighted 3D vector sum."""
    R = np.asarray(R, float)
    axes = np.asarray(axes, float)
    pref_az, pref_el, strength = [], [], []
    for unit in range(R.shape[1]):
        r = R[:, unit].astype(float)
        r = r - min(0.0, float(np.nanmin(r)))
        total = float(np.nansum(r))
        if total <= 1e-12:
            continue
        vec = np.nansum(r[:, None] * axes, axis=0)
        resultant = float(np.linalg.norm(vec) / (total + 1e-12))
        if resultant <= 1e-12:
            continue
        az, el = axis_to_az_el(vec)
        pref_az.append(az)
        pref_el.append(el)
        strength.append(resultant)
    return np.asarray(pref_az), np.asarray(pref_el), np.asarray(strength)


def binned_preference_counts(pref_az: np.ndarray, pref_el: np.ndarray) -> pd.DataFrame:
    labels = {
        "pitch": ((np.minimum(np.abs((pref_az - 0 + 180) % 360 - 180),
                              np.abs((pref_az - 180 + 180) % 360 - 180)) <= 30) & (np.abs(pref_el) <= 30)),
        "roll": ((np.minimum(np.abs((pref_az - 90 + 180) % 360 - 180),
                             np.abs((pref_az - 270 + 180) % 360 - 180)) <= 30) & (np.abs(pref_el) <= 30)),
        "yaw": (np.abs(pref_el) >= 60),
    }
    return pd.DataFrame([{
        "axis_class": key,
        "count": int(np.sum(mask)),
        "percent": float(100.0 * np.sum(mask) / max(1, len(pref_az))),
    } for key, mask in labels.items()])


def plot_rdm(ax: plt.Axes, D: np.ndarray, title: str) -> None:
    im = ax.imshow(D, origin="lower", cmap="viridis", interpolation="nearest")
    ax.set_title(title, pad=7)
    ax.set_xticks([0, 18, 36, 54], ["0", "90", "180", "270"])
    ax.set_yticks([0, 18, 36, 54], ["0", "90", "180", "270"])
    ax.set_xlabel("Rotation-axis angle (deg)")
    ax.set_ylabel("Rotation-axis angle (deg)")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=8.2, width=1.0, length=3)
    cb.outline.set_visible(False)


def plot_ring_mds(ax: plt.Axes, Y: np.ndarray, plane_name: str, labels: list[tuple[float, str]]) -> None:
    ax.plot(Y[:, 0], Y[:, 1], color="0.12", lw=2.2)
    ax.scatter(Y[:, 0], Y[:, 1], s=19, color="#2C6DB2", edgecolor="white", linewidth=0.35, zorder=3)
    max_abs = float(np.max(np.abs(Y))) * 1.22
    ax.set_xlim(-max_abs, max_abs)
    ax.set_ylim(-max_abs, max_abs)
    for deg, text in labels:
        idx = int(round(deg / 5.0)) % len(Y)
        x, y = Y[idx]
        tx, ty = 1.16 * x, 1.16 * y
        ha = "right" if tx > max_abs * 0.18 else "left" if tx < -max_abs * 0.18 else "center"
        va = "bottom" if ty > max_abs * 0.18 else "top" if ty < -max_abs * 0.18 else "center"
        ax.text(tx, ty, text, fontsize=7.3,
                ha=ha, va=va,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.7})
    ax.set_title(f"{plane_name} MDS", pad=7)
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")
    ax.set_aspect("equal", adjustable="box")
    style_axis(ax)


def plot_preference_scatter(ax: plt.Axes, pref_df: pd.DataFrame) -> None:
    for model, color in [(m, c) for m, _, c in MODEL_SPECS]:
        sub = pref_df[pref_df["model"] == model]
        ax.scatter(sub["preferred_azimuth_deg"], sub["preferred_elevation_deg"],
                   s=13, alpha=0.42, color=color, edgecolor="none", label=model, rasterized=True)
    for x in [0, 90, 180, 270]:
        ax.axvline(x, color="0.2", lw=0.8, alpha=0.28)
    ax.axhline(60, color="0.2", lw=0.8, alpha=0.18)
    ax.axhline(-60, color="0.2", lw=0.8, alpha=0.18)
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([-90, -45, 0, 45, 90])
    ax.set_xlabel("Preferred rotation-axis azimuth (deg)")
    ax.set_ylabel("Preferred elevation (deg)")
    ax.set_title("Model-predicted rotation preferences", pad=7)
    style_axis(ax)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2,
              handletextpad=0.3, columnspacing=0.7)


def plot_axis_class_bars(ax: plt.Axes, summary: pd.DataFrame) -> None:
    classes = ["pitch", "roll", "yaw"]
    x = np.arange(len(classes), dtype=float)
    width = 0.18
    for i, (model, _path, color) in enumerate(MODEL_SPECS):
        sub = summary[summary["model"] == model].set_index("axis_class").reindex(classes)
        ax.bar(x + (i - 1.5) * width, sub["percent"].to_numpy(float), width,
               color=color, label=model, alpha=0.9)
    ax.set_xticks(x, ["Pitch", "Roll", "Yaw"])
    ax.set_ylabel("Units within axis class (%)")
    ax.set_title("Cardinal-axis preference summary", pad=7)
    style_axis(ax)


def main() -> None:
    setup_style()
    theta = np.deg2rad(np.arange(0.0, 360.0, 5.0))

    plane_results = {}
    for name, spec in AXIS_PLANES.items():
        axes = spec["vectors"](theta)
        X_flow = rotation_flow_matrix(axes)
        D = rdm_for(X_flow, "euclidean")
        Y = orient_ring_mds(classical_mds(D))
        plane_results[name] = {"axes": axes, "X_flow": X_flow, "D": D, "Y": Y, "labels": spec["labels"]}

    axis_az, axis_el, axis_26 = make_26_axis_grid()
    X_mt = rotation_mt_matrix(axis_26, norm_mode="l2_global")
    pref_rows = []
    summary_rows = []
    for model, path, _color in MODEL_SPECS:
        W = np.load(path)
        R = np.einsum("sd,nd->sn", X_mt.astype(float), W.astype(float), optimize=False)
        pref_az, pref_el, strength = vector_sum_preferences(R, axis_26)
        pref_rows.extend({
            "model": model,
            "unit_index": int(i),
            "preferred_azimuth_deg": float(a),
            "preferred_elevation_deg": float(e),
            "resultant_length": float(s),
        } for i, (a, e, s) in enumerate(zip(pref_az, pref_el, strength)))
        tmp = binned_preference_counts(pref_az, pref_el)
        tmp.insert(0, "model", model)
        tmp["n_units"] = len(pref_az)
        summary_rows.append(tmp)
    pref_df = pd.DataFrame(pref_rows)
    summary_df = pd.concat(summary_rows, ignore_index=True)

    fig = plt.figure(figsize=(13.2, 7.4))
    gs = gridspec.GridSpec(
        2, 4, figure=fig,
        width_ratios=[1.0, 1.0, 1.0, 1.18],
        height_ratios=[1.02, 1.0],
        left=0.06, right=0.985, bottom=0.14, top=0.92,
        wspace=0.48, hspace=0.55,
    )

    ax_a = fig.add_subplot(gs[0, 0])
    plot_rdm(ax_a, plane_results["pitch-roll"]["D"], "Pitch-roll rotation RDM")
    panel(ax_a, "A")

    for col, name, letter in [(1, "pitch-roll", "B"), (2, "pitch-yaw", "C"), (3, "yaw-roll", "D")]:
        ax = fig.add_subplot(gs[0, col])
        plot_ring_mds(ax, plane_results[name]["Y"], name, plane_results[name]["labels"])
        panel(ax, letter)

    ax_e = fig.add_subplot(gs[1, 0:2])
    plot_preference_scatter(ax_e, pref_df)
    panel(ax_e, "E", x=-0.08)

    ax_f = fig.add_subplot(gs[1, 2:])
    plot_axis_class_bars(ax_f, summary_df)
    panel(ax_f, "F", x=-0.08)

    base = OUT / "rotation_axis_manifold_and_model_preference_comparison"
    save_all(fig, base)

    pref_df.to_csv(base.with_name(base.name + "_unit_preferences.csv"), index=False)
    summary_df.to_csv(base.with_name(base.name + "_axis_class_summary.csv"), index=False)
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        axis_26_azimuth_deg=axis_az,
        axis_26_elevation_deg=axis_el,
        axis_26_vectors=axis_26,
        rotation_mt_l2=X_mt,
        pitch_roll_rdm=plane_results["pitch-roll"]["D"],
        pitch_yaw_rdm=plane_results["pitch-yaw"]["D"],
        yaw_roll_rdm=plane_results["yaw-roll"]["D"],
        pitch_roll_mds=plane_results["pitch-roll"]["Y"],
        pitch_yaw_mds=plane_results["pitch-yaw"]["Y"],
        yaw_roll_mds=plane_results["yaw-roll"]["Y"],
    )

    print(f"[saved] {base.with_suffix('.png')}")


if __name__ == "__main__":
    main()
