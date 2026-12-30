#!/usr/bin/env python3
"""SI figure for 0-vs-45 elevation RDM/FI effects across input, models, and MSTd."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, pearsonr


ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
OUT = PUB / "reworked_manuscript_figures"

MODEL_SPECS = [
    ("Uniform-L2", "UniformmL2", "Norm", "#1B9E77"),
    ("Uniform", "Uniform", "Uniform", "#7570B3"),
    ("Macaque", "Macaque", "Macaque", "#D95F02"),
    ("Noise", "Noise", "Noise", "#555555"),
]
ELEVATIONS = [0.0, 45.0]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.titleweight": "normal",
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.45)
    ax.tick_params(direction="out", width=1.35, length=4.8, pad=3)


def save_all(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    for ext in ("png", "pdf", "svg"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=350 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def elevation_token(elevation: float) -> str:
    return "p0" if abs(elevation) < 1e-9 else f"p{int(elevation)}"


def rdm_vec(D: np.ndarray) -> np.ndarray:
    return np.asarray(D, float)[np.triu_indices_from(D, k=1)]


def rdm_similarity(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    a = rdm_vec(A)
    b = rdm_vec(B)
    return float(spearmanr(a, b).statistic), float(pearsonr(a, b).statistic)


def load_response_rdm(key: str, elevation: float, metric: str = "cosine") -> tuple[np.ndarray, np.ndarray]:
    z = np.load(PUB / f"model_real_combined__{key}__el_{elevation_token(elevation)}_rdm.npz", allow_pickle=False)
    X = np.asarray(z["X"], float)
    return np.asarray(z["azimuths"], float), squareform(pdist(X, metric=metric))


def load_flow_rdms_and_fi() -> tuple[np.ndarray, dict[float, np.ndarray], dict[float, np.ndarray]]:
    z = np.load(PUB / "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz", allow_pickle=False)
    az = np.asarray(z["az_vals"], float)
    els = np.asarray(z["el_vals"], float)
    full_rdm = np.asarray(z["RDM"], float)
    f_az = np.asarray(z["F_azimuth"], float)
    n_az = len(az)
    rdms: dict[float, np.ndarray] = {}
    fi: dict[float, np.ndarray] = {}
    for elevation in ELEVATIONS:
        ei = int(np.argmin(np.abs(els - elevation)))
        sl = slice(ei * n_az, (ei + 1) * n_az)
        rdms[elevation] = full_rdm[sl, sl]
        fi[elevation] = f_az[ei]
    return az, rdms, fi


def load_fi_means(fisher_key: str) -> dict[float, float]:
    z = np.load(PUB / f"model_real_combined__{fisher_key}_fisher.npz", allow_pickle=False)
    els = np.asarray(z["el_vals"], float)
    F = np.asarray(z["F_azimuth"], float)
    return {e: float(np.nanmean(F[int(np.argmin(np.abs(els - e)))])) for e in ELEVATIONS}


def load_fi_stats(fisher_key: str) -> dict[float, dict[str, float]]:
    z = np.load(PUB / f"model_real_combined__{fisher_key}_fisher.npz", allow_pickle=False)
    els = np.asarray(z["el_vals"], float)
    F = np.asarray(z["F_azimuth"], float)
    out: dict[float, dict[str, float]] = {}
    for e in ELEVATIONS:
        curve = np.asarray(F[int(np.argmin(np.abs(els - e)))], float)
        out[e] = {
            "mean": float(np.nanmean(curve)),
            "peak": float(np.nanmax(curve)),
            "sum": float(np.nansum(curve)),
        }
    return out


def normalized_rdm(D: np.ndarray) -> np.ndarray:
    vmax = float(np.nanpercentile(D, 99.0))
    return np.asarray(D, float) / max(vmax, 1e-12)


def draw_rdm(ax: plt.Axes, D: np.ndarray, title: str, letter: str | None = None) -> None:
    ax.imshow(normalized_rdm(D), origin="lower", cmap="viridis", vmin=0, vmax=1,
              interpolation="nearest", extent=[0, 360, 0, 360], aspect="equal")
    ax.set_title(title, pad=7)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([0, 90, 180, 270, 360])
    ax.tick_params(width=1.2, length=4, pad=2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    if letter:
        ax.text(-0.21, 1.13, letter, transform=ax.transAxes, fontsize=15,
                fontweight="normal", ha="left", va="top")


def main() -> None:
    setup_style()
    az, flow_rdms, flow_fi = load_flow_rdms_and_fi()
    _real_az0, real0 = load_response_rdm("Real_MSTd", 0.0)
    _real_az45, real45 = load_response_rdm("Real_MSTd", 45.0)
    real_rdms = {0.0: real0, 45.0: real45}

    model_rdms: dict[str, dict[float, np.ndarray]] = {}
    fi_stats: dict[str, dict[float, dict[str, float]]] = {
        "Optic flow": {
            e: {
                "mean": float(np.nanmean(flow_fi[e])),
                "peak": float(np.nanmax(flow_fi[e])),
                "sum": float(np.nansum(flow_fi[e])),
            }
            for e in ELEVATIONS
        },
        "MSTd": load_fi_stats("Real_MSTd"),
    }
    for label, rdm_key, fisher_key, _color in MODEL_SPECS:
        model_rdms[label] = {}
        for elevation in ELEVATIONS:
            _az, D = load_response_rdm(rdm_key, elevation)
            model_rdms[label][elevation] = D
        fi_stats[label] = load_fi_stats(fisher_key)

    rdm_rows = []
    for label, rdms in [("Optic flow", flow_rdms), ("MSTd", real_rdms), *[(m[0], model_rdms[m[0]]) for m in MODEL_SPECS]]:
        rho, pear = rdm_similarity(rdms[0.0], rdms[45.0])
        rdm_rows.append({
            "representation": label,
            "comparison": "0_vs_45_same_representation",
            "spearman_r": rho,
            "pearson_r": pear,
            "spearman_distance_1_minus_r": 1.0 - rho,
        })

    model_match_rows = []
    for label, _rdm_key, _fisher_key, _color in MODEL_SPECS:
        for elevation in ELEVATIONS:
            rho_real, pear_real = rdm_similarity(real_rdms[elevation], model_rdms[label][elevation])
            rho_flow, pear_flow = rdm_similarity(flow_rdms[elevation], model_rdms[label][elevation])
            model_match_rows.append({
                "model": label,
                "elevation_deg": elevation,
                "spearman_model_vs_mstd": rho_real,
                "pearson_model_vs_mstd": pear_real,
                "spearman_model_vs_flow": rho_flow,
                "pearson_model_vs_flow": pear_flow,
            })

    fi_rows = []
    for label, stats in fi_stats.items():
        fi_rows.append({
            "representation": label,
            "mean_FI_0_deg": stats[0.0]["mean"],
            "mean_FI_45_deg": stats[45.0]["mean"],
            "mean_ratio_0_over_45": stats[0.0]["mean"] / max(stats[45.0]["mean"], 1e-12),
            "mean_difference_0_minus_45": stats[0.0]["mean"] - stats[45.0]["mean"],
            "peak_FI_0_deg": stats[0.0]["peak"],
            "peak_FI_45_deg": stats[45.0]["peak"],
            "peak_ratio_0_over_45": stats[0.0]["peak"] / max(stats[45.0]["peak"], 1e-12),
            "peak_difference_0_minus_45": stats[0.0]["peak"] - stats[45.0]["peak"],
        })

    fig = plt.figure(figsize=(14.6, 10.0))
    gs = fig.add_gridspec(
        3,
        4,
        height_ratios=[1, 1, 1.08],
        width_ratios=[1, 1, 1.12, 1.12],
        left=0.06,
        right=0.985,
        bottom=0.075,
        top=0.94,
        hspace=0.55,
        wspace=0.48,
    )

    example_specs = [
        ("Optic flow", flow_rdms, "A", "B"),
        ("MSTd", real_rdms, "C", "D"),
        ("Uniform-L2 MST", model_rdms["Uniform-L2"], "E", "F"),
    ]
    for row, (title, rdms, letter0, letter45) in enumerate(example_specs):
        ax0 = fig.add_subplot(gs[row, 0])
        ax45 = fig.add_subplot(gs[row, 1])
        draw_rdm(ax0, rdms[0.0], f"{title}, 0 deg", letter0)
        draw_rdm(ax45, rdms[45.0], f"{title}, 45 deg", letter45)
        if row == 2:
            ax0.set_xlabel("Azimuth (deg)")
            ax45.set_xlabel("Azimuth (deg)")
        else:
            ax0.set_xticklabels([])
            ax45.set_xticklabels([])
        ax0.set_ylabel("Azimuth (deg)")
        ax45.set_yticklabels([])

    ax_diff = fig.add_subplot(gs[0, 2])
    diff_df = pd.DataFrame(rdm_rows)
    diff_order = ["Optic flow", "MSTd", "Uniform-L2", "Uniform", "Macaque", "Noise"]
    diff_df = diff_df.set_index("representation").loc[diff_order].reset_index()
    diff_colors = [FLOW_COLOR := "#3B82A0", "#6A51A3", "#1B9E77", "#7570B3", "#D95F02", "#555555"]
    x = np.arange(len(diff_df))
    ax_diff.bar(x, diff_df["spearman_distance_1_minus_r"].to_numpy(float),
                color=diff_colors, edgecolor="none", width=0.70)
    ax_diff.set(
        title="RDM difference: 0 vs 45 deg",
        ylabel="1 - Spearman r",
        xticks=x,
        xticklabels=["Flow", "MSTd", "U-L2", "Uniform", "Macaque", "Noise"],
    )
    ax_diff.tick_params(axis="x", rotation=28)
    style_axis(ax_diff)
    ax_diff.text(-0.20, 1.13, "G", transform=ax_diff.transAxes, fontsize=15, fontweight="normal", va="top")

    ax_real = fig.add_subplot(gs[0, 3])
    match_df = pd.DataFrame(model_match_rows)
    mx = np.arange(len(MODEL_SPECS))
    width = 0.34
    for offset, elevation, color in [(-width/2, 0.0, "#222222"), (width/2, 45.0, "#D95F02")]:
        vals = [
            float(match_df[(match_df["model"] == label) & (match_df["elevation_deg"] == elevation)]["spearman_model_vs_mstd"].iloc[0])
            for label, *_rest in MODEL_SPECS
        ]
        ax_real.bar(mx + offset, vals, width=width, color=color, edgecolor="none", label=f"{int(elevation)} deg")
    ax_real.set(
        title="Model RDM vs MSTd RDM",
        ylabel="Spearman r",
        ylim=(0.86, 1.01),
        xticks=mx,
        xticklabels=["U-L2", "Uniform", "Macaque", "Noise"],
    )
    ax_real.tick_params(axis="x", rotation=25)
    ax_real.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.00, 1.02),
                   fontsize=9.2, ncol=2, handlelength=1.4, columnspacing=0.9)
    style_axis(ax_real)
    ax_real.text(-0.20, 1.13, "H", transform=ax_real.transAxes, fontsize=15, fontweight="normal", va="top")

    ax_flow = fig.add_subplot(gs[1, 2])
    for offset, elevation, color in [(-width/2, 0.0, "#222222"), (width/2, 45.0, "#D95F02")]:
        vals = [
            float(match_df[(match_df["model"] == label) & (match_df["elevation_deg"] == elevation)]["spearman_model_vs_flow"].iloc[0])
            for label, *_rest in MODEL_SPECS
        ]
        ax_flow.bar(mx + offset, vals, width=width, color=color, edgecolor="none", label=f"{int(elevation)} deg")
    ax_flow.set(
        title="Model RDM vs input RDM",
        ylabel="Spearman r",
        ylim=(0.90, 1.01),
        xticks=mx,
        xticklabels=["U-L2", "Uniform", "Macaque", "Noise"],
    )
    ax_flow.tick_params(axis="x", rotation=25)
    style_axis(ax_flow)
    ax_flow.text(-0.20, 1.13, "I", transform=ax_flow.transAxes, fontsize=15, fontweight="normal", va="top")

    ax_fi = fig.add_subplot(gs[1, 3])
    fi_df = pd.DataFrame(fi_rows).set_index("representation").loc[diff_order].reset_index()
    ax_fi.axhline(1.0, color="0.55", lw=1.2, ls="--", zorder=0)
    ax_fi.bar(np.arange(len(fi_df)), fi_df["peak_ratio_0_over_45"].to_numpy(float),
              color=diff_colors, edgecolor="none", width=0.70)
    for i, val in enumerate(fi_df["peak_ratio_0_over_45"].to_numpy(float)):
        ax_fi.text(i, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=9.4)
    ax_fi.set(
        title="FI elevation effect",
        ylabel="Peak FI ratio, 0 / 45",
        xticks=np.arange(len(fi_df)),
        xticklabels=["Flow", "MSTd", "U-L2", "Uniform", "Macaque", "Noise"],
        ylim=(0, max(3.75, float(fi_df["peak_ratio_0_over_45"].max()) * 1.18)),
    )
    ax_fi.tick_params(axis="x", rotation=28)
    style_axis(ax_fi)
    ax_fi.text(-0.20, 1.13, "J", transform=ax_fi.transAxes, fontsize=15, fontweight="normal", va="top")

    ax_curve = fig.add_subplot(gs[2, 2:4])
    flow_scale = max(float(np.nanmax(flow_fi[0.0])), float(np.nanmax(flow_fi[45.0])), 1e-12)
    ax_curve.plot(np.r_[az, 360.0], np.r_[flow_fi[0.0] / flow_scale, flow_fi[0.0][0] / flow_scale],
                  color="#222222", lw=3.0, label="0 deg")
    ax_curve.plot(np.r_[az, 360.0], np.r_[flow_fi[45.0] / flow_scale, flow_fi[45.0][0] / flow_scale],
                  color="#D95F02", lw=3.0, label="45 deg")
    ax_curve.set(
        title="Input optic-flow FI metric",
        xlabel="Azimuth (deg)",
        ylabel="Normalized FI",
        xlim=(0, 360),
        xticks=[0, 90, 180, 270, 360],
        ylim=(0, 1.08),
    )
    ax_curve.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.50, 1.08),
                    ncol=2, handlelength=2.0, columnspacing=1.2)
    style_axis(ax_curve)
    ax_curve.text(-0.08, 1.13, "K", transform=ax_curve.transAxes, fontsize=15, fontweight="normal", va="top")

    stem = "si_elevation0_45_rdm_fi_model_data_input_comparison"
    save_all(fig, stem)

    pd.DataFrame(rdm_rows).to_csv(OUT / f"{stem}_rdm_0_vs_45.csv", index=False)
    pd.DataFrame(model_match_rows).to_csv(OUT / f"{stem}_model_rdm_similarity.csv", index=False)
    pd.DataFrame(fi_rows).to_csv(OUT / f"{stem}_fi_0_vs_45.csv", index=False)
    np.savez_compressed(
        OUT / f"{stem}_source_data.npz",
        azimuth_deg=az,
        flow_rdm_0=flow_rdms[0.0],
        flow_rdm_45=flow_rdms[45.0],
        real_mstd_rdm_0=real_rdms[0.0],
        real_mstd_rdm_45=real_rdms[45.0],
        uniform_l2_rdm_0=model_rdms["Uniform-L2"][0.0],
        uniform_l2_rdm_45=model_rdms["Uniform-L2"][45.0],
        flow_fi_0=flow_fi[0.0],
        flow_fi_45=flow_fi[45.0],
    )
    print(pd.DataFrame(rdm_rows).to_string(index=False))
    print(pd.DataFrame(model_match_rows).to_string(index=False))
    print(pd.DataFrame(fi_rows).to_string(index=False))
    print(f"[saved] {OUT / (stem + '.png')}")


if __name__ == "__main__":
    main()
