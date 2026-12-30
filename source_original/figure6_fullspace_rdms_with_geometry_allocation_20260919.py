#!/usr/bin/env python3
"""Extended Figure 6: full-space RDMs plus optic-flow geometry allocation panels."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, PowerNorm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
OUT = PUB / "reworked_manuscript_figures"

sys.path.insert(0, str(SCRIPT_DIR))
import make_fig1_optic_flow_geometry_pdist_metric_choice as flow_geometry  # noqa: E402
import reworked_manuscript_figures as rw  # noqa: E402


RDM_CMAP = rw.RDM_CMAP
TICK_ELEVATIONS = [-90, -45, 0, 45, 90]


def save(fig: plt.Figure, stem: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    for ext in ("png", "pdf", "svg"):
        fig.savefig(
            base.with_suffix(f".{ext}"),
            dpi=300 if ext == "png" else None,
            bbox_inches="tight",
            pad_inches=0.08,
        )
    plt.close(fig)
    return base


def style_map_axis(ax: plt.Axes) -> None:
    rw.style_axis(ax)
    ax.set_box_aspect(1)
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks(TICK_ELEVATIONS)
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")


def fine_centroid_distance(step_deg: float = 5.0) -> dict[str, np.ndarray]:
    """Compute raw optic-flow centroid distance on a finer azimuth x elevation grid."""
    cache = OUT / f"figure6_fine_optic_flow_centroid_distance_step{step_deg:g}.npz"
    if cache.exists():
        return dict(np.load(cache))

    azimuths = np.arange(0.0, 360.0, step_deg, dtype=float)
    elevations = np.arange(-90.0, 90.0 + 0.5 * step_deg, step_deg, dtype=float)
    points = np.asarray([(az, el) for el in elevations for az in azimuths], float)
    features = np.stack(
        [
            flow_geometry.flow_vector_for_heading(
                float(az), float(el), grid_size=(15, 15), flow_mag=4.0
            )
            for az, el in points
        ],
        axis=0,
    )
    centroid = np.mean(features, axis=0)
    distance = np.linalg.norm(features - centroid, axis=1).reshape(len(elevations), len(azimuths))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        azimuth_deg=azimuths,
        elevation_deg=elevations,
        distance_from_full_manifold_centroid=distance,
        feature_definition=np.asarray("flattened raw optic-flow velocity components"),
        centroid_scope=np.asarray("mean across fine azimuth-by-elevation grid"),
        step_deg=np.asarray(step_deg),
    )
    return dict(np.load(cache))


def add_inset_colorbar(
    fig: plt.Figure,
    ax: plt.Axes,
    image,
    vmax: float,
    *,
    mode: str = "horizontal",
) -> None:
    if mode == "vertical_side":
        cax = inset_axes(
            ax,
            width="4.7%",
            height="52%",
            loc="center right",
            bbox_to_anchor=(0.075, 0.0, 1.0, 1.0),
            bbox_transform=ax.transAxes,
            borderpad=0.0,
        )
        cb = fig.colorbar(image, cax=cax, orientation="vertical", ticks=[0, vmax])
        cb.ax.set_yticklabels(["0", f"{vmax:.2g}"])
        cb.ax.tick_params(labelsize=8.5, length=2.5, pad=1.5)
    else:
        cax = inset_axes(
            ax,
            width="31%",
            height="5%",
            loc="lower right",
            bbox_to_anchor=(0.0, 0.075, 1.0, 1.0),
            bbox_transform=ax.transAxes,
            borderpad=0.70,
        )
        cb = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, vmax])
        cb.ax.set_xticklabels(["0", f"{vmax:.2g}"])
        cb.ax.tick_params(labelsize=7, length=2, pad=1)
    cb.outline.set_linewidth(0.7)


def plot_rdm_panel(
    fig: plt.Figure,
    ax: plt.Axes,
    title: str,
    matrix: np.ndarray,
    label: str,
    show_ylabel: bool,
    *,
    colorbar_mode: str = "horizontal",
) -> None:
    vmax = float(np.nanmax(matrix))
    im = ax.imshow(matrix, origin="lower", cmap=RDM_CMAP, vmin=0, vmax=vmax)
    ax.set_title(title, pad=7)
    z = np.load(PUB / "mstd_grid_rdm_four_representations.npz")
    el = np.asarray(z["stim_el"], float)
    levels = np.unique(el)
    ticks = [np.where(np.isclose(el, level))[0].mean() for level in levels]
    labs = [f"{level:+g}" for level in levels]
    ax.set_xticks(ticks, labs)
    ax.set_yticks(ticks, labs if show_ylabel else [])
    ax.tick_params(labelsize=9, length=3.5, width=1.2, pad=2)
    ax.set_xlabel("Elevation (deg)", fontsize=10.5, labelpad=3)
    if show_ylabel:
        ax.set_ylabel("Elevation (deg)")
    add_inset_colorbar(fig, ax, im, vmax, mode=colorbar_mode)


def load_rdm_panels() -> list[tuple[str, np.ndarray]]:
    z = np.load(PUB / "mstd_grid_rdm_four_representations.npz")
    noise = np.load(PUB / "fullspace_rdm_downsampled__Model_MSTd_Noise_Flow.npz")["RDM"]
    return [
        ("Optic flow", z["RDM_Optic_flow"]),
        ("MT", z["RDM_MT"]),
        ("MSTd neurons", z["RDM_MSTd_neurons"]),
        ("Uniform-L2", z["RDM_UniformmL2"]),
        ("Uniform", z["RDM_Uniform"]),
        ("Macaque", z["RDM_Macaque"]),
        ("Noise", noise),
    ]


def plot_similarity(ax: plt.Axes) -> None:
    d = pd.read_csv(PUB / "fullspace_rdm_model_vs_mstd_residualized_by_flow_downsampled.csv")
    names = ["Uniform-L2", "Uniform", "Macaque", "Noise"]
    name_map = {
        "Uniform-L2": "Model MSTd Uniform-L2",
        "Uniform": "Model MSTd Uniform",
        "Macaque": "Model MSTd Macaque Sampled Flow",
        "Noise": "Model MSTd Noise Flow",
    }
    x = np.arange(len(names))
    width = 0.34
    raw = np.array([d.loc[d.model == name_map[n], "raw_spearman_model_real"].iloc[0] for n in names])
    partial = np.array(
        [d.loc[d.model == name_map[n], "partial_spearman_model_real_given_flow"].iloc[0] for n in names]
    )
    rawlo = np.array([d.loc[d.model == name_map[n], "raw_spearman_ci_low"].iloc[0] for n in names])
    rawhi = np.array([d.loc[d.model == name_map[n], "raw_spearman_ci_high"].iloc[0] for n in names])
    plo = np.array([d.loc[d.model == name_map[n], "partial_spearman_ci_low"].iloc[0] for n in names])
    phi = np.array([d.loc[d.model == name_map[n], "partial_spearman_ci_high"].iloc[0] for n in names])
    ax.bar(
        x - width / 2,
        raw,
        width,
        color="#4C78A8",
        label="Raw",
        yerr=np.vstack([raw - rawlo, rawhi - raw]),
        capsize=4,
    )
    ax.bar(
        x + width / 2,
        partial,
        width,
        color="#E17C45",
        label="Flow-regressed",
        yerr=np.vstack([partial - plo, phi - partial]),
        capsize=4,
    )
    ax.set_xticks(x, names, rotation=25, ha="right")
    ax.set_ylabel("Spearman correlation\nwith MSTd RDM")
    ax.set_ylim(0, 1.08)
    ax.set_title("RDM similarity", pad=9)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.05), fontsize=10)
    rw.style_axis(ax)
    rw.panel(ax, "H", y=1.14)


def upper_triangle_vector(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, float)
    return matrix[np.triu_indices_from(matrix, k=1)]


def pairwise_rdm_spearman(panels: list[tuple[str, np.ndarray]]) -> pd.DataFrame:
    labels = [label for label, _matrix in panels]
    vectors = [upper_triangle_vector(matrix) for _label, matrix in panels]
    values = np.eye(len(labels), dtype=float)
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            ok = np.isfinite(vectors[i]) & np.isfinite(vectors[j])
            rho = float(spearmanr(vectors[i][ok], vectors[j][ok]).statistic) if np.any(ok) else np.nan
            values[i, j] = rho
            values[j, i] = rho
    return pd.DataFrame(values, index=labels, columns=labels)


def plot_pairwise_rdm_similarity_heatmap(
    fig: plt.Figure,
    ax: plt.Axes,
    panels: list[tuple[str, np.ndarray]],
    *,
    vmin: float = 0.90,
    vmax: float = 1.0,
    panel_label: str = "H",
    lower_triangle_only: bool = False,
) -> pd.DataFrame:
    matrix = pairwise_rdm_spearman(panels)
    values = matrix.to_numpy(float)
    display_values = values.copy()
    if lower_triangle_only:
        display_values[np.triu_indices_from(display_values, k=1)] = np.nan
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("white")
    image = ax.imshow(display_values, cmap=cmap, vmin=float(vmin), vmax=float(vmax), interpolation="nearest")
    short_label_map = {
        "Optic flow": "Flow",
        "MT": "MT",
        "Model MT": "MT",
        "MSTd neurons": "MSTd",
        "Uniform-L2": "U-L2",
        "Uniform": "U",
        "Macaque": "Mac",
        "Noise": "Noise",
    }
    short_labels = [short_label_map.get(label, label) for label, _matrix in panels]
    ax.set_xticks(np.arange(len(short_labels)), short_labels, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_yticks(np.arange(len(short_labels)), short_labels)
    ax.tick_params(axis="both", labelsize=9.2, length=0, pad=3)
    ax.set_title("Pairwise RDM similarity", pad=9)
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            if lower_triangle_only and col > row:
                continue
            value = float(values[row, col])
            ax.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.5,
                color="black" if value > 0.965 else "white",
            )
    ax.set_xticks(np.arange(-0.5, len(short_labels), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(short_labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)
    if lower_triangle_only:
        for row in range(values.shape[0]):
            for col in range(row + 1, values.shape[1]):
                ax.add_patch(
                    plt.Rectangle(
                        (col - 0.5, row - 0.5),
                        1,
                        1,
                        facecolor="white",
                        edgecolor="white",
                        linewidth=1.0,
                        zorder=3,
                    )
                )
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = inset_axes(
        ax,
        width="6%",
        height="72%",
        loc="center right",
        bbox_to_anchor=(0.105, 0.0, 1.0, 1.0),
        bbox_transform=ax.transAxes,
        borderpad=-1.35,
    )
    colorbar = fig.colorbar(
        image,
        cax=cax,
        orientation="vertical",
        ticks=[float(vmin), 0.5 * (float(vmin) + float(vmax)), float(vmax)],
    )
    colorbar.ax.tick_params(labelsize=8, length=0, pad=1)
    colorbar.outline.set_visible(False)
    rw.panel(ax, panel_label, y=1.14)
    return matrix


def plot_fine_distance_map(fig: plt.Figure, ax: plt.Axes, label: str) -> None:
    data = fine_centroid_distance(step_deg=5.0)
    az = np.asarray(data["azimuth_deg"], float)
    el = np.asarray(data["elevation_deg"], float)
    distance = np.asarray(data["distance_from_full_manifold_centroid"], float)
    closed_az = np.r_[az, 360.0]
    closed_distance = np.column_stack([distance, distance[:, 0]])
    mesh = ax.pcolormesh(closed_az, el, closed_distance, cmap=RDM_CMAP, shading="nearest")
    style_map_axis(ax)
    ax.set_title("Optic-flow centroid distance", pad=8)
    cax = inset_axes(
        ax,
        width="32%",
        height="5%",
        loc="lower right",
        bbox_to_anchor=(0.0, 0.055, 1.0, 1.0),
        bbox_transform=ax.transAxes,
        borderpad=0.70,
    )
    bar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        ticks=[float(np.nanmin(distance)), float(np.nanmax(distance))],
    )
    bar.ax.set_xticklabels([f"{float(np.nanmin(distance)):.1f}", f"{float(np.nanmax(distance)):.1f}"])
    bar.outline.set_linewidth(0.7)
    bar.ax.tick_params(labelsize=7, length=2, pad=1)


def plot_mstd_density_map(fig: plt.Figure, ax: plt.Axes, label: str) -> None:
    z = dict(np.load(PUB / "optic_flow_3d_centroid_mstd_density_relationship.npz"))
    density = np.asarray(z["mstd_density_relative_to_spherical_mean"], float)
    azimuth_edges = np.arange(-22.5, 382.5 + 1e-6, 45.0)
    elevation_edges = np.asarray([-90.0, -67.5, -22.5, 22.5, 67.5, 90.0])
    mesh = ax.pcolormesh(
        azimuth_edges,
        elevation_edges,
        np.column_stack([density, density[:, 0]]),
        cmap=RDM_CMAP,
        norm=PowerNorm(gamma=0.55, vmin=0.0, vmax=float(np.max(density))),
        shading="flat",
    )
    style_map_axis(ax)
    ax.set_title("MSTd preferred-direction density", pad=8)
    cax = inset_axes(
        ax,
        width="32%",
        height="5%",
        loc="lower right",
        bbox_to_anchor=(0.0, 0.055, 1.0, 1.0),
        bbox_transform=ax.transAxes,
        borderpad=0.70,
    )
    bar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        ticks=[0, float(np.nanmax(density))],
    )
    bar.ax.set_xticklabels(["0", f"{float(np.nanmax(density)):.1f}"])
    bar.outline.set_linewidth(0.7)
    bar.ax.tick_params(labelsize=7, length=2, pad=1)


def plot_pooled_allocation(ax: plt.Axes, label: str) -> None:
    pooled_path = OUT / "optic_flow_centroid_distance_1d_2d_axis_ratio_with_pooled_mstd_density_pooled_density.csv"
    if not pooled_path.exists():
        rw.OUT = OUT
        rw.optic_flow_centroid_distance_1d_2d_and_axis_ratio(include_pooled_density=True)
    pooled = pd.read_csv(pooled_path)
    correlation_path = PUB / "optic_flow_3d_centroid_mstd_density_relationship_correlations.csv"
    correlations = pd.read_csv(correlation_path)
    nonpole = correlations.loc[correlations["comparison"].str.contains("Excluding elevation poles")].iloc[0]
    x = np.arange(len(pooled))
    y = pooled["relative_mstd_density"].to_numpy(float)
    lower = pooled["bootstrap_ci_low"].to_numpy(float)
    upper = pooled["bootstrap_ci_high"].to_numpy(float)
    ax.errorbar(
        x,
        y,
        yerr=np.vstack([y - lower, upper - y]),
        fmt="o",
        color="#2A7F62",
        ms=9,
        lw=2.6,
        capsize=6,
        capthick=2.0,
    )
    ax.axhline(1.0, color="0.55", ls="--", lw=1.5)
    y_max = max(2.35, 1.18 * float(np.max(upper)))
    ax.set(
        xlim=(-0.5, 2.5),
        ylim=(0, y_max),
        xticks=x,
        xticklabels=["Low", "Middle", "High"],
        xlabel="Optic flow centroid distance",
        ylabel="MSTd density",
    )
    p_value = float(nonpole["spearman_p"])
    p_text = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    ax.text(
        0.04,
        0.95,
        f"$r_{{\\mathrm{{Spearman}}}}$ = {float(nonpole['spearman_r']):.2f}\n{p_text}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.2,
        color="0.18",
    )
    ax.set_title("Preferred allocation by distance", pad=8)
    ax.set_box_aspect(1)
    rw.style_axis(ax)
    return nonpole.to_dict()


def plot_headingwise_allocation(ax: plt.Axes, label: str, *, show_fit: bool = True) -> dict:
    """Plot the revised Fig 7K-style heading-wise density/centroid relation."""
    geom = PUB / "geometry_revision"
    data_path = geom / "panel_data" / "fig7_v2_panels_i_k.csv"
    stats_path = geom / "stats" / "module_b_preferred_density_stats.csv"
    if not data_path.exists() or not stats_path.exists():
        raise FileNotFoundError(
            "Missing geometry revision Fig 7 panel data. Expected "
            f"{data_path} and {stats_path}."
        )
    den = pd.read_csv(data_path)
    den = den[
        (den["dataset"] == "MSTd 2006")
        & (den["condition"] == "MSTd 2006 unweighted")
    ].copy()
    stats = pd.read_csv(stats_path)
    row = stats[
        (stats["dataset"] == "MSTd 2006")
        & (stats["condition"] == "MSTd 2006 unweighted")
        & (stats["flow_model"] == "fov90")
        & (stats["kappa"] == 4)
    ].iloc[0]

    el_values = np.asarray(sorted(den["elevation_deg"].unique()), float)
    colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(el_values)))
    for elevation, color in zip(el_values, colors):
        sub = den[np.isclose(den["elevation_deg"], elevation)]
        ax.scatter(
            sub["flow_centroid_distance"],
            sub["density"],
            s=43,
            color=color,
            edgecolor="white",
            linewidth=0.6,
            alpha=0.95,
            label=f"{elevation:+.0f} deg",
        )

    if show_fit:
        x = den["flow_centroid_distance"].to_numpy(float)
        y = den["density"].to_numpy(float)
        coef = np.polyfit(x, y, deg=1)
        xfit = np.linspace(float(np.min(x)), float(np.max(x)), 100)
        ax.plot(xfit, np.polyval(coef, xfit), color="0.18", lw=2.0)

    p_value = float(row["rotation_p"])
    p_text = "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"
    ax.text(
        0.05,
        0.95,
        rf"$\rho$ = {float(row['spearman']):.2f}" + f"\n{p_text}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9.6,
        color="0.16",
    )
    ax.set_xlabel("Optic flow centroid distance")
    ax.set_ylabel("MSTd preferred-density")
    ax.set_title("Preferred density by geometry", pad=8)
    ax.legend(
        title="Elevation",
        frameon=False,
        fontsize=7.8,
        title_fontsize=8.4,
        loc="lower right",
        handletextpad=0.25,
        borderaxespad=0.1,
    )
    ax.set_box_aspect(1)
    rw.style_axis(ax)
    return {
        "comparison": "MSTd 2006 heading-wise preferred density vs fov90 centroid distance",
        "n_bins": int(len(den)),
        "n_neurons": int(row["n_neurons"]),
        "spearman_r": float(row["spearman"]),
        "spearman_p": float(row["rotation_p"]),
        "pearson_r": float(row["pearson"]),
        "spearman_bootstrap_ci_low": float(row["boot_low"]),
        "spearman_bootstrap_ci_high": float(row["boot_high"]),
        "panel_k_source": str(data_path),
    }


def heading_vectors(az_deg: np.ndarray, el_deg: np.ndarray) -> np.ndarray:
    """Heading unit vectors in the manuscript convention: 90 deg is forward."""
    az = np.deg2rad(np.asarray(az_deg, float))
    el = np.deg2rad(np.asarray(el_deg, float))
    return np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])


def axial_density(pref_vectors: np.ndarray, target_vectors: np.ndarray, kappa: float = 4.0) -> np.ndarray:
    """Axial spherical kernel density, matching the geometry-revision preferred-density analysis."""
    pref_vectors = np.asarray(pref_vectors, float)
    pref_vectors = pref_vectors[np.isfinite(pref_vectors).all(axis=1)]
    pref_norm = np.linalg.norm(pref_vectors, axis=1)
    pref_vectors = pref_vectors[pref_norm > 1e-12] / pref_norm[pref_norm > 1e-12, None]
    target_vectors = np.asarray(target_vectors, float)
    target_norm = np.linalg.norm(target_vectors, axis=1)
    target_vectors = target_vectors / np.maximum(target_norm[:, None], 1e-12)
    dots2 = np.einsum("ij,kj->ik", target_vectors, pref_vectors) ** 2
    return np.exp(float(kappa) * dots2).mean(axis=1)


def model_preferred_vectors_from_frame(model_key: str) -> np.ndarray:
    frame = rw.load_frames([model_key])[model_key]
    return heading_vectors(
        frame["PD_az_plot_deg"].to_numpy(float),
        frame["PD_el_plot_deg"].to_numpy(float),
    )


def plot_headingwise_allocation_with_macaque_model(
    ax: plt.Axes,
    label: str,
    *,
    model_key: str = "MacaqueFlow",
    model_label: str = "Macaque-statistics model",
) -> dict:
    """Panel K variant: MSTd and macaque-statistics model density colored by source."""
    geom = PUB / "geometry_revision"
    data_path = geom / "panel_data" / "fig7_v2_panels_i_k.csv"
    stats_path = geom / "stats" / "module_b_preferred_density_stats.csv"
    if not data_path.exists() or not stats_path.exists():
        raise FileNotFoundError(
            "Missing geometry revision Fig 7 panel data. Expected "
            f"{data_path} and {stats_path}."
        )

    mstd = pd.read_csv(data_path)
    mstd = mstd[
        (mstd["dataset"] == "MSTd 2006")
        & (mstd["condition"] == "MSTd 2006 unweighted")
    ].copy()
    mstd_stats = pd.read_csv(stats_path)
    mstd_row = mstd_stats[
        (mstd_stats["dataset"] == "MSTd 2006")
        & (mstd_stats["condition"] == "MSTd 2006 unweighted")
        & (mstd_stats["flow_model"] == "fov90")
        & (mstd_stats["kappa"] == 4)
    ].iloc[0]

    target_vectors = heading_vectors(mstd["azimuth_deg"].to_numpy(float), mstd["elevation_deg"].to_numpy(float))
    model_pref = model_preferred_vectors_from_frame(model_key)
    model_density = axial_density(model_pref, target_vectors, kappa=4.0)
    x = mstd["flow_centroid_distance"].to_numpy(float)
    jitter = 0.045 * (float(np.nanmax(x)) - float(np.nanmin(x)))
    x_mstd = x - jitter
    x_model = x + jitter

    mstd_color = "#4C78A8"
    model_color = "#D95F02"
    ax.scatter(
        x_mstd,
        mstd["density"].to_numpy(float),
        s=54,
        color=mstd_color,
        edgecolor="white",
        linewidth=0.75,
        alpha=0.74,
        label="MSTd population",
    )
    ax.scatter(
        x_model,
        model_density,
        s=58,
        marker="s",
        color=model_color,
        edgecolor="white",
        linewidth=0.75,
        alpha=0.72,
        label=model_label,
    )

    model_spear = spearmanr(model_density, x)
    model_pear = np.corrcoef(model_density, x)[0, 1]
    mstd_p = float(mstd_row["rotation_p"])
    mstd_p_text = "p < 0.001" if mstd_p < 0.001 else f"p = {mstd_p:.3f}"
    model_p = float(model_spear.pvalue)
    model_p_text = "p < 0.001" if model_p < 0.001 else f"p = {model_p:.3f}"
    ax.text(
        0.05,
        0.965,
        rf"MSTd population: $\rho$ = {float(mstd_row['spearman']):.2f}, {mstd_p_text}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.7,
        color=mstd_color,
    )
    ax.text(
        0.05,
        0.895,
        rf"Macaque-stat model: $\rho$ = {float(model_spear.statistic):.2f}, {model_p_text}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.7,
        color=model_color,
    )
    ax.set_xlabel("Optic flow centroid distance")
    ax.set_ylabel("Preferred-density")
    ax.set_title("Preferred density by geometry", pad=8)
    ax.legend(
        frameon=False,
        fontsize=8.2,
        loc="upper left",
        bbox_to_anchor=(0.05, 0.805),
        handletextpad=0.25,
        borderaxespad=0.1,
    )
    ax.set_box_aspect(1)
    rw.style_axis(ax)

    panel_data = mstd[["azimuth_deg", "elevation_deg", "flow_centroid_distance", "density"]].copy()
    panel_data = panel_data.rename(columns={"density": "mstd_density"})
    panel_data["macaque_model_density"] = model_density
    panel_data.to_csv(
        OUT / "figure6_panel_k_mstd_and_macaque_model_headingwise_density.csv",
        index=False,
    )
    return {
        "comparison": "MSTd 2006 and Macaque-statistics model heading-wise preferred density vs fov90 centroid distance",
        "n_bins": int(len(mstd)),
        "mstd_n_neurons": int(mstd_row["n_neurons"]),
        "mstd_spearman_r": float(mstd_row["spearman"]),
        "mstd_spearman_p": float(mstd_row["rotation_p"]),
        "mstd_pearson_r": float(mstd_row["pearson"]),
        "mstd_spearman_bootstrap_ci_low": float(mstd_row["boot_low"]),
        "mstd_spearman_bootstrap_ci_high": float(mstd_row["boot_high"]),
        "macaque_model_n_units": int(np.isfinite(model_pref).all(axis=1).sum()),
        "macaque_model_spearman_r": float(model_spear.statistic),
        "macaque_model_spearman_p": model_p,
        "macaque_model_pearson_r": float(model_pear),
        "panel_k_source": str(data_path),
        "panel_k_model_key": model_key,
    }


def plot_headingwise_allocation_with_macaque_model_broken(
    fig: plt.Figure,
    slot,
    label: str,
    *,
    model_key: str = "MacaqueFlow",
    model_label: str = "Macaque-statistics model",
) -> dict:
    """Broken-y version of the heading-wise allocation panel with the model overlay."""
    geom = PUB / "geometry_revision"
    data_path = geom / "panel_data" / "fig7_v2_panels_i_k.csv"
    stats_path = geom / "stats" / "module_b_preferred_density_stats.csv"
    if not data_path.exists() or not stats_path.exists():
        raise FileNotFoundError(
            "Missing geometry revision Fig 7 panel data. Expected "
            f"{data_path} and {stats_path}."
        )

    mstd = pd.read_csv(data_path)
    mstd = mstd[
        (mstd["dataset"] == "MSTd 2006")
        & (mstd["condition"] == "MSTd 2006 unweighted")
    ].copy()
    mstd_stats = pd.read_csv(stats_path)
    mstd_row = mstd_stats[
        (mstd_stats["dataset"] == "MSTd 2006")
        & (mstd_stats["condition"] == "MSTd 2006 unweighted")
        & (mstd_stats["flow_model"] == "fov90")
        & (mstd_stats["kappa"] == 4)
    ].iloc[0]

    target_vectors = heading_vectors(mstd["azimuth_deg"].to_numpy(float), mstd["elevation_deg"].to_numpy(float))
    model_pref = model_preferred_vectors_from_frame(model_key)
    model_density = axial_density(model_pref, target_vectors, kappa=4.0)
    x = mstd["flow_centroid_distance"].to_numpy(float)
    jitter = 0.045 * (float(np.nanmax(x)) - float(np.nanmin(x)))
    x_mstd = x - jitter
    x_model = x + jitter
    mstd_y = mstd["density"].to_numpy(float)

    model_spear = spearmanr(model_density, x)
    model_pear = np.corrcoef(model_density, x)[0, 1]
    mstd_p = float(mstd_row["rotation_p"])
    mstd_p_text = "p < 0.001" if mstd_p < 0.001 else f"p = {mstd_p:.3f}"
    model_p = float(model_spear.pvalue)
    model_p_text = "p < 0.001" if model_p < 0.001 else f"p = {model_p:.3f}"

    broken = slot.subgridspec(2, 1, height_ratios=[0.34, 1.0], hspace=0.055)
    ax_top = fig.add_subplot(broken[0, 0])
    ax_bottom = fig.add_subplot(broken[1, 0], sharex=ax_top)
    axes = (ax_top, ax_bottom)

    mstd_color = "#4C78A8"
    model_color = "#D95F02"
    for ax in axes:
        ax.scatter(
            x_mstd,
            mstd_y,
            s=57,
            color=mstd_color,
            edgecolor="white",
            linewidth=0.75,
            alpha=0.74,
            label="MSTd population",
        )
        ax.scatter(
            x_model,
            model_density,
            s=61,
            marker="s",
            color=model_color,
            edgecolor="white",
            linewidth=0.75,
            alpha=0.72,
            label=model_label,
        )

    bottom_upper = max(14.2, 1.08 * float(np.nanmax(mstd_y)))
    top_lower = max(bottom_upper + 6.0, 0.86 * float(np.nanmax(model_density)))
    top_upper = 1.08 * float(np.nanmax(model_density))
    ax_bottom.set_ylim(0.0, bottom_upper)
    ax_top.set_ylim(top_lower, top_upper)
    ax_top.tick_params(labelbottom=False, bottom=False)
    ax_bottom.set_xlabel("Optic flow centroid distance")
    ax_bottom.set_ylabel("Preferred-density")
    ax_top.set_title("Preferred density by geometry", pad=8)

    ax_top.text(
        0.04,
        0.92,
        rf"MSTd: $\rho$ = {float(mstd_row['spearman']):.2f}, {mstd_p_text}"
        + "\n"
        + rf"Macaque-stat: $\rho$ = {float(model_spear.statistic):.2f}, {model_p_text}",
        transform=ax_top.transAxes,
        ha="left",
        va="top",
        fontsize=8.4,
        color="0.16",
    )
    ax_bottom.legend(
        frameon=False,
        fontsize=8.2,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.98),
        handletextpad=0.25,
        borderaxespad=0.1,
    )

    for ax in axes:
        rw.style_axis(ax)
        ax.spines["right"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_bottom.spines["top"].set_visible(False)
    ax_top.spines["left"].set_visible(True)
    ax_bottom.spines["left"].set_visible(True)
    ax_bottom.spines["bottom"].set_visible(True)

    d = 0.018
    kwargs = dict(color="0.18", clip_on=False, lw=1.2)
    ax_top.plot((-d, +d), (-d, +d), transform=ax_top.transAxes, **kwargs)
    ax_top.plot((1 - d, 1 + d), (-d, +d), transform=ax_top.transAxes, **kwargs)
    ax_bottom.plot((-d, +d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)
    ax_bottom.plot((1 - d, 1 + d), (1 - d, 1 + d), transform=ax_bottom.transAxes, **kwargs)

    panel_data = mstd[["azimuth_deg", "elevation_deg", "flow_centroid_distance", "density"]].copy()
    panel_data = panel_data.rename(columns={"density": "mstd_density"})
    panel_data["macaque_model_density"] = model_density
    panel_data.to_csv(
        OUT / "figure6_split_panel_k_mstd_and_macaque_model_headingwise_density.csv",
        index=False,
    )
    return {
        "comparison": "MSTd 2006 and Macaque-statistics model heading-wise preferred density vs fov90 centroid distance",
        "n_bins": int(len(mstd)),
        "mstd_n_neurons": int(mstd_row["n_neurons"]),
        "mstd_spearman_r": float(mstd_row["spearman"]),
        "mstd_spearman_p": float(mstd_row["rotation_p"]),
        "mstd_pearson_r": float(mstd_row["pearson"]),
        "mstd_spearman_bootstrap_ci_low": float(mstd_row["boot_low"]),
        "mstd_spearman_bootstrap_ci_high": float(mstd_row["boot_high"]),
        "macaque_model_n_units": int(np.isfinite(model_pref).all(axis=1).sum()),
        "macaque_model_spearman_r": float(model_spear.statistic),
        "macaque_model_spearman_p": model_p,
        "macaque_model_pearson_r": float(model_pear),
        "panel_k_source": str(data_path),
        "panel_k_model_key": model_key,
        "y_break_bottom_upper": float(bottom_upper),
        "y_break_top_lower": float(top_lower),
        "y_break_top_upper": float(top_upper),
    }


def rdm_cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError(f"RDM shape mismatch: {a.shape} vs {b.shape}")
    tri = np.triu_indices(a.shape[0], k=1) if a.ndim == 2 and a.shape[0] == a.shape[1] else None
    av = a[tri] if tri is not None else a.ravel()
    bv = b[tri] if tri is not None else b.ravel()
    ok = np.isfinite(av) & np.isfinite(bv)
    av = av[ok]
    bv = bv[ok]
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    return float(1.0 - np.dot(av, bv) / denom) if denom > 0 else float("nan")


def model_mstd_rdm_distance_values(model_key: str, elevations: tuple[int, int] = (0, 45)) -> np.ndarray:
    model_rdms = [rw.load_rdm_summary(PUB, model_key, elevation)["RDM"] for elevation in elevations]
    mstd_rdms = [rw.load_rdm_summary(PUB, "RealMSTd", elevation)["RDM"] for elevation in elevations]
    return np.array(
        [[rdm_cosine_distance(model_rdm, mstd_rdm) for mstd_rdm in mstd_rdms] for model_rdm in model_rdms],
        float,
    )


def fullgrid_slice_rdm_distance_values(
    model_key: str,
    *,
    metric: str,
    elevations: tuple[float, float] = (0.0, 45.0),
) -> np.ndarray:
    key_map = {
        "NormUniformFlow": "RDM_UniformmL2",
        "MacaqueFlow": "RDM_Macaque",
        "Macaque": "RDM_Macaque",
        "UnnormUniformFlow": "RDM_Uniform",
    }
    if model_key not in key_map:
        raise ValueError(f"No full-grid RDM mapping for {model_key!r}")
    z = np.load(PUB / "mstd_grid_rdm_four_representations.npz", allow_pickle=False)
    stim_el = np.asarray(z["stim_el"], float)
    model_full = np.asarray(z[key_map[model_key]], float)
    mstd_full = np.asarray(z["RDM_MSTd_neurons"], float)
    values = np.zeros((len(elevations), len(elevations)), dtype=float)
    for row, model_elevation in enumerate(elevations):
        model_idx = np.where(np.isclose(stim_el, float(model_elevation)))[0]
        model_slice = model_full[np.ix_(model_idx, model_idx)]
        model_vec = rw.upper_triangle_vector(model_slice)
        for col, mstd_elevation in enumerate(elevations):
            mstd_idx = np.where(np.isclose(stim_el, float(mstd_elevation)))[0]
            mstd_slice = mstd_full[np.ix_(mstd_idx, mstd_idx)]
            mstd_vec = rw.upper_triangle_vector(mstd_slice)
            ok = np.isfinite(model_vec) & np.isfinite(mstd_vec)
            a = model_vec[ok]
            b = mstd_vec[ok]
            if metric == "cosine":
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                values[row, col] = 1.0 - float(np.dot(a, b) / denom) if denom > 0 else np.nan
            elif metric == "raw_euclidean":
                values[row, col] = float(np.linalg.norm(a - b))
            elif metric == "zscored_euclidean":
                az = (a - np.mean(a)) / max(np.std(a, ddof=1), 1e-12)
                bz = (b - np.mean(b)) / max(np.std(b, ddof=1), 1e-12)
                values[row, col] = float(np.linalg.norm(az - bz))
            else:
                raise ValueError(f"Unknown full-grid distance metric {metric!r}")
    return values


def plot_rdm_distance_matrix(
    fig: plt.Figure,
    ax: plt.Axes,
    label: str,
    *,
    model_key: str = "NormUniformFlow",
    model_label: str = "Uniform-L2",
    metric: str = "zscored_euclidean",
) -> pd.DataFrame:
    if metric == "zscored_euclidean":
        matrix = pd.read_csv(OUT / "rdm_0_45_zscored_euclidean_distance_matrix.csv", index_col=0)
        row_labels = [f"{model_label} 0 deg", f"{model_label} +45 deg"]
        col_labels = ["MSTd 0 deg", "MSTd +45 deg"]
        values = np.array([[matrix.loc[r, c] for c in col_labels] for r in row_labels], float)
        title = f"{model_label} vs MSTd RDM distance"
        value_column = "zscored_euclidean_distance"
        cmap = "magma_r"
    elif metric == "cosine":
        row_labels = [f"{model_label} 0 deg", f"{model_label} +45 deg"]
        col_labels = ["MSTd 0 deg", "MSTd +45 deg"]
        values = model_mstd_rdm_distance_values(model_key)
        title = f"{model_label} vs MSTd cosine distance"
        value_column = "cosine_distance"
        cmap = "magma_r"
    elif metric == "fullgrid_cosine":
        row_labels = [f"{model_label} 0 deg", f"{model_label} +45 deg"]
        col_labels = ["MSTd 0 deg", "MSTd +45 deg"]
        values = fullgrid_slice_rdm_distance_values(model_key, metric="cosine")
        title = f"{model_label} vs MSTd cosine distance"
        value_column = "fullgrid_slice_cosine_distance"
        cmap = "magma_r"
    elif metric == "fullgrid_raw_euclidean":
        row_labels = [f"{model_label} 0 deg", f"{model_label} +45 deg"]
        col_labels = ["MSTd 0 deg", "MSTd +45 deg"]
        values = fullgrid_slice_rdm_distance_values(model_key, metric="raw_euclidean")
        title = f"{model_label} vs MSTd Euclidean distance"
        value_column = "fullgrid_slice_raw_euclidean_distance"
        cmap = "magma_r"
    elif metric == "fullgrid_zscored_euclidean":
        row_labels = [f"{model_label} 0 deg", f"{model_label} +45 deg"]
        col_labels = ["MSTd 0 deg", "MSTd +45 deg"]
        values = fullgrid_slice_rdm_distance_values(model_key, metric="zscored_euclidean")
        title = f"{model_label} vs MSTd Euclidean distance"
        value_column = "fullgrid_slice_zscored_euclidean_distance"
        cmap = "magma_r"
    else:
        raise ValueError(f"Unknown RDM distance metric {metric!r}")
    im = ax.imshow(values, cmap=cmap, vmin=0.0, vmax=float(np.nanmax(values)))
    ax.set_title(title, pad=8)
    ax.set_xticks([0, 1], ["MSTd\n0 deg", "MSTd\n+45 deg"])
    ax.set_yticks([0, 1], [f"{model_label}\n0 deg", f"{model_label}\n+45 deg"])
    ax.xaxis.tick_top()
    ax.tick_params(axis="both", labelsize=10.5, length=0, pad=5)
    threshold = 0.62 * float(np.nanmax(values))
    rows = []
    for i, row_label in enumerate(row_labels):
        for j, col_label in enumerate(col_labels):
            value = float(values[i, j])
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=13.5,
                    color="white" if value > threshold else "black")
            rows.append({
                "model_elevation": row_label,
                "mstd_elevation": col_label,
                value_column: value,
                "metric": metric,
                "model_key": model_key,
            })
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 2, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.8)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
        spine.set_color("0.25")
    ax.set_box_aspect(1.0)
    cax = inset_axes(ax, width="5%", height="76%", loc="center right", borderpad=-1.75)
    cb = fig.colorbar(im, cax=cax, orientation="vertical", ticks=[0, float(np.nanmax(values))])
    cb.ax.set_yticklabels(["0", f"{float(np.nanmax(values)):.2f}"])
    cb.ax.tick_params(labelsize=8, length=0, pad=1)
    cb.outline.set_visible(False)
    return pd.DataFrame(rows)


def make_figure(
    *,
    stem: str = "figure6_fullspace_rdms_with_similarity_and_geometry",
    panel_l_model_key: str = "NormUniformFlow",
    panel_l_model_label: str = "Uniform-L2",
    panel_l_metric: str = "zscored_euclidean",
    panel_h_mode: str = "bar",
    panel_k_mode: str = "pooled",
    panel_h_vmin: float = 0.90,
    panel_h_vmax: float = 1.0,
) -> None:
    rw.setup_style()
    fig = plt.figure(figsize=(16.3, 10.95))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.80], hspace=0.14)

    top = outer[0].subgridspec(1, 2, width_ratios=[4.8, 1.7], wspace=0.24)
    rdm_grid = top[0, 0].subgridspec(2, 8, hspace=0.32, wspace=0.48)
    rdm_slots = [
        rdm_grid[0, 1:3],
        rdm_grid[0, 3:5],
        rdm_grid[0, 5:7],
        rdm_grid[1, 0:2],
        rdm_grid[1, 2:4],
        rdm_grid[1, 4:6],
        rdm_grid[1, 6:8],
    ]
    rdm_panels = load_rdm_panels()
    rdm_axes = []
    for index, (name, matrix) in enumerate(rdm_panels):
        ax = fig.add_subplot(rdm_slots[index])
        plot_rdm_panel(fig, ax, name, matrix, chr(ord("A") + index), show_ylabel=index in (0, 3))
        rdm_axes.append(ax)

    correlation_grid = top[0, 1].subgridspec(3, 1, height_ratios=[1, 2, 1], hspace=0)
    panel_h_table = None
    if panel_h_mode == "bar":
        plot_similarity(fig.add_subplot(correlation_grid[1, 0]))
    elif panel_h_mode == "heatmap":
        panel_h_table = plot_pairwise_rdm_similarity_heatmap(
            fig,
            fig.add_subplot(correlation_grid[1, 0]),
            rdm_panels,
            vmin=panel_h_vmin,
            vmax=panel_h_vmax,
        )
    else:
        raise ValueError(f"Unknown panel_h_mode {panel_h_mode!r}")

    bottom = outer[1].subgridspec(1, 4, width_ratios=[1.16, 1.16, 1.00, 1.04], wspace=0.31)
    bottom_axes = [
        fig.add_subplot(bottom[0, 0]),
        fig.add_subplot(bottom[0, 1]),
        fig.add_subplot(bottom[0, 2]),
        fig.add_subplot(bottom[0, 3]),
    ]
    plot_fine_distance_map(fig, bottom_axes[0], "I")
    plot_mstd_density_map(fig, bottom_axes[1], "J")
    if panel_k_mode == "pooled":
        panel_k_stats = plot_pooled_allocation(bottom_axes[2], "K")
    elif panel_k_mode == "headingwise":
        panel_k_stats = plot_headingwise_allocation(bottom_axes[2], "K")
    else:
        raise ValueError(f"Unknown panel_k_mode {panel_k_mode!r}")
    tile_data = plot_rdm_distance_matrix(
        fig,
        bottom_axes[3],
        "L",
        model_key=panel_l_model_key,
        model_label=panel_l_model_label,
        metric=panel_l_metric,
    )

    fig.subplots_adjust(left=0.055, right=0.987, bottom=0.072, top=0.965)
    # Fine tune the lower row so map, trend, and distance-matrix titles align visually.
    pos_k = bottom_axes[2].get_position()
    bottom_axes[2].set_position([pos_k.x0, pos_k.y0 + 0.018, pos_k.width, pos_k.height])
    pos_l = bottom_axes[3].get_position()
    shrink_l = 0.92
    new_w = pos_l.width * shrink_l
    new_h = pos_l.height * shrink_l
    bottom_axes[3].set_position([
        pos_l.x0 + (pos_l.width - new_w) / 2,
        pos_l.y0,
        new_w,
        new_h,
    ])
    for label, ax in zip("ABCDEFG", rdm_axes):
        pos = ax.get_position()
        row = 0 if label in "ABC" else 1
        fig.text(
            pos.x0 - 0.012,
            pos.y1 + (0.038 if row == 0 else 0.023),
            label,
            fontsize=17,
            fontweight="bold",
            va="top",
            ha="left",
        )
    bottom_label_y = max(ax.get_position().y1 for ax in bottom_axes) + 0.030
    for label, ax in zip("IJKL", bottom_axes):
        pos = ax.get_position()
        x_offset = -0.055 if label == "L" else -0.043
        fig.text(
            pos.x0 + x_offset,
            bottom_label_y,
            label,
            fontsize=17,
            fontweight="bold",
            va="top",
            ha="left",
        )
    base = save(fig, stem)
    if panel_h_table is not None:
        panel_h_table.to_csv(base.with_name(base.name + "_panel_h_pairwise_rdm_similarity.csv"))
    tile_data.to_csv(base.with_name(base.name + "_panel_l_rdm_distances.csv"), index=False)
    pd.DataFrame([panel_k_stats]).to_csv(base.with_name(base.name + "_panel_k_density_distance_stats.csv"), index=False)
    fine = fine_centroid_distance(step_deg=5.0)
    distance_columns = [
        column for column in tile_data.columns
        if column.endswith("_distance") or column.endswith("_euclidean_distance")
    ]
    if len(distance_columns) != 1:
        raise ValueError(f"Could not identify unique Panel L distance column: {distance_columns}")
    distance_column = distance_columns[0]
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        fine_centroid_azimuth_deg=fine["azimuth_deg"],
        fine_centroid_elevation_deg=fine["elevation_deg"],
        fine_centroid_distance=fine["distance_from_full_manifold_centroid"],
        panel_l_rdm_distance=tile_data[distance_column].to_numpy(float),
        panel_l_metric=np.asarray(panel_l_metric),
        panel_l_model_key=np.asarray(panel_l_model_key),
        panel_k_spearman_r=np.asarray(float(panel_k_stats["spearman_r"])),
        panel_k_spearman_p=np.asarray(float(panel_k_stats["spearman_p"])),
        panel_k_n_bins=np.asarray(int(panel_k_stats["n_bins"])),
    )
    print(f"[saved] {base.with_suffix('.png')}")


def make_three_row_rdm_heatmap_figure(
    *,
    stem: str = "figure6_fullspace_rdms_with_similarity_and_geometry_fullgrid_uniform_l2_zscored_euclidean_panelL_pairwiseH_vmin08_three_row",
    panel_l_model_key: str = "NormUniformFlow",
    panel_l_model_label: str = "Uniform-L2",
    panel_l_metric: str = "fullgrid_zscored_euclidean",
    panel_h_vmin: float = 0.80,
    panel_h_vmax: float = 1.0,
    panel_k_mode: str = "pooled",
    panel_k_show_fit: bool = True,
) -> None:
    """Larger Figure 6 variant with 2D RDMs arranged across three rows."""
    rw.setup_style()
    fig = plt.figure(figsize=(18.8, 12.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.22, 0.78], hspace=0.15)

    top = outer[0].subgridspec(1, 2, width_ratios=[5.35, 2.15], wspace=0.22)
    rdm_grid = top[0, 0].subgridspec(3, 8, hspace=0.42, wspace=0.44)
    z = np.load(PUB / "mstd_grid_rdm_four_representations.npz")
    noise = np.load(PUB / "fullspace_rdm_downsampled__Model_MSTd_Noise_Flow.npz")["RDM"]
    rdm_panels = [
        ("Optic flow", z["RDM_Optic_flow"], rdm_grid[0, 2:4], True),
        ("MSTd neurons", z["RDM_MSTd_neurons"], rdm_grid[0, 4:6], False),
        ("Model MT", z["RDM_MT"], rdm_grid[1, 3:5], True),
        ("Uniform-L2", z["RDM_UniformmL2"], rdm_grid[2, 0:2], True),
        ("Uniform", z["RDM_Uniform"], rdm_grid[2, 2:4], False),
        ("Macaque", z["RDM_Macaque"], rdm_grid[2, 4:6], False),
        ("Noise", noise, rdm_grid[2, 6:8], False),
    ]
    rdm_axes = []
    for index, (name, matrix, slot, show_ylabel) in enumerate(rdm_panels):
        ax = fig.add_subplot(slot)
        plot_rdm_panel(fig, ax, name, matrix, chr(ord("A") + index), show_ylabel=show_ylabel)
        rdm_axes.append(ax)

    heatmap_ax = fig.add_subplot(top[0, 1])
    panel_h_table = plot_pairwise_rdm_similarity_heatmap(
        fig,
        heatmap_ax,
        [(name, matrix) for name, matrix, _slot, _show_ylabel in rdm_panels],
        vmin=panel_h_vmin,
        vmax=panel_h_vmax,
    )

    bottom = outer[1].subgridspec(1, 4, width_ratios=[1.16, 1.16, 1.00, 1.04], wspace=0.34)
    bottom_axes = [
        fig.add_subplot(bottom[0, 0]),
        fig.add_subplot(bottom[0, 1]),
        fig.add_subplot(bottom[0, 2]),
        fig.add_subplot(bottom[0, 3]),
    ]
    plot_fine_distance_map(fig, bottom_axes[0], "I")
    plot_mstd_density_map(fig, bottom_axes[1], "J")
    if panel_k_mode == "pooled":
        panel_k_stats = plot_pooled_allocation(bottom_axes[2], "K")
    elif panel_k_mode == "headingwise":
        panel_k_stats = plot_headingwise_allocation(bottom_axes[2], "K", show_fit=panel_k_show_fit)
    elif panel_k_mode == "headingwise_macaque_model":
        panel_k_stats = plot_headingwise_allocation_with_macaque_model(bottom_axes[2], "K")
    else:
        raise ValueError(f"Unknown panel_k_mode {panel_k_mode!r}")
    tile_data = plot_rdm_distance_matrix(
        fig,
        bottom_axes[3],
        "L",
        model_key=panel_l_model_key,
        model_label=panel_l_model_label,
        metric=panel_l_metric,
    )

    fig.subplots_adjust(left=0.052, right=0.985, bottom=0.063, top=0.966)
    for label, ax in zip("ABCDEFG", rdm_axes):
        pos = ax.get_position()
        fig.text(
            pos.x0 - 0.012,
            pos.y1 + 0.020,
            label,
            fontsize=17,
            fontweight="bold",
            va="top",
            ha="left",
        )
    bottom_label_y = max(ax.get_position().y1 for ax in bottom_axes) + 0.030
    for label, ax in zip("IJKL", bottom_axes):
        pos = ax.get_position()
        x_offset = -0.055 if label == "L" else -0.043
        fig.text(
            pos.x0 + x_offset,
            bottom_label_y,
            label,
            fontsize=17,
            fontweight="bold",
            va="top",
            ha="left",
        )

    base = save(fig, stem)
    panel_h_table.to_csv(base.with_name(base.name + "_panel_h_pairwise_rdm_similarity.csv"))
    tile_data.to_csv(base.with_name(base.name + "_panel_l_rdm_distances.csv"), index=False)
    pd.DataFrame([panel_k_stats]).to_csv(base.with_name(base.name + "_panel_k_density_distance_stats.csv"), index=False)
    fine = fine_centroid_distance(step_deg=5.0)
    distance_columns = [
        column for column in tile_data.columns
        if column.endswith("_distance") or column.endswith("_euclidean_distance")
    ]
    if len(distance_columns) != 1:
        raise ValueError(f"Could not identify unique Panel L distance column: {distance_columns}")
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        fine_centroid_azimuth_deg=fine["azimuth_deg"],
        fine_centroid_elevation_deg=fine["elevation_deg"],
        fine_centroid_distance=fine["distance_from_full_manifold_centroid"],
        panel_l_rdm_distance=tile_data[distance_columns[0]].to_numpy(float),
        panel_l_metric=np.asarray(panel_l_metric),
        panel_l_model_key=np.asarray(panel_l_model_key),
        panel_h_similarity=panel_h_table.to_numpy(float),
        panel_h_labels=np.asarray(panel_h_table.index.to_list()),
        panel_h_vmin=np.asarray(panel_h_vmin),
        panel_h_vmax=np.asarray(panel_h_vmax),
        panel_k_spearman_r=np.asarray(float(panel_k_stats.get("spearman_r", panel_k_stats.get("mstd_spearman_r", np.nan)))),
        panel_k_spearman_p=np.asarray(float(panel_k_stats.get("spearman_p", panel_k_stats.get("mstd_spearman_p", np.nan)))),
        panel_k_macaque_model_spearman_r=np.asarray(float(panel_k_stats.get("macaque_model_spearman_r", np.nan))),
        panel_k_macaque_model_spearman_p=np.asarray(float(panel_k_stats.get("macaque_model_spearman_p", np.nan))),
        panel_k_n_bins=np.asarray(int(panel_k_stats["n_bins"])),
    )
    print(f"[saved] {base.with_suffix('.png')}")


def make_no_mt_rdm_heatmap_figure(
    *,
    stem: str = "figure6_fullspace_rdms_with_similarity_and_geometry_fullgrid_uniform_l2_zscored_euclidean_panelL_pairwiseH_vmin08_no_mt",
    panel_l_model_key: str = "NormUniformFlow",
    panel_l_model_label: str = "Uniform-L2",
    panel_l_metric: str = "fullgrid_zscored_euclidean",
    panel_h_vmin: float = 0.80,
    panel_h_vmax: float = 1.0,
    panel_k_mode: str = "pooled",
    large_top: bool = False,
    panel_k_show_fit: bool = True,
) -> None:
    """Figure 6 variant without Model MT in the full-space RDM block."""
    rw.setup_style()
    fig = plt.figure(figsize=(19.2, 12.2) if large_top else (18.6, 11.9))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.24, 0.82] if large_top else [1.12, 0.88], hspace=0.14)

    top = outer[0].subgridspec(1, 2, width_ratios=[5.15, 2.08], wspace=0.23)
    rdm_grid = top[0, 0].subgridspec(
        2,
        8,
        height_ratios=[1.55, 1.0] if large_top else [1.16, 1.0],
        hspace=0.32 if large_top else 0.40,
        wspace=0.42 if large_top else 0.46,
    )
    z = np.load(PUB / "mstd_grid_rdm_four_representations.npz")
    noise = np.load(PUB / "fullspace_rdm_downsampled__Model_MSTd_Noise_Flow.npz")["RDM"]
    if large_top:
        rdm_panels = [
            ("Optic flow", z["RDM_Optic_flow"], rdm_grid[0, 0:4], True),
            ("MSTd neurons", z["RDM_MSTd_neurons"], rdm_grid[0, 4:8], False),
            ("Uniform-L2", z["RDM_UniformmL2"], rdm_grid[1, 0:2], True),
            ("Uniform", z["RDM_Uniform"], rdm_grid[1, 2:4], False),
            ("Macaque", z["RDM_Macaque"], rdm_grid[1, 4:6], False),
            ("Noise", noise, rdm_grid[1, 6:8], False),
        ]
    else:
        rdm_panels = [
            ("Optic flow", z["RDM_Optic_flow"], rdm_grid[0, 0:3], True),
            ("MSTd neurons", z["RDM_MSTd_neurons"], rdm_grid[0, 5:8], False),
            ("Uniform-L2", z["RDM_UniformmL2"], rdm_grid[1, 0:2], True),
            ("Uniform", z["RDM_Uniform"], rdm_grid[1, 2:4], False),
            ("Macaque", z["RDM_Macaque"], rdm_grid[1, 4:6], False),
            ("Noise", noise, rdm_grid[1, 6:8], False),
        ]
    rdm_axes = []
    for index, (name, matrix, slot, show_ylabel) in enumerate(rdm_panels):
        ax = fig.add_subplot(slot)
        plot_rdm_panel(fig, ax, name, matrix, chr(ord("A") + index), show_ylabel=show_ylabel)
        rdm_axes.append(ax)

    heatmap_ax = fig.add_subplot(top[0, 1])
    panel_h_table = plot_pairwise_rdm_similarity_heatmap(
        fig,
        heatmap_ax,
        [(name, matrix) for name, matrix, _slot, _show_ylabel in rdm_panels],
        vmin=panel_h_vmin,
        vmax=panel_h_vmax,
    )

    bottom = outer[1].subgridspec(1, 4, width_ratios=[1.16, 1.16, 1.00, 1.04], wspace=0.34)
    bottom_axes = [
        fig.add_subplot(bottom[0, 0]),
        fig.add_subplot(bottom[0, 1]),
        fig.add_subplot(bottom[0, 2]),
        fig.add_subplot(bottom[0, 3]),
    ]
    plot_fine_distance_map(fig, bottom_axes[0], "I")
    plot_mstd_density_map(fig, bottom_axes[1], "J")
    if panel_k_mode == "pooled":
        panel_k_stats = plot_pooled_allocation(bottom_axes[2], "K")
    elif panel_k_mode == "headingwise":
        panel_k_stats = plot_headingwise_allocation(bottom_axes[2], "K", show_fit=panel_k_show_fit)
    elif panel_k_mode == "headingwise_macaque_model":
        panel_k_stats = plot_headingwise_allocation_with_macaque_model(bottom_axes[2], "K")
    else:
        raise ValueError(f"Unknown panel_k_mode {panel_k_mode!r}")
    tile_data = plot_rdm_distance_matrix(
        fig,
        bottom_axes[3],
        "L",
        model_key=panel_l_model_key,
        model_label=panel_l_model_label,
        metric=panel_l_metric,
    )

    fig.subplots_adjust(left=0.052, right=0.985, bottom=0.064, top=0.964)
    for label, ax in zip("ABCDEF", rdm_axes):
        pos = ax.get_position()
        fig.text(
            pos.x0 - 0.012,
            pos.y1 + 0.026,
            label,
            fontsize=17,
            fontweight="bold",
            va="top",
            ha="left",
        )
    bottom_label_y = max(ax.get_position().y1 for ax in bottom_axes) + 0.030
    for label, ax in zip("IJKL", bottom_axes):
        pos = ax.get_position()
        x_offset = -0.055 if label == "L" else -0.043
        fig.text(
            pos.x0 + x_offset,
            bottom_label_y,
            label,
            fontsize=17,
            fontweight="bold",
            va="top",
            ha="left",
        )

    base = save(fig, stem)
    panel_h_table.to_csv(base.with_name(base.name + "_panel_h_pairwise_rdm_similarity.csv"))
    tile_data.to_csv(base.with_name(base.name + "_panel_l_rdm_distances.csv"), index=False)
    pd.DataFrame([panel_k_stats]).to_csv(base.with_name(base.name + "_panel_k_density_distance_stats.csv"), index=False)
    fine = fine_centroid_distance(step_deg=5.0)
    distance_columns = [
        column for column in tile_data.columns
        if column.endswith("_distance") or column.endswith("_euclidean_distance")
    ]
    if len(distance_columns) != 1:
        raise ValueError(f"Could not identify unique Panel L distance column: {distance_columns}")
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        fine_centroid_azimuth_deg=fine["azimuth_deg"],
        fine_centroid_elevation_deg=fine["elevation_deg"],
        fine_centroid_distance=fine["distance_from_full_manifold_centroid"],
        panel_l_rdm_distance=tile_data[distance_columns[0]].to_numpy(float),
        panel_l_metric=np.asarray(panel_l_metric),
        panel_l_model_key=np.asarray(panel_l_model_key),
        panel_h_similarity=panel_h_table.to_numpy(float),
        panel_h_labels=np.asarray(panel_h_table.index.to_list()),
        panel_h_vmin=np.asarray(panel_h_vmin),
        panel_h_vmax=np.asarray(panel_h_vmax),
        panel_k_spearman_r=np.asarray(float(panel_k_stats.get("spearman_r", panel_k_stats.get("mstd_spearman_r", np.nan)))),
        panel_k_spearman_p=np.asarray(float(panel_k_stats.get("spearman_p", panel_k_stats.get("mstd_spearman_p", np.nan)))),
        panel_k_macaque_model_spearman_r=np.asarray(float(panel_k_stats.get("macaque_model_spearman_r", np.nan))),
        panel_k_macaque_model_spearman_p=np.asarray(float(panel_k_stats.get("macaque_model_spearman_p", np.nan))),
        panel_k_n_bins=np.asarray(int(panel_k_stats["n_bins"])),
    )
    print(f"[saved] {base.with_suffix('.png')}")


def make_split_top_rdm_similarity_figure(
    *,
    stem: str = (
        "figure6_fullspace_rdms_pairwise_similarity_split_"
        "vmin05_no_mt_large_top"
    ),
    panel_h_vmin: float = 0.50,
    panel_h_vmax: float = 1.0,
) -> None:
    """Standalone top-row split: 2D RDMs plus pairwise RDM similarity."""
    rw.setup_style()
    fig = plt.figure(figsize=(19.4, 7.3))
    outer = fig.add_gridspec(1, 2, width_ratios=[5.15, 2.05], wspace=0.27)
    rdm_grid = outer[0, 0].subgridspec(
        2,
        8,
        height_ratios=[1.52, 1.0],
        hspace=0.30,
        wspace=0.56,
    )

    z = np.load(PUB / "mstd_grid_rdm_four_representations.npz")
    noise = np.load(PUB / "fullspace_rdm_downsampled__Model_MSTd_Noise_Flow.npz")["RDM"]
    rdm_panels = [
        ("Optic flow", z["RDM_Optic_flow"], rdm_grid[0, 0:4], True),
        ("MSTd neurons", z["RDM_MSTd_neurons"], rdm_grid[0, 4:8], False),
        ("Uniform-L2", z["RDM_UniformmL2"], rdm_grid[1, 0:2], True),
        ("Uniform", z["RDM_Uniform"], rdm_grid[1, 2:4], False),
        ("Macaque", z["RDM_Macaque"], rdm_grid[1, 4:6], False),
        ("Noise", noise, rdm_grid[1, 6:8], False),
    ]

    rdm_axes = []
    for index, (name, matrix, slot, show_ylabel) in enumerate(rdm_panels):
        ax = fig.add_subplot(slot)
        plot_rdm_panel(
            fig,
            ax,
            name,
            matrix,
            chr(ord("A") + index),
            show_ylabel=show_ylabel,
            colorbar_mode="vertical_side",
        )
        rdm_axes.append(ax)

    heatmap_ax = fig.add_subplot(outer[0, 1])
    panel_h_table = plot_pairwise_rdm_similarity_heatmap(
        fig,
        heatmap_ax,
        [(name, matrix) for name, matrix, _slot, _show_ylabel in rdm_panels],
        vmin=panel_h_vmin,
        vmax=panel_h_vmax,
        panel_label="G",
        lower_triangle_only=True,
    )

    fig.subplots_adjust(left=0.052, right=0.985, bottom=0.096, top=0.94)
    for label, ax in zip("ABCDEF", rdm_axes):
        pos = ax.get_position()
        fig.text(
            pos.x0 - 0.012,
            pos.y1 + 0.023,
            label,
            fontsize=17,
            fontweight="normal",
            va="top",
            ha="left",
        )

    base = save(fig, stem)
    panel_h_table.to_csv(base.with_name(base.name + "_panel_g_pairwise_rdm_similarity.csv"))
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        panel_g_similarity=panel_h_table.to_numpy(float),
        panel_g_labels=np.asarray(panel_h_table.index.to_list()),
        panel_g_vmin=np.asarray(panel_h_vmin),
        panel_g_vmax=np.asarray(panel_h_vmax),
    )
    print(f"[saved] {base.with_suffix('.png')}")


def make_split_geometry_allocation_figure(
    *,
    stem: str = (
        "figure6_geometry_allocation_split_"
        "headingwise_broken_macaque_model"
    ),
) -> None:
    """Standalone split for the first three bottom-row panels."""
    rw.setup_style()
    fig = plt.figure(figsize=(12.9, 4.85))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.18], wspace=0.32)
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
    ]
    plot_fine_distance_map(fig, axes[0], "A")
    plot_mstd_density_map(fig, axes[1], "B")
    panel_k_stats = plot_headingwise_allocation_with_macaque_model_broken(fig, grid[0, 2], "C")

    fig.subplots_adjust(left=0.064, right=0.985, bottom=0.18, top=0.91)
    label_axes = axes + [fig.axes[-2]]
    for label, ax in zip("ABC", label_axes):
        pos = ax.get_position()
        fig.text(
            pos.x0 - 0.042,
            pos.y1 + 0.027,
            label,
            fontsize=17,
            fontweight="normal",
            va="top",
            ha="left",
        )

    base = save(fig, stem)
    pd.DataFrame([panel_k_stats]).to_csv(base.with_name(base.name + "_panel_c_density_distance_stats.csv"), index=False)
    fine = fine_centroid_distance(step_deg=5.0)
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        fine_centroid_azimuth_deg=fine["azimuth_deg"],
        fine_centroid_elevation_deg=fine["elevation_deg"],
        fine_centroid_distance=fine["distance_from_full_manifold_centroid"],
        panel_c_mstd_spearman_r=np.asarray(float(panel_k_stats["mstd_spearman_r"])),
        panel_c_mstd_spearman_p=np.asarray(float(panel_k_stats["mstd_spearman_p"])),
        panel_c_macaque_model_spearman_r=np.asarray(float(panel_k_stats["macaque_model_spearman_r"])),
        panel_c_macaque_model_spearman_p=np.asarray(float(panel_k_stats["macaque_model_spearman_p"])),
        panel_c_n_bins=np.asarray(int(panel_k_stats["n_bins"])),
    )
    print(f"[saved] {base.with_suffix('.png')}")


def make_split_rdm_distance_matrix_figure(
    *,
    stem: str = "figure6_uniform_l2_mstd_rdm_distance_matrix_split",
    panel_l_model_key: str = "NormUniformFlow",
    panel_l_model_label: str = "Uniform-L2",
    panel_l_metric: str = "fullgrid_zscored_euclidean",
) -> None:
    """Standalone split for the 2 x 2 model-vs-MSTd RDM distance matrix."""
    rw.setup_style()
    fig, ax = plt.subplots(figsize=(4.45, 4.55))
    tile_data = plot_rdm_distance_matrix(
        fig,
        ax,
        "A",
        model_key=panel_l_model_key,
        model_label=panel_l_model_label,
        metric=panel_l_metric,
    )
    ax.title.set_fontsize(11.5)
    ax.tick_params(axis="both", labelsize=8.8, length=0, pad=5)
    for text in ax.texts:
        text.set_fontsize(11.5)
    for cax in fig.axes:
        if cax is not ax:
            cax.tick_params(labelsize=8.2, length=0, pad=1)
    fig.subplots_adjust(left=0.24, right=0.88, bottom=0.14, top=0.84)
    pos = ax.get_position()
    fig.text(
        pos.x0 - 0.125,
        pos.y1 + 0.05,
        "A",
        fontsize=17,
        fontweight="normal",
        va="top",
        ha="left",
    )
    base = save(fig, stem)
    tile_data.to_csv(base.with_name(base.name + "_panel_a_rdm_distances.csv"), index=False)
    distance_columns = [
        column for column in tile_data.columns
        if column.endswith("_distance") or column.endswith("_euclidean_distance")
    ]
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        panel_a_rdm_distance=tile_data[distance_columns[0]].to_numpy(float),
        panel_a_metric=np.asarray(panel_l_metric),
        panel_a_model_key=np.asarray(panel_l_model_key),
    )
    print(f"[saved] {base.with_suffix('.png')}")


def make_requested_split_figures() -> None:
    """Generate the split version requested from the no-MT Figure 6 variant."""
    make_split_top_rdm_similarity_figure()
    make_split_geometry_allocation_figure()
    make_split_rdm_distance_matrix_figure()


if __name__ == "__main__":
    make_figure()
