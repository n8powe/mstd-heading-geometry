#!/usr/bin/env python3
"""
Figure 1: Optic-flow stimulus geometry (discrete, non-polar elevations)

Creates a publication-quality multi-panel figure showing:
- Flow-space RDM (distance on raw flow vectors; choose Euclidean or cosine)
- 2D classical MDS embedding of the same distance matrix

Layout options:
- Default: 2x4 (rows: RDM, MDS; cols: elevations -45, 0, +45, and a cross-elevation slice at az=90)
- Optional: 3x2 (rows: elevations; cols: RDM, MDS)

This script is self-contained: it includes only the optic-flow generator code
(az/el -> translation vector, and generate_optic_flow) extracted from your Beyeler-style pipeline.

Nathaniel Powell lab workflow (PaperFigures2).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
from scipy.spatial.transform import Rotation as R

# -----------------------------
# Hard-coded paths (edit if desired)
# -----------------------------
BASE_DIR = Path(".")
OUT_DIR = BASE_DIR / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_PNG = OUT_DIR / "fig1_optic_flow_geometry.png"
OUT_PDF = OUT_DIR / "fig1_optic_flow_geometry.pdf"


# -----------------------------
# Discrete stimulus set (ignore poles)
# -----------------------------
AZIMUTHS = np.arange(0.0, 360.0, 15.0, dtype=float)  # 24 points (15° resolution)
FIXED_AZ_FOR_ELEV_COLUMN = 90.0
ELEVATIONS = [-45.0, 0.0, 45.0]  # ring elevations for columns 1-3
ELEVATIONS_CROSS = np.arange(-90.0, 90.0 + 1e-9, 15.0, dtype=float)  # cross-elevation column (15° steps)


def make_full_heading_grid(az_vals, el_vals):
    pts = []
    for el in el_vals:
        for az in az_vals:
            pts.append((float(az), float(el)))
    return np.asarray(pts, float)


def fit_ellipsoid_from_coords(Y3: np.ndarray):
    """
    Approximate ellipsoid fit from a 3D point cloud:
      1) center
      2) PCA rotation
      3) semi-axis lengths from max abs extent in PCA frame

    Returns
    -------
    center : (3,)
    axes   : (3,) sorted descending => a,b,c
    Rmat   : (3,3) columns are ellipsoid axes in original coords
    Yp     : (N,3) coordinates in principal-axis frame
    """
    Y3 = np.asarray(Y3, float)
    center = np.mean(Y3, axis=0)
    Yc = Y3 - center

    # PCA / orthogonal rotation
    U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    Rmat = Vt.T                   # columns = principal axes
    Yp = Yc @ Rmat                # rotate into ellipsoid frame

    # semi-axis lengths from extent in rotated frame
    axes = np.max(np.abs(Yp), axis=0)

    # sort descending so a >= b >= c
    order = np.argsort(axes)[::-1]
    axes = axes[order]
    Rmat = Rmat[:, order]
    Yp = Yc @ Rmat

    # enforce right-handed rotation
    if np.linalg.det(Rmat) < 0:
        Rmat[:, -1] *= -1.0
        Yp[:, -1] *= -1.0

    return center, axes, Rmat, Yp


def save_ellipsoid_fit_txt(out_txt: Path, *, center, axes, Rmat, az_vals, el_vals,
                           rdm_metric, grid_size, flow_mag, focal_length, depth_planes):
    rot = R.from_matrix(Rmat)
    rot_x_deg, rot_y_deg, rot_z_deg = rot.as_euler("xyz", degrees=True)

    a, b, c = [float(x) for x in axes]

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("# Ellipsoid fit from full optic-flow manifold\n")
        f.write(f"rdm_metric = {rdm_metric}\n")
        f.write(f"grid_size = {tuple(grid_size)}\n")
        f.write(f"flow_mag = {float(flow_mag)}\n")
        f.write(f"focal_length = {float(focal_length)}\n")
        f.write(f"depth_planes = {list(depth_planes)}\n")
        f.write(f"az_vals = {list(map(float, az_vals))}\n")
        f.write(f"el_vals = {list(map(float, el_vals))}\n")
        f.write("\n")
        f.write("# Semi-axis lengths for toy ellipsoid script\n")
        f.write(f"a = {a:.10g}\n")
        f.write(f"b = {b:.10g}\n")
        f.write(f"c = {c:.10g}\n")
        f.write("\n")
        f.write("# Center of 3D MDS coordinates\n")
        f.write(f"center = [{center[0]:.10g}, {center[1]:.10g}, {center[2]:.10g}]\n")
        f.write("\n")
        f.write("# Rotation matrix (columns are principal axes)\n")
        for i in range(3):
            f.write(
                f"R[{i}] = [{Rmat[i,0]:.10g}, {Rmat[i,1]:.10g}, {Rmat[i,2]:.10g}]\n"
            )
        f.write("\n")
        f.write("# Euler angles for toy script (xyz, degrees)\n")
        f.write(f"rot_x_deg = {rot_x_deg:.10g}\n")
        f.write(f"rot_y_deg = {rot_y_deg:.10g}\n")
        f.write(f"rot_z_deg = {rot_z_deg:.10g}\n")

def save_optic_flow_ellipsoid_params(outdir: Path, method: str, cfg: PlotConfig):
    """
    Compute full azimuth x elevation optic-flow manifold, do 3D MDS,
    fit ellipsoid, and save parameters to text/npz.
    """
    # full 2D heading grid
    az_vals = AZIMUTHS
    el_vals = np.asarray(ELEVATIONS_CROSS, float)   # or a denser elevation list if desired

    grid_pts = make_full_heading_grid(az_vals, el_vals)

    X_full = np.stack([
        flow_vector_for_heading(az, el, grid_size=cfg.grid_size, flow_mag=cfg.flow_mag)
        for az, el in grid_pts
    ], axis=0)

    D_full = compute_rdm(X_full, metric=method)

    # 3D MDS, not 2D, because we want ellipsoid parameters a,b,c
    Y3 = classical_mds(D_full, n_components=3)

    center, axes, Rmat, Yp = fit_ellipsoid_from_coords(Y3)

    out_txt = Path(outdir) / "optic_flow_ellipsoid_fit.txt"
    out_npz = Path(outdir) / "optic_flow_ellipsoid_fit.npz"

    save_ellipsoid_fit_txt(
        out_txt,
        center=center,
        axes=axes,
        Rmat=Rmat,
        az_vals=az_vals,
        el_vals=el_vals,
        rdm_metric=method,
        grid_size=cfg.grid_size,
        flow_mag=cfg.flow_mag,
        focal_length=16.0,
        depth_planes=(2, 4, 8, 16, 32),
    )

    np.savez(
        out_npz,
        grid_pts=grid_pts,
        X_full=X_full,
        D_full=D_full,
        Y3=Y3,
        center=center,
        axes=axes,
        Rmat=Rmat,
        Yp=Yp,
        az_vals=az_vals,
        el_vals=el_vals,
    )

    print(f"[SAVED] {out_txt}")
    print(f"[SAVED] {out_npz}")

# -----------------------------
# Optic flow generator (copied from your pipeline)
# -----------------------------
def az_el_to_vector(azimuth_deg, elevation_deg, magnitude=4.0):
    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)
    x = np.cos(el) * np.cos(az)
    y = -np.sin(el)
    z = np.cos(el) * np.sin(az)
    return np.array([x, y, z]) * magnitude


def generate_optic_flow(
    v,
    w,
    grid_size=(15, 15),
    focal_length=16,
    depth_planes=(2, 4, 8, 16, 32),
    add_noise=False,
    noise_std=1.25,
):
    v = np.array([-v[0], -v[1], v[2]])
    w = np.array([w[0], -w[1], -w[2]])
    focal_length *= grid_size[0] / 15
    H, W = grid_size
    fx = fy = focal_length
    cx = W / 2
    cy = H / 2
    x = np.linspace(0, W - 1, W)
    y = np.linspace(0, H - 1, H)
    X, Y = np.meshgrid(x, y)
    x_n = (X - cx) / fx
    y_n = (Y - cy) / fy

    u_total = np.zeros_like(X)
    v_total = np.zeros_like(Y)
    for Z in depth_planes:
        u_t = (v[0] + x_n * v[2]) / Z
        v_t = (v[1] + y_n * v[2]) / Z
        u_r = x_n * y_n * w[0] - (1 + x_n**2) * w[1] + y_n * w[2]
        v_r = (1 + y_n**2) * w[0] - x_n * y_n * w[1] - x_n * w[2]
        u_total += u_t + u_r
        v_total += v_t + v_r

    u_total /= len(depth_planes)
    v_total /= len(depth_planes)
    flow = np.stack([u_total, v_total], axis=-1)
    if add_noise:
        flow += np.random.normal(0, noise_std, flow.shape)
    return flow


# -----------------------------
# Geometry computations
# -----------------------------
def flow_vector_for_heading(az_deg: float, el_deg: float, *, grid_size=(15, 15), flow_mag=4.0) -> np.ndarray:
    v = az_el_to_vector(az_deg, el_deg, magnitude=flow_mag)
    w = np.zeros(3, dtype=float)  # pure translation for this figure
    flow = generate_optic_flow(v, w, grid_size=grid_size, add_noise=False)
    return flow.reshape(-1).astype(np.float64)


def compute_rdm(X: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Pairwise dissimilarity matrix from flattened flow vectors using scipy.spatial.distance.pdist."""
    metric = str(metric).lower()
    if metric not in {"euclidean", "cosine"}:
        raise ValueError(f"metric must be 'euclidean' or 'cosine' (got {metric!r})")
    return squareform(pdist(np.asarray(X, dtype=np.float64), metric=metric))


def classical_mds(D: np.ndarray, n_components: int = 2) -> np.ndarray:
    """
     MDS for a distance matrix D.
    Returns coordinates (N, n_components).
    """
    D = np.asarray(D, dtype=np.float64)
    N = D.shape[0]
    if D.shape[1] != N:
        raise ValueError("D must be square")
    D2 = D ** 2
    J = np.eye(N) - np.ones((N, N)) / N
    B = -0.5 * J @ D2 @ J
    # eigen decomposition
    evals, evecs = np.linalg.eigh(B)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    evecs = evecs[:, idx]
    # keep positive eigenvalues
    evals_pos = np.maximum(evals[:n_components], 0.0)
    coords = evecs[:, :n_components] * np.sqrt(evals_pos)[None, :]
    return coords


# -----------------------------
# Plotting
# -----------------------------
@dataclass
class PlotConfig:
    layout: str = "2x3"  # "2x3" or "3x2"
    grid_size: tuple = (15, 15)
    flow_mag: float = 4.0
    annotate_points: bool = True
    dpi: int = 300
    font_size: int = 12


def make_figure(outdir, method, cfg: PlotConfig) -> None:
    plt.rcParams.update({
        "font.size": cfg.font_size,
        "axes.titlesize": max(9, cfg.font_size - 1),
        "axes.labelsize": cfg.font_size + 1,
        "xtick.labelsize": cfg.font_size,
        "ytick.labelsize": cfg.font_size,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
    })

    # Precompute for each elevation ring
    results = {}
    all_D = []
    all_Y = []
    for el in ELEVATIONS:
        X = np.stack([flow_vector_for_heading(az, el, grid_size=cfg.grid_size, flow_mag=cfg.flow_mag) for az in AZIMUTHS], axis=0)
        D = compute_rdm(X, metric=method)
        Y = classical_mds(D, n_components=2)
        results[el] = {"X": X, "D": D, "Y": Y}
        all_D.append(D)
        all_Y.append(Y)

    # Extra column: across elevations at fixed azimuth
    X_el = np.stack([flow_vector_for_heading(FIXED_AZ_FOR_ELEV_COLUMN, el, grid_size=cfg.grid_size, flow_mag=cfg.flow_mag) for el in ELEVATIONS_CROSS], axis=0)
    D_el = compute_rdm(X_el, metric=method)
    Y_el = classical_mds(D_el, n_components=2)
    results["cross_el"] = {"X": X_el, "D": D_el, "Y": Y_el}
    all_D.append(D_el)
    all_Y.append(Y_el)

    # Shared scaling for fair comparison across all panels
    D_min = float(np.min([np.min(d) for d in all_D]))
    D_max = float(np.max([np.max(d) for d in all_D]))

    # Shared MDS limits across all panels
    Y_all = np.vstack(all_Y)
    xpad = 0.10 * (np.max(Y_all[:, 0]) - np.min(Y_all[:, 0]) + 1e-12)
    ypad = 0.10 * (np.max(Y_all[:, 1]) - np.min(Y_all[:, 1]) + 1e-12)
    xlim = (np.min(Y_all[:, 0]) - xpad, np.max(Y_all[:, 0]) + xpad)
    ylim = (np.min(Y_all[:, 1]) - ypad, np.max(Y_all[:, 1]) + ypad)

    def bold_ticks(ax):
        for lab in ax.get_xticklabels():
            lab.set_fontweight("bold")
        for lab in ax.get_yticklabels():
            lab.set_fontweight("bold")

    def add_panel_letter(ax, letter):
        ax.text(0.02, 0.98, letter, transform=ax.transAxes,
                ha="left", va="top", fontsize=12, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="none"))

    if cfg.layout == "2x4":
        fig, axes = plt.subplots(2, 4, figsize=(13.0, 6.2), constrained_layout=True)

        col_titles = [
            f"Elevation {int(ELEVATIONS[0]):+d}°",
            f"Elevation {int(ELEVATIONS[1]):+d}°",
            f"Elevation {int(ELEVATIONS[2]):+d}°",
            f"Az={int(FIXED_AZ_FOR_ELEV_COLUMN)}° (el: -45..+45, 15°)",
        ]
        col_keys = [ELEVATIONS[0], ELEVATIONS[1], ELEVATIONS[2], "cross_el"]

        # --- Top row: RDMs
        for c, key in enumerate(col_keys):
            D = results[key]["D"]
            ax = axes[0, c]
            im = ax.imshow(D, aspect="equal", vmin=D_min, vmax=D_max)
            ax.set_title(f"{col_titles[c]}\nRDM")
            if key == "cross_el":
                labs = [int(e) for e in ELEVATIONS_CROSS]
            else:
                labs = [int(a) for a in AZIMUTHS]
            tick_every = 2  # show every 30° label for readability
            ticks = list(range(0, len(labs), tick_every))
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels([str(labs[i]) for i in ticks], rotation=45, ha="right")
            ax.set_yticklabels([str(labs[i]) for i in ticks])
            if key == "cross_el":
                ax.set_xlabel("Elevation (deg)")
                ax.set_ylabel("Elevation (deg)")
            else:
                ax.set_xlabel("Azimuth (deg)")
                ax.set_ylabel("Azimuth (deg)")
            bold_ticks(ax)
            add_panel_letter(ax, chr(ord("A") + c))

        # One shared colorbar for the RDM row
        cbar = fig.colorbar(im, ax=axes[0, :].ravel().tolist(), orientation="horizontal", fraction=0.06, pad=0.08)
        cbar.set_label(f"{str(method).capitalize()} distance (raw flow vectors)")
        cbar.ax.tick_params(labelsize=max(8, cfg.font_size - 2))

        # --- Bottom row: MDS
        for c, key in enumerate(col_keys):
            Y = results[key]["Y"]
            ax = axes[1, c]
            if key == "cross_el":
                ax.plot(Y[:, 0], Y[:, 1], linewidth=1.5, alpha=0.75)
            else:
                # Close the loop around the azimuth ring
                Yc = np.vstack([Y, Y[:1, :]])
                ax.plot(Yc[:, 0], Yc[:, 1], linewidth=1.5, alpha=0.75)
            ax.scatter(Y[:, 0], Y[:, 1], s=45)
            ax.set_title(f"{col_titles[c]}\nMDS")
            ax.set_xlabel("MDS1")
            ax.set_ylabel("MDS2")
            ax.set_aspect("equal", adjustable="box")
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.grid(True, alpha=0.25)

            if cfg.annotate_points:
                if key == "cross_el":
                    ann = [f"{int(e):+d}" for e in ELEVATIONS_CROSS]
                else:
                    ann = [f"{int(a)}" for a in AZIMUTHS]
                    ann_every = 2
                if key == "cross_el":
                    for i, lab in enumerate(ann):
                        ax.annotate(lab, (Y[i, 0], Y[i, 1]), xytext=(4, 3), textcoords="offset points", fontsize=cfg.font_size-2, va="bottom", ha="left", clip_on=True)
                else:
                    for i in range(0, len(ann), ann_every):
                        ax.annotate(ann[i], (Y[i, 0], Y[i, 1]), xytext=(4, 3), textcoords="offset points", fontsize=cfg.font_size-2, va="bottom", ha="left", clip_on=True)

            bold_ticks(ax)
            add_panel_letter(ax, chr(ord("E") + c))

        fig.savefig(outdir+"/flow_geom.png", dpi=cfg.dpi)
        fig.savefig(outdir+"/flow_geom.pdf")
        fig.savefig(outdir+"/flow_geom.svg")
        plt.close(fig)
        print(f"[SAVED] {OUT_PNG}")
        print(f"[SAVED] {OUT_PDF}")

    elif cfg.layout == "2x3":
        raise ValueError("This script version defaults to 2x4. Use --layout 2x4 or --layout 3x2.")

    elif cfg.layout == "3x2":

        fig, axes = plt.subplots(3, 2, figsize=(9.2, 10.2), constrained_layout=True)

        for r, el in enumerate(ELEVATIONS):
            D = results[el]["D"]
            Y = results[el]["Y"]

            ax_rdm = axes[r, 0]
            im = ax_rdm.imshow(D, aspect="equal", vmin=D_min, vmax=D_max)
            ax_rdm.set_title(f"Elevation {int(el):+d}°\nRDM")
            ax_rdm.set_xticks(range(len(AZIMUTHS)))
            ax_rdm.set_yticks(range(len(AZIMUTHS)))
            ax_rdm.set_xticklabels([str(int(a)) for a in AZIMUTHS], rotation=45, ha="right")
            ax_rdm.set_yticklabels([str(int(a)) for a in AZIMUTHS])
            ax_rdm.set_xlabel("Azimuth (deg)")
            ax_rdm.set_ylabel("Azimuth (deg)")

            ax_mds = axes[r, 1]
            ax_mds.scatter(Y[:, 0], Y[:, 1], s=35)
            ax_mds.set_title(f"Elevation {int(el):+d}°\nMDS")
            ax_mds.set_xlabel("Dim 1")
            ax_mds.set_ylabel("Dim 2")
            ax_mds.set_aspect("equal", adjustable="box")
            ax_mds.set_xlim(*xlim)
            ax_mds.set_ylim(*ylim)
            if cfg.annotate_points:
                for i, az in enumerate(AZIMUTHS):
                    ax_mds.text(Y[i, 0], Y[i, 1], f"{int(az)}", fontsize=cfg.font_size-1, va="bottom", ha="left")
            ax_mds.grid(True, alpha=0.25)

        cbar = fig.colorbar(im, ax=axes[:, 0].ravel().tolist(), orientation="horizontal", fraction=0.06, pad=0.05)
        cbar.set_label(f"{str(method).capitalize()} distance (raw flow vectors)")
        cbar.ax.tick_params(labelsize=max(8, cfg.font_size - 2))

    else:
        raise ValueError("layout must be '2x3' or '3x2'")

    fig.savefig(OUT_PNG, dpi=cfg.dpi)
    fig.savefig(OUT_PDF)
    
    plt.close(fig)
    print(f"[SAVED] {OUT_PNG}")
    print(f"[SAVED] {OUT_PDF}")


def main():

    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--layout", type=str, default="2x4", choices=["2x4", "3x2"])
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--no-annotate", action="store_true")
    p.add_argument("--outdir", type=str)
    p.add_argument("--method", type=str, default="euclidean", choices=["euclidean", "cosine"],
                   help="Distance metric for both RDM construction and classical MDS input.")
    args = p.parse_args()

    cfg = PlotConfig(layout=args.layout, dpi=args.dpi, annotate_points=not args.no_annotate)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    make_figure(args.outdir, args.method, cfg)
    save_optic_flow_ellipsoid_params(outdir, args.method, cfg)


if __name__ == "__main__":
    main()
