#!/usr/bin/env python3
"""spherical_fov_flow_geometry.py

Spherical (equirectangular) optic-flow geometry across very wide fields of view.

Purpose
-------
Your original analysis (generate_flow_rdm_mds.py) uses a pinhole projection
(Beyeler-style) and therefore cannot represent HFOV >= 180°.

To study "prey-like" wide fields of view (e.g., 240–360°), we compute
translation-only optic flow directly on the unit viewing sphere and then crop
to the requested HFOV/VFOV. We then replicate the same style of analysis:
- RDM across AZIMUTHS at fixed elevation + 2D classical MDS
- RDM across ELEVATIONS at fixed azimuth + 2D classical MDS

Important implementation details
--------------------------------
- We represent each flow as a 3D tangent vector field dr on the sphere:
    dr = -(I - r r^T) t / Z
  averaged across depth planes (to mirror your toy model's depth averaging).
- Distances are Euclidean on vectorized fields (analogous to vectorized [u,v]).
- Because equirectangular sampling overweights the poles, we apply an
  area-weighting by default: weight(phi) = cos(phi).
  (Implemented by multiplying each per-pixel vector by sqrt(weight).)

Outputs
-------
1) A grid figure across HFOV values:
    rows: RDM_az, MDS_az, RDM_el, MDS_el
    cols: HFOV values
2) A flow-example figure (quiver) to sanity-check the generated flows.

Example
-------
  python spherical_fov_flow_geometry.py \
    --hfovs 120,180,240,300,360 --vfov 120 --H 64 --W 128 \
    --outdir /mnt/data/spherical_fov_out

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Tuple, List

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform


# --------------------------- heading convention ---------------------------

def az_el_to_vector_beyeler(azimuth_deg: float, elevation_deg: float, magnitude: float = 4.0) -> np.ndarray:
    """Match mst_pipeline_beyeler_norm.az_el_to_vector convention.

    In that file:
      x = cos(el) * cos(az)
      y = -sin(el)
      z = cos(el) * sin(az)

    And generate_optic_flow flips v as: v = [-v0, -v1, v2]

    We'll apply the same flip so headings correspond as closely as possible.
    """
    az = np.deg2rad(azimuth_deg)
    el = np.deg2rad(elevation_deg)
    x = np.cos(el) * np.cos(az)
    y = -np.sin(el)
    z = np.cos(el) * np.sin(az)
    v = np.array([x, y, z], dtype=float) * float(magnitude)
    # Match generate_optic_flow's internal sign convention
    v_eff = np.array([-v[0], -v[1], v[2]], dtype=float)
    return v_eff


# --------------------------- sphere parameterization ---------------------------

def spherical_dirs(lambda_grid: np.ndarray, phi_grid: np.ndarray) -> np.ndarray:
    """Unit viewing directions r(lambda, phi) on the sphere.

    lambda: longitude in radians
    phi: latitude in radians
    Returns r[...,3].
    """
    cl = np.cos(lambda_grid)
    sl = np.sin(lambda_grid)
    cp = np.cos(phi_grid)
    sp = np.sin(phi_grid)
    return np.stack([cp * cl, cp * sl, sp], axis=-1)


def tangent_basis(lambda_grid: np.ndarray, phi_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Unit tangent basis vectors (e_lambda, e_phi) for visualization."""
    cp = np.cos(phi_grid)

    # partials
    d_r_dlam = np.stack([-cp * np.sin(lambda_grid), cp * np.cos(lambda_grid), np.zeros_like(cp)], axis=-1)
    d_r_dphi = np.stack([
        -np.sin(phi_grid) * np.cos(lambda_grid),
        -np.sin(phi_grid) * np.sin(lambda_grid),
        cp
    ], axis=-1)

    eps = 1e-8
    e_phi = d_r_dphi  # already unit length
    e_lambda = d_r_dlam / np.maximum(cp[..., None], eps)  # |d r/dlam| = cos(phi)
    return e_lambda, e_phi


# --------------------------- spherical flow model ---------------------------

def flow_on_sphere_translation(
    t: np.ndarray,
    lambda_grid: np.ndarray,
    phi_grid: np.ndarray,
    depth_planes: Iterable[float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Translation-induced optic flow on the viewing sphere.

    dr = -(I - r r^T) t / Z

    Returns:
      dr_avg: [H,W,3] tangent vectors on sphere
      u_lambda: [H,W] component along e_lambda
      u_phi:    [H,W] component along e_phi
    """
    t = np.asarray(t, dtype=float).reshape(3)
    r = spherical_dirs(lambda_grid, phi_grid)  # [H,W,3]

    # project t onto tangent plane: t_perp = t - (r·t) r
    dot = np.sum(r * t[None, None, :], axis=-1, keepdims=True)  # [H,W,1]
    t_perp = t[None, None, :] - dot * r  # [H,W,3]

    dr_accum = np.zeros_like(r, dtype=float)
    nZ = 0
    for Z in depth_planes:
        Z = float(Z)
        if Z <= 0:
            continue
        dr_accum += -t_perp / Z
        nZ += 1
    if nZ == 0:
        raise ValueError("No valid depth planes")

    dr_avg = dr_accum / float(nZ)

    # For visualization: components in spherical coords
    e_lam, e_phi = tangent_basis(lambda_grid, phi_grid)
    u_lambda = np.sum(dr_avg * e_lam, axis=-1)
    u_phi = np.sum(dr_avg * e_phi, axis=-1)

    return dr_avg, u_lambda, u_phi


# --------------------------- geometry helpers ---------------------------

def classical_mds_from_rdm(D: np.ndarray, n_components: int = 2) -> np.ndarray:
    """Classical (Torgerson) MDS from a distance matrix."""
    D = np.asarray(D, float)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D ** 2) @ J
    evals, evecs = np.linalg.eigh(B)
    idx = np.argsort(evals)[::-1]
    evals, evecs = evals[idx], evecs[:, idx]
    L = np.maximum(evals[:n_components], 0.0)
    V = evecs[:, :n_components]
    return V * np.sqrt(L + 1e-12)


def vectorize_field(dr: np.ndarray, phi_grid: np.ndarray, area_weight: bool = True) -> np.ndarray:
    """Flatten a 3D tangent vector field into 1D with optional area weighting."""
    if area_weight:
        w = np.cos(phi_grid)
        w = np.clip(w, 0.0, None)
        s = np.sqrt(w)[..., None]
        dr_use = dr * s
    else:
        dr_use = dr
    return dr_use.reshape(-1)


def rdm_from_matrix(X: np.ndarray) -> np.ndarray:
    return squareform(pdist(X, metric="euclidean"))


# --------------------------- plotting ---------------------------

def plot_rdm(ax, D, title: str):
    im = ax.imshow(D, cmap="viridis", origin="upper")
    ax.set_title(title)
    ax.set_xlabel("idx")
    ax.set_ylabel("idx")
    return im


def plot_mds(ax, Y, labels: List[float], title: str, label_fmt: str = "{:.0f}°"):
    ax.plot(Y[:, 0], Y[:, 1], "-", lw=1.2, color="0.3", zorder=1)
    ax.scatter(Y[:, 0], Y[:, 1], s=18, c="k", edgecolor="white", linewidths=0.4, zorder=2)

    # offsets for text
    xspan = (np.max(Y[:, 0]) - np.min(Y[:, 0]) + 1e-12)
    yspan = (np.max(Y[:, 1]) - np.min(Y[:, 1]) + 1e-12)
    dx = 0.02 * xspan
    dy = 0.02 * yspan
    for (x, y, lab) in zip(Y[:, 0], Y[:, 1], labels):
        ax.text(x - dx, y + dy, label_fmt.format(lab), fontsize=7, ha="center", va="center")

    ax.set_title(title)
    ax.set_xlabel("dim 1")
    ax.set_ylabel("dim 2")
    ax.grid(alpha=0.25, ls=":")
    ax.set_aspect("equal", adjustable="box")


def plot_quiver_example(ax, lam, phi, ulam, uphi, title: str, step: int = 4, scale: float = None):
    """Visualize flow components on the equirectangular image.

    Horizontal axis: lambda; Vertical axis: phi.
    We plot vectors (u_lambda, u_phi) in that coordinate system.
    """
    H, W = ulam.shape
    xs = np.linspace(0, W - 1, W)
    ys = np.linspace(0, H - 1, H)
    X, Y = np.meshgrid(xs, ys)

    # subsample
    Xs = X[::step, ::step]
    Ys = Y[::step, ::step]
    Us = ulam[::step, ::step]
    Vs = -uphi[::step, ::step]  # flip so +phi is up

    ax.quiver(Xs, Ys, Us, Vs, angles="xy", scale_units="xy", scale=scale)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="box")


# --------------------------- main experiment ---------------------------

def make_lambda_phi_grids(H: int, W: int, hfov_deg: float, vfov_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Create equirectangular grids cropped to HFOV/VFOV around the forward direction.

    lambda range is centered at 0.
    phi range is centered at 0.

    NOTE: This defines the *visual field* coverage, not a pinhole lens.
    """
    hfov_deg = float(hfov_deg)
    vfov_deg = float(vfov_deg)

    hfov_deg = np.clip(hfov_deg, 1.0, 360.0)
    vfov_deg = np.clip(vfov_deg, 1.0, 180.0)

    lam_min = -np.deg2rad(hfov_deg / 2.0)
    lam_max = +np.deg2rad(hfov_deg / 2.0)
    phi_min = -np.deg2rad(vfov_deg / 2.0)
    phi_max = +np.deg2rad(vfov_deg / 2.0)

    lam = np.linspace(lam_min, lam_max, W, dtype=float)
    phi = np.linspace(phi_min, phi_max, H, dtype=float)
    lambda_grid, phi_grid = np.meshgrid(lam, phi)
    return lambda_grid, phi_grid


def build_over_azimuths(
    az_list: np.ndarray,
    el_fixed: float,
    lambda_grid: np.ndarray,
    phi_grid: np.ndarray,
    depth_planes: Iterable[float],
    flow_mag: float,
    area_weight: bool,
) -> np.ndarray:
    rows = []
    for az in az_list:
        t = az_el_to_vector_beyeler(float(az), float(el_fixed), magnitude=flow_mag)
        dr, _, _ = flow_on_sphere_translation(t, lambda_grid, phi_grid, depth_planes)
        rows.append(vectorize_field(dr, phi_grid, area_weight=area_weight))
    return np.vstack(rows)


def build_over_elevations(
    el_list: np.ndarray,
    az_fixed: float,
    lambda_grid: np.ndarray,
    phi_grid: np.ndarray,
    depth_planes: Iterable[float],
    flow_mag: float,
    area_weight: bool,
) -> np.ndarray:
    rows = []
    for el in el_list:
        t = az_el_to_vector_beyeler(float(az_fixed), float(el), magnitude=flow_mag)
        dr, _, _ = flow_on_sphere_translation(t, lambda_grid, phi_grid, depth_planes)
        rows.append(vectorize_field(dr, phi_grid, area_weight=area_weight))
    return np.vstack(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hfovs", type=str, default="120,180,240,300,360",
                    help="Comma-separated horizontal FOVs in degrees (<=360).")
    ap.add_argument("--vfov", type=float, default=120.0, help="Vertical FOV in degrees (<=180).")
    ap.add_argument("--H", type=int, default=64, help="Grid height")
    ap.add_argument("--W", type=int, default=128, help="Grid width")
    ap.add_argument("--outdir", type=str, default="/mnt/data/spherical_fov_out")

    ap.add_argument("--az_step", type=float, default=15.0)
    ap.add_argument("--el_step", type=float, default=15.0)
    ap.add_argument("--el_fixed", type=float, default=0.0)
    ap.add_argument("--az_fixed", type=float, default=90.0)

    ap.add_argument("--flow_mag", type=float, default=4.0)
    ap.add_argument("--depth_planes", type=str, default="2,4,8,16,32")

    ap.add_argument("--no_area_weight", action="store_true", help="Disable cos(phi) area weighting")

    args = ap.parse_args()

    hfovs = [float(x) for x in args.hfovs.split(",") if x.strip()]
    depth_planes = [float(x) for x in args.depth_planes.split(",") if x.strip()]

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # stimulus grids (match your style)
    az_list = np.arange(0, 360, args.az_step, dtype=float)
    el_list = np.arange(-90, 90 + 1e-9, args.el_step, dtype=float)

    area_weight = (not args.no_area_weight)

    # --- Figure 1: geometry grid across HFOV ---
    ncols = len(hfovs)
    fig1 = plt.figure(figsize=(3.2 * ncols, 10.0))
    gs = fig1.add_gridspec(4, ncols, hspace=0.35, wspace=0.35)

    for ci, hfov in enumerate(hfovs):
        lamg, phig = make_lambda_phi_grids(args.H, args.W, hfov, args.vfov)

        X_az = build_over_azimuths(az_list, args.el_fixed, lamg, phig, depth_planes, args.flow_mag, area_weight)
        D_az = rdm_from_matrix(X_az)
        Y_az = classical_mds_from_rdm(D_az, n_components=2)

        X_el = build_over_elevations(el_list, args.az_fixed, lamg, phig, depth_planes, args.flow_mag, area_weight)
        D_el = rdm_from_matrix(X_el)
        Y_el = classical_mds_from_rdm(D_el, n_components=2)

        # Row 0: RDM az
        ax = fig1.add_subplot(gs[0, ci])
        im = plot_rdm(ax, D_az, title=f"HFOV={hfov:.0f}°\nRDM az (el={args.el_fixed:.0f}°)")
        fig1.colorbar(im, ax=ax, fraction=0.046, pad=0.02)

        # Row 1: MDS az
        ax = fig1.add_subplot(gs[1, ci])
        plot_mds(ax, Y_az, list(az_list), title="MDS az")

        # Row 2: RDM el
        ax = fig1.add_subplot(gs[2, ci])
        im2 = plot_rdm(ax, D_el, title=f"RDM el (az={args.az_fixed:.0f}°)")
        fig1.colorbar(im2, ax=ax, fraction=0.046, pad=0.02)

        # Row 3: MDS el
        ax = fig1.add_subplot(gs[3, ci])
        plot_mds(ax, Y_el, list(el_list), title="MDS el")

    fig1.suptitle(
        f"Spherical optic-flow geometry across HFOV (raw Euclidean; area_weight={area_weight})\n"
        f"VFOV={args.vfov:.0f}°, grid={args.H}×{args.W}, depth_planes={depth_planes}",
        fontsize=14, y=0.995
    )
    fig1.tight_layout()
    out_grid = outdir / "spherical_fov_flow_geometry_grid.png"
    out_grid_svg = outdir / "spherical_fov_flow_geometry_grid.svg"
    fig1.savefig(out_grid, dpi=200)
    fig1.savefig(out_grid_svg, dpi=200)
    plt.close(fig1)

    # --- Figure 2: flow examples (quiver) ---
    # Show 3 headings at el=0: az=0 (lateral), az=90 (forward), az=180 (lateral opp)
    example_az = [0.0, 90.0, 180.0]
    example_el = 0.0
    fig2 = plt.figure(figsize=(3.2 * ncols, 3.2 * len(example_az)))
    gs2 = fig2.add_gridspec(len(example_az), ncols, hspace=0.35, wspace=0.35)

    for ci, hfov in enumerate(hfovs):
        lamg, phig = make_lambda_phi_grids(args.H, args.W, hfov, args.vfov)
        for ri, az in enumerate(example_az):
            t = az_el_to_vector_beyeler(az, example_el, magnitude=args.flow_mag)
            dr, ulam, uphi = flow_on_sphere_translation(t, lamg, phig, depth_planes)
            ax = fig2.add_subplot(gs2[ri, ci])
            plot_quiver_example(
                ax, lamg, phig, ulam, uphi,
                title=f"HFOV={hfov:.0f}°  az={az:.0f}°, el={example_el:.0f}°",
                step=max(1, int(min(args.H, args.W) / 16))
            )

    fig2.suptitle(
        "Spherical flow examples (quiver in equirectangular coords)\n"
        "Vectors show (u_lambda, u_phi) components; +phi is up",
        fontsize=14, y=0.995
    )
    fig2.tight_layout()
    out_ex = outdir / "spherical_fov_flow_examples_quiver.png"
    out_ex_svg = outdir / "spherical_fov_flow_examples_quiver.svg"
    fig2.savefig(out_ex, dpi=200)
    fig2.savefig(out_ex_svg, dpi=200)
    plt.close(fig2)

    print(f"Saved:\n  {out_grid}\n  {out_ex}")


if __name__ == "__main__":
    main()
