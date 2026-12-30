#!/usr/bin/env python3
"""Reproduce the proposed manuscript figure set without replacing prior outputs."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import PowerNorm
from matplotlib.patches import FancyArrowPatch, Circle, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr

from combined_pd_widths_publication import (
    DATASETS,
    circular_running_mean,
    load_dataset_frame,
    load_fisher_summary,
    load_rdm_summary,
)
from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix
from real_mstd_fi_forward_backward_stats import circular_distance_deg, fisher_unit_contributions
from real_mstd_forward_backward_by_elevation import signflip_and_bootstrap_batched
from rdm_activity_skewness_followup_figures import (
    load_response_npz,
    response_grid,
    unit_normalize_grid,
)


ROOT = Path(__file__).resolve().parent.parent
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
WIDTHS = ROOT / "final_figures_common_run_20260818" / "widths_inputG"
OUT = PUB / "reworked_manuscript_figures"
COLORS = {"RealMSTd": "#2C6DB2", "NormUniformFlow": "#1B9E77", "UnnormUniformFlow": "#7570B3", "MacaqueFlow": "#D95F02", "NoiseFlow": "#555555"}
EL_COLORS = {-45.0: "#0072B2", 0.0: "#009E73", 45.0: "#D55E00"}
RDM_CMAP = "viridis"


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
        "axes.titleweight": "normal", "axes.linewidth": 1.8,
        "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
        "legend.fontsize": 11.5, "axes.grid": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    })


def style_axis(ax: plt.Axes) -> None:
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(1.8)
    ax.tick_params(direction="out", width=1.7, length=6, pad=4)


def panel(
    ax: plt.Axes,
    label: str,
    *,
    x: float = -0.13,
    y: float = 1.08,
    fontweight: str = "bold",
) -> None:
    ax.text(x, y, label, transform=ax.transAxes, fontsize=17, fontweight=fontweight, va="top")


def save(fig: plt.Figure, stem: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    base = OUT / stem
    for ext in ("png", "pdf", "svg"):
        fig.savefig(base.with_suffix(f".{ext}"), dpi=300 if ext == "png" else None,
                    bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return base


def mark_fb(ax: plt.Axes) -> None:
    ax.axvline(90, color="0.25", ls=":", lw=1.8, alpha=.7)
    ax.axvline(270, color="0.25", ls=":", lw=1.8, alpha=.7)


def periodic_smooth(y: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    return gaussian_filter1d(np.asarray(y, float), sigma=sigma, mode="wrap")


def hist_percent(x: np.ndarray, width: float = 20.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    edges = np.arange(0, 360 + width, width)
    counts, _ = np.histogram(np.asarray(x)[np.isfinite(x)] % 360, edges)
    return (edges[:-1] + edges[1:]) / 2, 100 * counts / max(counts.sum(), 1), counts


def load_frames(keys: Iterable[str] | None = None) -> Dict[str, pd.DataFrame]:
    wanted = set(keys) if keys else None
    out = {}
    for _label, key, filename, _color in DATASETS:
        if wanted is not None and key not in wanted:
            continue
        out[key] = load_dataset_frame(WIDTHS, key, filename, stim_label="VISUAL", baseline_subtract="none")
    return out


def surface_data(n: int = 40):
    u, v = np.linspace(-2.5, 2.5, n), np.linspace(-1.75, 1.75, n)
    U, V = np.meshgrid(u, v)
    Z0 = .75*np.exp(-((U+.8)**2/.9+(V-.3)**2/1.5))-.5*np.exp(-((U-1.1)**2/1.2+(V+.6)**2/.6))+.18*np.sin(1.4*U)
    S0 = (U+.10*np.sin(1.7*V), V+.08*np.sin(U), Z0)
    S1 = (1.28*U+.48*V+.22*np.sin(2*V), .62*V-.22*U+.18*np.sin(1.5*U), .50*Z0+.38*np.sin(.9*U-.7*V))
    X1, Y1, Z1 = S1
    S2 = (.62*X1-.58*Y1+.24*np.sin(1.7*Z1), 1.22*Y1+.30*np.sin(1.2*X1), .35*Z1+.52*np.sin(.75*X1-.9*Y1))
    return S0, S1, S2


def nonlinear_rotated_surface_data(n: int = 40):
    input_surface, _, _ = surface_data(n)
    X0, Y0, Z0 = input_surface

    def rotate(surface, yaw_deg, pitch_deg):
        yaw, pitch = np.deg2rad([yaw_deg, pitch_deg])
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                       [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)],
                       [0, np.sin(pitch), np.cos(pitch)]])
        rotated = np.stack(surface, axis=-1) @ (rx @ rz).T
        return tuple(rotated[..., axis] for axis in range(3))

    early_warp = (
        1.06*X0 + .24*Y0 + .34*np.sin(1.35*Y0),
        .78*Y0 - .16*X0 + .30*np.sin(1.15*X0) + .10*X0*Y0,
        .60*Z0 + .56*np.sin(.95*X0 - .55*Y0)
        + .35*np.exp(-((X0-.65)**2/.75 + (Y0+.45)**2/.55)),
    )
    early = rotate(early_warp, yaw_deg=28, pitch_deg=13)
    X1, Y1, Z1 = early
    downstream_warp = (
        .88*X1 + .30*np.sin(1.4*Y1) + .18*np.sin(1.7*Z1),
        1.04*Y1 + .34*np.sin(1.05*X1) - .12*X1*Y1,
        .72*Z1 + .57*np.sin(.82*X1 - .66*Y1) + .20*np.tanh(X1*Y1),
    )
    downstream = rotate(downstream_warp, yaw_deg=-34, pitch_deg=-17)
    return input_surface, early, downstream


def project(surface):
    P = np.stack(surface, axis=-1)
    az, el = np.deg2rad(-58), np.deg2rad(28)
    rz = np.array([[np.cos(az),-np.sin(az),0],[np.sin(az),np.cos(az),0],[0,0,1]])
    rx = np.array([[1,0,0],[0,np.cos(el),-np.sin(el)],[0,np.sin(el),np.cos(el)]])
    return P @ (rx @ rz).T


def hierarchy_section_indices(shape: Tuple[int, int], n_points: int = 15) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A fixed circular neighborhood in manifold parameter space."""
    ny, nx = shape
    theta = np.linspace(0.15 * np.pi, 1.55 * np.pi, n_points)
    ii = np.clip(np.round((ny - 1) / 2 + 7.2 * np.sin(theta)).astype(int), 1, ny - 2)
    jj = np.clip(np.round((nx - 1) / 2 + 10.4 * np.cos(theta)).astype(int), 1, nx - 2)
    _, keep = np.unique(np.column_stack([ii, jj]), axis=0, return_index=True)
    keep = np.sort(keep)
    return ii[keep], jj[keep], theta[keep]


def draw_surface(ax, surface, title, sample_alpha=1.0, *, show_projection=False,
                 color_reference=None, grey_surface: bool = False,
                 section_indices: Tuple[np.ndarray, np.ndarray] | None = None):
    P = project(surface); ny, nx = P.shape[:2]
    reference = surface if color_reference is None else color_reference
    angle = np.mod(np.arctan2(reference[1], reference[0]), 2*np.pi)
    if grey_surface:
        fc = np.zeros((ny, nx, 4), float)
        fc[..., :3] = .72
        fc[..., 3] = .42
    else:
        fc = plt.get_cmap("turbo")(angle/(2*np.pi)); fc[...,3] = .92
    polys=[]; colors=[]; depth=[]
    for i in range(ny-1):
        for j in range(nx-1):
            q=P[[i,i,i+1,i+1],[j,j+1,j+1,j],:]
            polys.append(q[:,:2]); colors.append(fc[i,j]); depth.append(q[:,2].mean())
    order=np.argsort(depth)
    inds=[(7,8),(12,27),(22,15),(30,30)]
    projected_points=None; plane_xy=None
    if show_projection:
        X,Y,Z=surface; z_plane=float(np.nanmin(Z)-.72*(np.nanmax(Z)-np.nanmin(Z)))
        x0,x1=float(np.nanmin(X)),float(np.nanmax(X)); y0,y1=float(np.nanmin(Y)),float(np.nanmax(Y))
        plane_surface=(np.array([[x0,x1,x1,x0]]),np.array([[y0,y0,y1,y1]]),np.full((1,4),z_plane))
        plane_xy=project(plane_surface)[0,:,:2]
        ax.add_collection(PolyCollection([plane_xy],facecolors=[(.91,.93,.94,.72)],edgecolors=[(.30,.34,.37,.75)],linewidths=1.1,zorder=1))
        px=np.array([[X[i,j] for i,j in inds]]); py=np.array([[Y[i,j] for i,j in inds]])
        projected_points=project((px,py,np.full_like(px,z_plane)))[0]
    edge = (.62, .62, .62, .34) if grey_surface else (.45, .45, .45, .48)
    ax.add_collection(PolyCollection([polys[k] for k in order], facecolors=[colors[k] for k in order],
                                     edgecolors=edge, linewidths=.38,zorder=3))
    if projected_points is not None:
        for k,(i,j) in enumerate(inds):
            ax.plot([P[i,j,0],projected_points[k,0]],[P[i,j,1],projected_points[k,1]],color=".28",lw=1.0,ls="--",alpha=.68,zorder=5)
            ax.scatter(projected_points[k,0],projected_points[k,1],s=54,c=[plt.get_cmap("tab10")(k)],edgecolor="white",lw=1.0,zorder=6)
    if section_indices is None:
        for k,(i,j) in enumerate(inds):
            ax.scatter(P[i,j,0],P[i,j,1],s=82,c=[plt.get_cmap("tab10")(k)],edgecolor="white",lw=1.2,zorder=8,alpha=sample_alpha)
    else:
        ii, jj = section_indices
        section_xy = P[ii, jj, :2]
        section_colors = plt.get_cmap("turbo")(np.linspace(.04, .86, len(ii)))
        ax.plot(section_xy[:, 0], section_xy[:, 1], color="#1f2933", lw=2.4, alpha=.92, zorder=8)
        for k in range(len(ii) - 1):
            ax.plot(section_xy[k:k+2, 0], section_xy[k:k+2, 1],
                    color=section_colors[k], lw=4.2, solid_capstyle="round", zorder=9)
        ax.scatter(section_xy[:, 0], section_xy[:, 1], s=84, c=section_colors,
                   edgecolor="white", lw=1.15, zorder=10, alpha=sample_alpha)
    xy=P[:,:,:2].reshape(-1,2)
    if plane_xy is not None: xy=np.vstack([xy,plane_xy,projected_points[:,:2]])
    lo=xy.min(0); hi=xy.max(0); pad=.06*np.max(hi-lo)
    ax.set(xlim=(lo[0]-pad,hi[0]+pad),ylim=(lo[1]-pad,hi[1]+pad)); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title,pad=2)


def add_fig_arrow(fig, a, b, text=""):
    p=FancyArrowPatch(a,b,transform=fig.transFigure,arrowstyle="-|>",mutation_scale=18,lw=2.2,color=".08")
    fig.patches.append(p)
    if text: fig.text((a[0]+b[0])/2,(a[1]+b[1])/2+.035,text,ha="center",fontsize=11)


def draw_projection_plane(ax, surface, title="PCA projection", color_reference=None):
    X,Y,Z=surface; points=np.stack([X,Y,Z],axis=-1); flat=points.reshape(-1,3); centered=flat-flat.mean(axis=0,keepdims=True)
    _u,_s,vt=np.linalg.svd(centered,full_matrices=False); scores=np.einsum("ij,kj->ik",centered,vt[:2]).reshape(*X.shape,2)
    lo=np.nanmin(scores.reshape(-1,2),axis=0); hi=np.nanmax(scores.reshape(-1,2),axis=0)
    norm=2*(scores-lo)/(hi-lo+1e-12)-1
    origin=np.array([-.05,-.05]); basis1=np.array([1.55,.16]); basis2=np.array([.34,.66])
    Q=origin+norm[...,0,None]*.5*basis1+norm[...,1,None]*.5*basis2
    corners=np.array([origin-.5*basis1-.5*basis2,origin+.5*basis1-.5*basis2,
                      origin+.5*basis1+.5*basis2,origin-.5*basis1+.5*basis2])
    ax.add_collection(PolyCollection([corners],facecolors=[(.92,.94,.95,1)],edgecolors=[(.26,.30,.33,.78)],linewidths=1.2,zorder=0))
    reference = surface if color_reference is None else color_reference
    angle=np.mod(np.arctan2(reference[1],reference[0]),2*np.pi); colors=plt.get_cmap("turbo")(angle/(2*np.pi)); colors[...,3]=.78
    polygons=[]; facecolors=[]
    for i in range(Q.shape[0]-1):
        for j in range(Q.shape[1]-1):
            polygons.append(Q[[i,i,i+1,i+1],[j,j+1,j+1,j],:]); facecolors.append(colors[i,j])
    ax.add_collection(PolyCollection(polygons,facecolors=facecolors,edgecolors=(.38,.38,.38,.34),linewidths=.35,zorder=1))
    inds=[(7,8),(12,27),(22,15),(30,30)]
    for k,(i,j) in enumerate(inds):
        ax.scatter(Q[i,j,0],Q[i,j,1],s=58,c=[plt.get_cmap("tab10")(k)],edgecolor="white",lw=1.0,zorder=3)
    start=origin-.43*basis1-.43*basis2
    ax.annotate("",xy=start+.34*basis1,xytext=start,arrowprops=dict(arrowstyle="-|>",lw=1.4,color=".18"))
    ax.annotate("",xy=start+.34*basis2,xytext=start,arrowprops=dict(arrowstyle="-|>",lw=1.4,color=".18"))
    ax.text(*(start+.39*basis1),"PC1",fontsize=8.5,ha="center",va="center")
    ax.text(*(start+.40*basis2),"PC2",fontsize=8.5,ha="center",va="center")
    xy=np.vstack([corners,Q.reshape(-1,2)]); pad=.10*np.max(np.ptp(xy,axis=0)); ax.set(xlim=(xy[:,0].min()-pad,xy[:,0].max()+pad),ylim=(xy[:,1].min()-pad,xy[:,1].max()+pad)); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title,fontsize=11.5,pad=0)


def add_projection_arrows(fig, x_positions, y_top, y_bottom):
    for x in x_positions:
        arrow=FancyArrowPatch((x,y_top),(x,y_bottom),transform=fig.transFigure,arrowstyle="-|>",mutation_scale=15,lw=1.8,color=".16")
        fig.patches.append(arrow)


def figure1(nonlinear_rotated: bool = False) -> None:
    surfaces=nonlinear_rotated_surface_data() if nonlinear_rotated else surface_data()
    color_reference=surfaces[0] if nonlinear_rotated else None
    arrow_label="" if nonlinear_rotated else "transformation"
    suffix="_nonlinear_rotated" if nonlinear_rotated else ""
    titles=["Input representation","Intermediate population","Downstream population"]
    if nonlinear_rotated:
        ii, jj, theta = hierarchy_section_indices(surfaces[0][0].shape)
        fig=plt.figure(figsize=(13.4,4.85))
        gs=fig.add_gridspec(1,3,wspace=.24)
        upper=[fig.add_subplot(gs[0,i]) for i in range(3)]
        for ax,s,t in zip(upper,surfaces,titles):
            draw_surface(ax,s,t,color_reference=color_reference,grey_surface=True,section_indices=(ii,jj))
        for ax in upper:
            ax.set_title("")
        for x,title in zip((.18,.50,.82),titles):
            fig.text(x,.955,title,ha="center",va="top",fontsize=15)
        add_fig_arrow(fig,(.30,.52),(.38,.52),arrow_label)
        add_fig_arrow(fig,(.63,.52),(.71,.52),arrow_label)
        fig.text(.50,.075,
                 "The same sampled neighborhood is transformed across stages while preserving its ordered geometric relationships.",
                 ha="center",va="center",fontsize=12.5,color=".22")
        fig.subplots_adjust(left=.025,right=.985,bottom=.13,top=.90)
        base=save(fig,"figure1_geometry_hierarchy_exaggerated"+suffix)
        np.savez_compressed(base.with_suffix(".npz"),
                            **{f"stage{i}_{a}":s[j] for i,s in enumerate(surfaces) for j,a in enumerate("xyz")},
                            section_i=ii, section_j=jj, section_theta=theta)
    else:
        fig=plt.figure(figsize=(13.2,7.0)); gs=fig.add_gridspec(2,3,height_ratios=[1.12,.78],hspace=.24,wspace=.30)
        upper=[fig.add_subplot(gs[0,i]) for i in range(3)]; lower=[fig.add_subplot(gs[1,i]) for i in range(3)]
        for ax,s,t in zip(upper,surfaces,titles): draw_surface(ax,s,t,color_reference=color_reference)
        for ax,s in zip(lower,surfaces): draw_projection_plane(ax,s,color_reference=color_reference)
        add_fig_arrow(fig,(.30,.73),(.38,.73),arrow_label); add_fig_arrow(fig,(.63,.73),(.71,.73),arrow_label)
        add_projection_arrows(fig,[.17,.50,.83],.54,.47)
        fig.subplots_adjust(left=.025,right=.985,bottom=.035,top=.94)
        base=save(fig,"figure1_geometry_hierarchy_exaggerated"+suffix)
        np.savez_compressed(base.with_suffix(".npz"), **{f"stage{i}_{a}":s[j] for i,s in enumerate(surfaces) for j,a in enumerate("xyz")})

    fig=plt.figure(figsize=(13.2,8.2)); gs=fig.add_gridspec(3,3,height_ratios=[1.08,.72,.45],hspace=.20,wspace=.30)
    upper=[fig.add_subplot(gs[0,i]) for i in range(3)]; lower=[fig.add_subplot(gs[1,i]) for i in range(3)]
    for ax,s,t in zip(upper,surfaces,titles): draw_surface(ax,s,t,color_reference=color_reference)
    if nonlinear_rotated:
        for x,ax,title in zip((.18,.50,.82),upper,titles):
            ax.set_title("")
            fig.text(x,.965,title,ha="center",va="top",fontsize=15)
    for ax,s in zip(lower,surfaces): draw_projection_plane(ax,s,color_reference=color_reference)
    add_fig_arrow(fig,(.30,.79),(.38,.79)); add_fig_arrow(fig,(.63,.79),(.71,.79))
    if not nonlinear_rotated:
        add_projection_arrows(fig,[.17,.50,.83],.63,.57)
    else:
        for projection_ax in lower:
            position=projection_ax.get_position()
            projection_ax.set_position([position.x0,position.y0+.04,position.width,position.height])
    ax=fig.add_subplot(gs[2,:]); ax.axis("off")
    box=dict(boxstyle="square,pad=.25",facecolor="white",edgecolor=".75",linewidth=1.0)
    ax.text(.10,.62,r"Sampling probability $p(\theta)$",fontsize=13.5,ha="center",bbox=box)
    ax.annotate("",xy=(.31,.62),xytext=(.22,.62),arrowprops=dict(arrowstyle="-|>",lw=2.2))
    ax.text(.49,.62,"If efficient coding reallocates resources",fontsize=13.5,ha="center",bbox=box)
    ax.annotate("",xy=(.76,.62),xytext=(.67,.62),arrowprops=dict(arrowstyle="-|>",lw=2.2))
    ax.text(.88,.62,"Predicted neural allocation",fontsize=13.5,ha="center",bbox=box)
    ax.text(.50,.13,"Geometry constrains representational relationships; sampling may modulate allocation over that geometry.",ha="center",fontsize=12.5,color=".25")
    save(fig,"figure1_geometry_sampling_efficient_coding"+suffix)


def plot_pd(ax, az, title="Preferred heading density", color="#2C6DB2"):
    c,p,n=hist_percent(az); sm=periodic_smooth(p,1.0)
    ax.bar(c,p,width=18,color=color,alpha=.75,edgecolor="white",lw=.7); ax.plot(c,sm,color="black",lw=3)
    mark_fb(ax); ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel="Preferred azimuth (deg)",ylabel="Neurons (%)"); ax.set_title(title); style_axis(ax)
    return c,p,n,sm


def plot_width(ax, df, title="Tuning widths", color="#2C6DB2"):
    x=df.PD_az_plot_deg.to_numpy(float)%360; y=df.FWHM_width_deg.to_numpy(float); ok=np.isfinite(x)&np.isfinite(y)
    ax.scatter(x[ok],y[ok],s=52,color=color,alpha=.72,edgecolor="white",lw=.7)
    c,m,se=circular_running_mean(x[ok],y[ok],step_deg=10,window_deg=45,min_n=6); good=np.isfinite(m)
    ax.plot(c[good],m[good],color="black",lw=3); ax.fill_between(c[good],m[good]-se[good],m[good]+se[good],color="black",alpha=.12,lw=0)
    mark_fb(ax); ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel="Preferred azimuth (deg)",ylabel="FWHM width (deg)"); ax.set_title(title); style_axis(ax)
    return c,m,se


def mstd_fi_zero_elevation_curve(fi):
    az=np.asarray(fi["az_vals"],float)
    els=np.asarray(fi["el_vals"],float)
    raw=np.asarray(fi["F_azimuth"],float)[int(np.argmin(abs(els)))]
    return az,raw,raw/np.nanmax(raw)


def plot_fi(ax, fi, title="Density-discriminability mismatch", density_az=None):
    az,_,y=mstd_fi_zero_elevation_curve(fi)
    if density_az is not None:
        c,p,_=plot_pd_data(density_az); d=periodic_smooth(p,1); d/=d.max(); ax.plot(c,d,color="#2C6DB2",lw=3,label="Preferred density")
    ax.plot(az,y,color="#D55E00",lw=3,label="Fisher information"); mark_fb(ax)
    ax.set(xlim=(0,360),ylim=(0,1.08),xticks=[0,90,180,270,360],xlabel="Azimuth (deg)",ylabel="Normalized value"); ax.set_title(title); style_axis(ax)
    if density_az is not None: ax.legend(frameon=False,loc="upper left")
    return az,y


def plot_pd_data(az): return hist_percent(az)


def classical_mds(D: np.ndarray, dimensions: int = 2) -> np.ndarray:
    """Classical metric MDS from a dissimilarity matrix."""
    D = np.asarray(D, float)
    n = D.shape[0]
    J = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * np.einsum("ij,jk,kl->il", J, D ** 2, J, optimize=False)
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1][:dimensions]
    return vectors[:, order] * np.sqrt(np.maximum(values[order], 0.0))[None, :]


def pca_embedding(X: np.ndarray, dimensions: int = 2) -> np.ndarray:
    """Principal-component projection of high-dimensional response vectors."""
    X = np.asarray(X, float)
    X = X - np.nanmean(X, axis=0, keepdims=True)
    X = np.nan_to_num(X, nan=0.0)
    u, s, _vt = np.linalg.svd(X, full_matrices=False)
    return u[:, :dimensions] * s[:dimensions][None, :]


def align_embedding(reference: np.ndarray, moving: np.ndarray) -> np.ndarray:
    """Rigid Procrustes alignment without changing the MDS scale."""
    ref = reference - np.mean(reference, axis=0, keepdims=True)
    mov = moving - np.mean(moving, axis=0, keepdims=True)
    u, _s, vt = np.linalg.svd(mov.T @ ref)
    return mov @ (u @ vt)


def nearest_cardinal_indices(azimuths: np.ndarray) -> Dict[int, int]:
    azimuths = np.asarray(azimuths, float) % 360.0
    return {target: int(np.argmin(np.abs(((azimuths - target + 180.0) % 360.0) - 180.0)))
            for target in (0, 90, 180, 270)}


def joint_ring_geometry(
    response_data: Dict,
    elevations: Tuple[float, float] = (0.0, 45.0),
    fit_elevations: Tuple[float, ...] | None = None,
    embedding_method: str = "mds",
):
    az = np.asarray(response_data["az_vals"], float)
    els = np.asarray(response_data["el_vals"], float)
    cube = np.asarray(response_data["X"], float).reshape(len(els), len(az), -1)
    indices = [int(np.argmin(np.abs(els - elevation))) for elevation in elevations]
    fit_indices = (
        np.arange(len(els), dtype=int)
        if fit_elevations is None
        else np.asarray([int(np.argmin(np.abs(els - elevation))) for elevation in fit_elevations], dtype=int)
    )
    full_responses = cube[fit_indices].reshape(len(fit_indices) * len(az), -1)
    full_rdm = squareform(pdist(full_responses, metric="cosine"))
    if embedding_method == "mds":
        full_embedding = classical_mds(full_rdm)
    elif embedding_method == "pca":
        full_embedding = pca_embedding(full_responses)
    else:
        raise ValueError(f"Unknown embedding method: {embedding_method}")
    fit_index_lookup = {int(index): position for position, index in enumerate(fit_indices)}
    displayed_embedding = np.vstack([
        full_embedding[fit_index_lookup[index] * len(az):(fit_index_lookup[index] + 1) * len(az)]
        for index in indices
    ])
    n = len(az)
    ring_rdms = [
        full_rdm[fit_index_lookup[index] * n:(fit_index_lookup[index] + 1) * n,
                 fit_index_lookup[index] * n:(fit_index_lookup[index] + 1) * n]
        for index in indices
    ]
    displayed_responses = np.vstack([cube[index] for index in indices])
    return az, els, full_rdm, ring_rdms[0], ring_rdms[1], full_embedding, displayed_embedding, displayed_responses


def plot_mstd_mds_comparison(ax: plt.Axes, az: np.ndarray, joint_embedding: np.ndarray) -> pd.DataFrame:
    n = len(az)
    Y0, Y45 = joint_embedding[:n], joint_embedding[n:]
    colors = plt.get_cmap("hsv")((az % 360.0) / 360.0)
    line0, = ax.plot(Y0[:, 0], Y0[:, 1], color="#286090", lw=2.3, alpha=.85)
    line45, = ax.plot(Y45[:, 0], Y45[:, 1], color="#D55E00", lw=2.3, alpha=.85)
    ax.scatter(Y0[:, 0], Y0[:, 1], s=62, c=colors, marker="o", edgecolor="white", lw=.7, zorder=4)
    ax.scatter(Y45[:, 0], Y45[:, 1], s=67, c=colors, marker="^", edgecolor="white", lw=.7, zorder=4)
    idx = nearest_cardinal_indices(az)
    for target, name in [(0, "0"), (90, "90"), (180, "180"), (270, "270")]:
        i = idx[target]
        ax.annotate(name, Y0[i], xytext=(4, 4), textcoords="offset points", fontsize=9.5)
    rows = []
    for elevation, Y in [(0, Y0), (45, Y45)]:
        lateral = float(np.linalg.norm(Y[idx[0]] - Y[idx[180]]))
        fb = float(np.linalg.norm(Y[idx[90]] - Y[idx[270]]))
        rows.append({"elevation_deg": elevation, "mds_distance_0_to_180": lateral,
                     "mds_distance_90_to_270": fb, "ratio_90_270_over_0_180": fb / lateral})
    ax.set_title("Joint MSTd MDS visualization")
    ax.set_xlabel("MDS dimension 1")
    ax.set_ylabel("MDS 2", labelpad=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend([line0, line45], ["0 deg", "+45 deg"], frameon=False, loc="upper right",
              fontsize=9.5, handlelength=1.5, labelspacing=.25)
    style_axis(ax)
    return pd.DataFrame(rows)


def mds_cardinal_summary(az: np.ndarray, joint_embedding: np.ndarray) -> pd.DataFrame:
    n=len(az); idx=nearest_cardinal_indices(az); rows=[]
    for elevation,Y in [(0,joint_embedding[:n]),(45,joint_embedding[n:])]:
        lateral=float(np.linalg.norm(Y[idx[0]]-Y[idx[180]])); fb=float(np.linalg.norm(Y[idx[90]]-Y[idx[270]]))
        rows.append({"elevation_deg":elevation,"mds_distance_0_to_180":lateral,
                     "mds_distance_90_to_270":fb,"ratio_90_270_over_0_180":fb/lateral})
    return pd.DataFrame(rows)


def plot_single_mds_ring(ax: plt.Axes, az: np.ndarray, coordinates: np.ndarray,
                         elevation: float, summary: pd.Series, limits: Tuple[float,float,float,float],
                         *, show_ylabel: bool, title_prefix: str = "MSTd MDS",
                         title_override: str | None = None,
                         axis_prefix: str = "MDS") -> None:
    coordinates=np.asarray(coordinates,float); closed=np.vstack([coordinates,coordinates[0]]); idx=nearest_cardinal_indices(az)
    ax.plot(closed[:,0],closed[:,1],color="#2C6DB2",lw=2.8)
    ax.scatter(coordinates[:,0],coordinates[:,1],s=48,color="#2C6DB2",edgecolor="white",lw=.65,zorder=3)
    ax.plot(coordinates[[idx[90],idx[270]],0],coordinates[[idx[90],idx[270]],1],color=".20",lw=1.4,ls="--")
    ax.plot(coordinates[[idx[0],idx[180]],0],coordinates[[idx[0],idx[180]],1],color=".20",lw=1.4,ls=":")
    if np.isclose(elevation,45.0):
        label_offsets={0:(12,5),90:(0,12),180:(10,8),270:(0,12)}
    else:
        label_offsets={0:(12,2),90:(0,12),180:(10,8),270:(11,-3)}
    for target in (0,90,180,270):
        point=coordinates[idx[target]]
        ax.annotate(str(target),point,xytext=label_offsets[target],textcoords="offset points",ha="center",va="center",fontsize=9,
                    bbox={"facecolor":"white","edgecolor":"none","alpha":.82,"pad":.5})
    text_x=.04 if np.isclose(elevation,45.0) else .57
    text_y=.94 if np.isclose(elevation,45.0) else .05
    text_va="top" if np.isclose(elevation,45.0) else "bottom"
    ax.text(text_x,text_y,f"d(90,270) = {summary.mds_distance_90_to_270:.2f}\nd(0,180) = {summary.mds_distance_0_to_180:.2f}",
            transform=ax.transAxes,ha="left",va=text_va,fontsize=9.5,
            bbox={"facecolor":"white","edgecolor":"none","alpha":.86,"pad":1.5})
    ax.set(xlim=limits[:2],ylim=limits[2:],xlabel=f"{axis_prefix} 1");
    if show_ylabel: ax.set_ylabel(f"{axis_prefix} 2")
    title = title_override if title_override is not None else (
        f"{title_prefix}, {elevation:+g} deg" if elevation else f"{title_prefix}, 0 deg"
    )
    ax.set_title(title)
    ax.set_box_aspect(1)
    ax.set_aspect("equal", adjustable="datalim")
    style_axis(ax)


def figure2(mds_mode: str = "separate", embedding_method: str = "mds") -> None:
    if embedding_method not in {"mds", "pca"}:
        raise ValueError(f"Unknown embedding method: {embedding_method}")
    is_pca = embedding_method == "pca"
    label_name = "PCA" if is_pca else "MDS"
    df=load_frames(["RealMSTd"])["RealMSTd"]; fi=load_fisher_summary(PUB,"RealMSTd"); az=df.PD_az_plot_deg.to_numpy(float)
    ring_az,all_elevations,full_D,D0,D45,full_Y,fullspace_displayed_Y,fullspace_displayed_X=joint_ring_geometry(
        fi, embedding_method=embedding_method
    )
    if mds_mode == "separate":
        n = len(ring_az)
        if is_pca:
            X0, X45 = fullspace_displayed_X[:n], fullspace_displayed_X[n:]
            Y0 = pca_embedding(X0)
            Y45 = align_embedding(Y0, pca_embedding(X45))
            fit_scope = "0 and 45 degree response matrices fit separately with PCA; 45 degree embedding rigidly aligned to 0 without scaling"
        else:
            Y0=classical_mds(D0)
            Y45=align_embedding(Y0,classical_mds(D45))
            fit_scope="0 and 45 degree RDMs fit separately; 45 degree embedding rigidly aligned to 0 without scaling"
        displayed_Y=np.vstack([Y0,Y45])
        title_prefix=f"MSTd {label_name}"
        output_stem=f"figure2_mstd_tuning_puzzle_separate_ring_{embedding_method}"
    elif mds_mode == "full_space":
        displayed_Y=fullspace_displayed_Y
        title_prefix=f"Full-space {label_name}"
        output_stem=f"figure2_mstd_tuning_puzzle_full_space_{embedding_method}"
        fit_scope=f"all azimuths and elevations fit jointly with {label_name}; only 0 and 45 degree rings displayed"
    elif mds_mode == "three_elevation_space":
        ring_az,all_elevations,full_D,D0,D45,full_Y,displayed_Y,_displayed_X=joint_ring_geometry(
            fi, elevations=(0.0,45.0), fit_elevations=(-45.0,0.0,45.0), embedding_method=embedding_method
        )
        title_prefix=f"Three-elevation {label_name}"
        output_stem=f"figure2_mstd_tuning_puzzle_three_elevation_{embedding_method}"
        fit_scope=f"-45, 0, and 45 degree elevation rings fit jointly with {label_name}; only 0 and 45 degree rings displayed"
    elif mds_mode == "two_elevation_space":
        ring_az,all_elevations,full_D,D0,D45,full_Y,displayed_Y,_displayed_X=joint_ring_geometry(
            fi, elevations=(0.0,45.0), fit_elevations=(0.0,45.0), embedding_method=embedding_method
        )
        title_prefix=f"Two-elevation {label_name}"
        output_stem=f"figure2_mstd_tuning_puzzle_two_elevation_{embedding_method}"
        fit_scope=f"0 and 45 degree elevation rings fit jointly with {label_name}"
    else:
        raise ValueError(f"Unknown MDS mode: {mds_mode}")
    fig=plt.figure(figsize=(16.8,9.2)); outer=fig.add_gridspec(2,1,height_ratios=[.92,1.08],hspace=.43)
    top_grid=outer[0].subgridspec(1,3,wspace=.37); top=[fig.add_subplot(top_grid[0,i]) for i in range(3)]
    plot_pd(top[0],az); plot_fi(top[1],fi,density_az=az); plot_width(top[2],df)
    top[1].set_ylim(0,1.24)
    top[1].legend(frameon=False,loc="upper right",bbox_to_anchor=(1.015,1.015))
    bottom=outer[1].subgridspec(1,5,width_ratios=[1,1,1,1,.045],wspace=.38)
    bottom_axes=[fig.add_subplot(bottom[0,i]) for i in range(4)]
    rdm_axes=[bottom_axes[0],bottom_axes[2]]
    rdm0={"RDM":D0,"azimuths":ring_az}; rdm45={"RDM":D45,"azimuths":ring_az}
    vmax=float(np.nanmax(full_D))
    im0=draw_rdm(rdm_axes[0],rdm0,"MSTd RDM, 0 deg",vmax); draw_rdm(rdm_axes[1],rdm45,"MSTd RDM, +45 deg",vmax)
    cax=fig.add_subplot(bottom[0,4]); cbar=fig.colorbar(im0,cax=cax,orientation="vertical")
    cbar.set_label("Cosine distance"); cbar.outline.set_linewidth(1.2)
    mds_stats=mds_cardinal_summary(ring_az,displayed_Y)
    cardinal=nearest_cardinal_indices(ring_az)
    for row_index,D in enumerate((D0,D45)):
        mds_stats.loc[row_index,"high_dim_cosine_distance_90_to_270"]=D[cardinal[90],cardinal[270]]
        mds_stats.loc[row_index,"high_dim_cosine_distance_0_to_180"]=D[cardinal[0],cardinal[180]]
    pad=.10; xmin,xmax=float(np.min(displayed_Y[:,0])),float(np.max(displayed_Y[:,0])); ymin,ymax=float(np.min(displayed_Y[:,1])),float(np.max(displayed_Y[:,1])); dx=xmax-xmin;dy=ymax-ymin
    if mds_mode == "two_elevation_space":
        span=max(dx,dy)
        xmid=(xmin+xmax)/2
        ymid=(ymin+ymax)/2
        limits=(xmid-(.5+pad)*span,xmid+(.5+pad)*span,ymid-(.5+pad)*span,ymid+(.5+pad)*span)
    else:
        limits=(xmin-pad*dx,xmax+pad*dx,ymin-pad*dy,ymax+pad*dy)
    mds_title_0 = f"{label_name} at 0 elevation" if mds_mode == "two_elevation_space" else None
    mds_title_45 = f"{label_name} at 45 elevation" if mds_mode == "two_elevation_space" else None
    plot_single_mds_ring(bottom_axes[1],ring_az,displayed_Y[:len(ring_az)],0,mds_stats.iloc[0],limits,
                         show_ylabel=True,title_prefix=title_prefix,title_override=mds_title_0,
                         axis_prefix=label_name)
    plot_single_mds_ring(bottom_axes[3],ring_az,displayed_Y[len(ring_az):],45,mds_stats.iloc[1],limits,
                         show_ylabel=False,title_prefix=title_prefix,title_override=mds_title_45,
                         axis_prefix=label_name)
    for l,a in zip("ABC",top): panel(a,l,fontweight="normal")
    for l,a in zip("DEFG",bottom_axes):
        y=1.18 if l in {"E","G"} else 1.11
        a.text(-.07,y,l,transform=a.transAxes,fontsize=17,fontweight="normal",va="top")
    fig.subplots_adjust(left=.065,right=.985,bottom=.075,top=.95)
    base=save(fig,output_stem)
    pd.DataFrame({"preferred_azimuth_deg":az,"width_deg":df.FWHM_width_deg}).to_csv(base.with_name(base.name+"_unit_data.csv"),index=False)
    mds_stats.to_csv(base.with_name(base.name+f"_{embedding_method}_cardinal_distances.csv"),index=False)
    np.savez_compressed(base.with_name(base.name+"_joint_geometry.npz"),azimuth_deg=ring_az,
                        elevation_deg=all_elevations,full_space_rdm=full_D,
                        rdm_elevation_0=D0,rdm_elevation_45=D45,
                        full_space_embedding_control=full_Y,displayed_embedding_elevations=np.asarray([0.0,45.0]),
                        displayed_embedding=displayed_Y,
                        full_space_mds_control=full_Y,displayed_mds_elevations=np.asarray([0.0,45.0]),
                        displayed_mds=displayed_Y,
                        mds_fit_scope=np.asarray(fit_scope),
                        embedding_method=np.asarray(embedding_method),
                        embedding_fit_scope=np.asarray(fit_scope))


def periodic_interpolated_curve(azimuth_deg: np.ndarray, values: np.ndarray, *, mode: str) -> Tuple[np.ndarray, np.ndarray]:
    azimuth_deg = np.asarray(azimuth_deg, float) % 360.0
    values = np.asarray(values, float)
    order = np.argsort(azimuth_deg)
    az = azimuth_deg[order]
    y = values[order]
    dense = np.linspace(0.0, 360.0, 361)
    if mode == "none":
        return az, y
    if mode == "cubic":
        spline = CubicSpline(np.r_[az, az[0] + 360.0], np.r_[y, y[0]], bc_type="periodic")
        return dense, spline(dense)
    if mode == "harmonic2":
        theta = np.deg2rad(az)
        design = np.column_stack([
            np.ones_like(theta),
            np.cos(theta), np.sin(theta),
            np.cos(2 * theta), np.sin(2 * theta),
        ])
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        td = np.deg2rad(dense)
        dense_design = np.column_stack([
            np.ones_like(td),
            np.cos(td), np.sin(td),
            np.cos(2 * td), np.sin(2 * td),
        ])
        return dense, np.sum(dense_design * coef[None, :], axis=1)
    raise ValueError(f"Unknown interpolation mode: {mode}")


def mstd_centroid_distance_curves(
    fi: Dict,
    *,
    elevations: Tuple[float, float] = (0.0, 45.0),
    centroid_scope: str = "joint",
    sample: str = "dense",
) -> pd.DataFrame:
    az = np.asarray(fi["az_vals"], float) % 360.0
    els = np.asarray(fi["el_vals"], float)
    X = np.asarray(fi["X"], float).reshape(len(els), len(az), -1)
    elevation_indices = [int(np.argmin(np.abs(els - elevation))) for elevation in elevations]
    if sample == "native45":
        azimuth_mask = np.isclose(np.mod(az, 45.0), 0.0, atol=1e-6)
    elif sample == "dense":
        azimuth_mask = np.ones_like(az, dtype=bool)
    else:
        raise ValueError(f"Unknown sample: {sample}")

    selected = np.concatenate([X[index, azimuth_mask, :] for index in elevation_indices], axis=0)
    fill = np.nanmean(selected, axis=0, keepdims=True)
    selected = np.where(np.isfinite(selected), selected, fill)
    joint_centroid = np.nanmean(selected, axis=0)
    rows = []
    for elevation, index in zip(elevations, elevation_indices):
        ring = np.asarray(X[index, azimuth_mask, :], float)
        ring = np.where(np.isfinite(ring), ring, fill)
        centroid = np.nanmean(ring, axis=0) if centroid_scope == "within_elevation" else joint_centroid
        if centroid_scope not in {"joint", "within_elevation"}:
            raise ValueError(f"Unknown centroid_scope: {centroid_scope}")
        distance = np.linalg.norm(ring - centroid[None, :], axis=1)
        rel = distance / (np.nanmean(distance) + 1e-12)
        for a, d, r in zip(az[azimuth_mask], distance, rel):
            rows.append({
                "elevation_deg": float(elevation),
                "azimuth_deg": float(a),
                "centroid_distance": float(d),
                "relative_centroid_distance": float(r),
                "centroid_scope": centroid_scope,
                "sample": sample,
                "n_units": int(ring.shape[1]),
            })
    return pd.DataFrame(rows)


def plot_centroid_distance_panel(
    ax: plt.Axes,
    data: pd.DataFrame,
    elevation: float,
    *,
    fit_mode: str,
    ylim: Tuple[float, float],
) -> pd.DataFrame:
    sub = data[np.isclose(data["elevation_deg"], elevation)].sort_values("azimuth_deg")
    x = sub["azimuth_deg"].to_numpy(float)
    y = sub["relative_centroid_distance"].to_numpy(float)
    xd, yd = periodic_interpolated_curve(x, y, mode=fit_mode)
    line_label = {"none": "Dense samples", "cubic": "Periodic cubic", "harmonic2": "2-harmonic fit"}[fit_mode]
    ax.plot(xd, yd, color="#6A51A3", lw=3.0, label=line_label)
    ax.scatter(x, y, s=64, color="#6A51A3", edgecolor="white", lw=.8, zorder=3, label="Sampled headings")
    mark_fb(ax)
    ax.axhline(1.0, color=".45", lw=1.5, ls=":")
    ax.set(xlim=(0, 360), ylim=ylim, xticks=[0, 90, 180, 270, 360],
           xlabel="Azimuth (deg)", ylabel="Relative distance to centroid")
    title = "MSTd centroid distance, 0 deg" if np.isclose(elevation, 0.0) else "MSTd centroid distance, +45 deg"
    ax.set_title(title, pad=9)
    style_axis(ax)
    ax.set_box_aspect(1)
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", handlelength=1.5)
    return pd.DataFrame({
        "elevation_deg": float(elevation),
        "curve_azimuth_deg": xd,
        "curve_relative_centroid_distance": yd,
        "fit_mode": fit_mode,
    })


def figure2_centroid_distance(
    *,
    centroid_scope: str = "joint",
    sample: str = "dense",
    fit_mode: str = "none",
) -> None:
    df = load_frames(["RealMSTd"])["RealMSTd"]
    fi = load_fisher_summary(PUB, "RealMSTd")
    az = df.PD_az_plot_deg.to_numpy(float)
    ring_az, all_elevations, full_D, D0, D45, _full_Y, _displayed_Y, _displayed_X = joint_ring_geometry(
        fi, elevations=(0.0, 45.0), fit_elevations=(0.0, 45.0), embedding_method="mds"
    )
    centroid = mstd_centroid_distance_curves(fi, centroid_scope=centroid_scope, sample=sample)
    ylim_values = centroid["relative_centroid_distance"].to_numpy(float)
    span_pad = .10 * (np.nanmax(ylim_values) - np.nanmin(ylim_values) + 1e-12)
    ylim = (float(np.nanmin(ylim_values) - span_pad), float(np.nanmax(ylim_values) + span_pad))

    fig = plt.figure(figsize=(16.8, 9.2))
    outer = fig.add_gridspec(2, 1, height_ratios=[.92, 1.08], hspace=.43)
    top_grid = outer[0].subgridspec(1, 3, wspace=.37)
    top = [fig.add_subplot(top_grid[0, i]) for i in range(3)]
    plot_pd(top[0], az)
    plot_fi(top[1], fi, density_az=az)
    plot_width(top[2], df)
    top[1].set_ylim(0, 1.24)
    top[1].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.015, 1.015))

    bottom = outer[1].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, .045], wspace=.38)
    bottom_axes = [fig.add_subplot(bottom[0, i]) for i in range(4)]
    rdm0 = {"RDM": D0, "azimuths": ring_az}
    rdm45 = {"RDM": D45, "azimuths": ring_az}
    vmax = float(np.nanmax(full_D))
    im0 = draw_rdm(bottom_axes[0], rdm0, "MSTd RDM, 0 deg", vmax)
    draw_rdm(bottom_axes[2], rdm45, "MSTd RDM, +45 deg", vmax)
    cax = fig.add_subplot(bottom[0, 4])
    cbar = fig.colorbar(im0, cax=cax, orientation="vertical")
    cbar.set_label("Cosine distance")
    cbar.outline.set_linewidth(1.2)

    curve_tables = [
        plot_centroid_distance_panel(bottom_axes[1], centroid, 0.0, fit_mode=fit_mode, ylim=ylim),
        plot_centroid_distance_panel(bottom_axes[3], centroid, 45.0, fit_mode=fit_mode, ylim=ylim),
    ]
    for l, a in zip("ABC", top):
        panel(a, l, fontweight="normal")
    for l, a in zip("DEFG", bottom_axes):
        a.text(-.08, 1.18, l, transform=a.transAxes, fontsize=17, fontweight="normal", va="top")
    fig.subplots_adjust(left=.065, right=.985, bottom=.075, top=.95)
    output_stem = f"figure2_mstd_tuning_puzzle_two_elevation_centroid_{centroid_scope}_{sample}_{fit_mode}"
    base = save(fig, output_stem)
    pd.DataFrame({"preferred_azimuth_deg": az, "width_deg": df.FWHM_width_deg}).to_csv(
        base.with_name(base.name + "_unit_data.csv"), index=False
    )
    centroid.to_csv(base.with_name(base.name + "_centroid_distance_samples.csv"), index=False)
    pd.concat(curve_tables, ignore_index=True).to_csv(base.with_name(base.name + "_centroid_distance_curves.csv"), index=False)
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        azimuth_deg=ring_az,
        elevation_deg=all_elevations,
        rdm_elevation_0=D0,
        rdm_elevation_45=D45,
        centroid_sample_azimuth_deg=centroid["azimuth_deg"].to_numpy(float),
        centroid_sample_elevation_deg=centroid["elevation_deg"].to_numpy(float),
        centroid_distance=centroid["centroid_distance"].to_numpy(float),
        relative_centroid_distance=centroid["relative_centroid_distance"].to_numpy(float),
        centroid_scope=np.asarray(centroid_scope),
        sample=np.asarray(sample),
        fit_mode=np.asarray(fit_mode),
    )


def mstd_sorted_tuning_heatmap() -> None:
    """Plot all recorded MSTd azimuth tuning curves at zero elevation."""
    data=load_response_npz(PUB,"Real_MSTd")
    az=np.asarray(data["az_vals"],float); els=np.asarray(data["el_vals"],float)
    responses=response_grid(data)[int(np.argmin(np.abs(els))),:,:]
    responses=np.asarray(responses,float)
    fill=np.nanmean(responses,axis=0,keepdims=True)
    responses=np.where(np.isfinite(responses),responses,fill)

    step=float(np.median(np.diff(np.sort(az))))
    sigma_deg=float(np.asarray(data.get("tuning_smooth_sigma_deg",7.5)).item())
    smoothed=gaussian_filter1d(responses,sigma=sigma_deg/step,axis=0,mode="wrap")
    az_fit=np.r_[az,360.0]
    response_fit=np.vstack([smoothed,smoothed[0]])
    az_fine=np.arange(0.0,360.0,1.0)
    interpolated=CubicSpline(az_fit,response_fit,axis=0,bc_type="periodic")(az_fine)

    minima=np.nanmin(interpolated,axis=0,keepdims=True)
    ranges=np.nanmax(interpolated,axis=0,keepdims=True)-minima
    normalized=(interpolated-minima)/np.where(ranges>1e-12,ranges,1.0)
    preferred_index=np.nanargmax(normalized,axis=0)
    order=np.argsort(preferred_index,kind="stable")
    heatmap=normalized[:,order].T

    fig,ax=plt.subplots(figsize=(8.6,6.4))
    im=ax.imshow(heatmap,origin="lower",aspect="auto",interpolation="nearest",
                 extent=[0,360,0,heatmap.shape[0]],cmap="viridis",vmin=0,vmax=1)
    ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel="Azimuth (deg)",
           ylabel="MSTd neurons (sorted by preferred azimuth)")
    ax.set_title("MSTd tuning curves at 0 deg elevation",pad=10)
    style_axis(ax)
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.025)
    cb.set_label("Within-neuron normalized response")
    cb.outline.set_visible(False); cb.ax.tick_params(width=1.4,length=4.5,labelsize=10.5)
    fig.subplots_adjust(left=.14,right=.91,bottom=.13,top=.92)
    base=save(fig,"mstd_sorted_tuning_curves_0_elevation")
    np.savez_compressed(base.with_name(base.name+"_source_data.npz"),
                        sampled_azimuth_deg=az,sampled_raw_response=responses,
                        interpolated_azimuth_deg=az_fine,interpolated_smoothed_response=interpolated,
                        displayed_normalized_response=heatmap,sorted_unit_index=order,
                        preferred_azimuth_deg=az_fine[preferred_index],
                        elevation_deg=float(els[int(np.argmin(np.abs(els)))]),
                        smoothing_sigma_deg=sigma_deg)
    pd.DataFrame({"display_row":np.arange(len(order)),"unit_index":order,
                  "preferred_azimuth_deg":az_fine[preferred_index[order]]}).to_csv(
                      base.with_name(base.name+"_sorting.csv"),index=False)


def heading_curves(z):
    az=np.asarray(z["azimuth_values"],float)%360; sp=np.asarray(z["speed_values_mps"],float); edges=np.asarray(z["speed_bin_edges_mps"],float)
    bins=np.linspace(0,360,37); centers=(bins[:-1]+bins[1:])/2; rows=[]
    for i,name in enumerate(["Slow","Medium","Fast"]):
        m=(sp>=edges[i])&(sp<(edges[i+1] if i<2 else edges[i+1]+1e-12)); n,_=np.histogram(az[m],bins); d=n/(max(n.sum(),1)*(bins[1]-bins[0])); rows.append((name,d,n))
    return centers,rows


def draw_heading_1d(axs,z):
    centers,rows=heading_curves(z); colors=["#4C78A8","#59A14F","#E15759"]
    ymax=max(r[1].max() for r in rows)*1.15
    for ax,(name,d,_),color in zip(np.atleast_1d(axs),rows,colors):
        ax.bar(centers,d,width=9.2,color=color,alpha=.84,edgecolor="white",lw=.5); mark_fb(ax); ax.set_title(name); ax.set(xlim=(0,360),ylim=(0,ymax),xticks=[0,90,180,270,360],ylabel="Density"); style_axis(ax)
    np.atleast_1d(axs)[-1].set_xlabel("Azimuth (deg)")
    return centers,rows


def draw_heading_2d(ax,z):
    D=np.asarray(z["joint_density"],float)
    D=gaussian_filter1d(gaussian_filter1d(D,0.65,axis=0,mode="wrap"),0.65,axis=1,mode="nearest")
    ae=np.asarray(z["joint_az_bin_edges"],float); ee=np.asarray(z["joint_el_bin_edges"],float)
    finite=D[np.isfinite(D) & (D > 0)]
    norm=PowerNorm(gamma=0.55,vmin=0.0,vmax=float(np.nanpercentile(finite,99.5)) if finite.size else None)
    im=ax.pcolormesh(ae,ee,D.T,cmap="magma",norm=norm,shading="auto",edgecolors="none",rasterized=True)
    ax.set(xlim=(0,360),ylim=(-90,90),xticks=[0,90,180,270,360],yticks=[-90,-45,0,45,90],xlabel="Azimuth (deg)",ylabel="Elevation (deg)")
    ax.set_title("Joint heading distribution")
    style_axis(ax)
    return im


def draw_heading_histogram_with_speed_inset(ax,z,hc,hp,hs, *, font_scale: float = 1.0):
    ax.bar(hc,hp,width=9,color="#008C7D",alpha=.78,edgecolor="white",lw=.55)
    ax.plot(hc,hs,color="black",lw=3); mark_fb(ax)
    ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel="Heading azimuth (deg)",ylabel="Samples (%)")
    ax.set_title("Macaque heading distribution across azimuths"); style_axis(ax)
    iax=inset_axes(ax,width="41%",height="48%",loc="upper right",borderpad=.78)
    centers,rows=heading_curves(z); colors=["#4C78A8","#59A14F","#E15759"]
    ymax=0.0
    for (name,d,_),color in zip(rows,colors):
        y=d*1000
        ymax=max(ymax,float(np.nanmax(y)))
        iax.plot(centers,y,color=color,lw=2.35,label=name)
    iax.set(xlim=(0,360),ylim=(0,max(0.1,ymax*1.33)),xticks=[0,180,360],ylabel="%",xlabel="Azimuth")
    iax.tick_params(labelsize=8.5*font_scale,width=1.2*font_scale,length=4,pad=2)
    iax.spines["top"].set_visible(False); iax.spines["right"].set_visible(False)
    iax.spines["left"].set_linewidth(1.3); iax.spines["bottom"].set_linewidth(1.3)
    iax.xaxis.label.set_size(8.5*font_scale)
    iax.yaxis.label.set_size(8.5*font_scale)
    iax.set_facecolor("white"); iax.legend(frameon=False,fontsize=8.2*font_scale,loc="upper right",handlelength=1.35,labelspacing=.18)


def figure3() -> None:
    z=np.load(PUB/"head_movement_distributions.npz",allow_pickle=False)
    fig,axs=plt.subplots(3,1,figsize=(6.1,7.1),sharex=True,sharey=True); centers,rows=draw_heading_1d(axs,z); fig.subplots_adjust(left=.16,right=.98,bottom=.10,top=.95,hspace=.32); base=save(fig,"figure3_macaque_heading_by_speed")
    pd.DataFrame({"azimuth_deg":np.tile(centers,3),"speed_bin":np.repeat([r[0] for r in rows],len(centers)),"density":np.concatenate([r[1] for r in rows]),"count":np.concatenate([r[2] for r in rows])}).to_csv(base.with_name(base.name+"_source_data.csv"),index=False)
    fig,axs=plt.subplots(1,2,figsize=(13.0,5.25),gridspec_kw={"width_ratios":[1,1.12]})
    ax=axs[0]; heading_az=np.asarray(z["azimuth_values"],float)%360; hc,hp,_=hist_percent(heading_az,width=10); hs=periodic_smooth(hp,1.4)
    draw_heading_histogram_with_speed_inset(ax,z,hc,hp,hs)
    ax2=axs[1]; im=draw_heading_2d(ax2,z); cb=fig.colorbar(im,ax=ax2,pad=.025,fraction=.046); cb.set_label(r"Probability density (deg$^{-2}$)"); cb.outline.set_linewidth(1.3)
    panel(axs[0],"A",fontweight="normal"); panel(axs[1],"B",fontweight="normal")
    fig.subplots_adjust(left=.075,right=.955,bottom=.14,top=.90,wspace=.34); save(fig,"figure3_macaque_heading_histogram_and_joint_distribution")

    fi=load_fisher_summary(PUB,"RealMSTd")
    fi_az,fi_zero,fi_display=mstd_fi_zero_elevation_curve(fi)
    heading_display=hs/np.nanmax(hs)
    fig=plt.figure(figsize=(17.0,5.15))
    grid=fig.add_gridspec(1,3,width_ratios=[1.08,1.12,.98],wspace=.36)
    ax_hist=fig.add_subplot(grid[0,0]); ax_fi=fig.add_subplot(grid[0,1],sharex=ax_hist)
    ax_joint=fig.add_subplot(grid[0,2])
    draw_heading_histogram_with_speed_inset(ax_hist,z,hc,hp,hs)
    ax_fi.plot(hc,heading_display,color="#008C7D",lw=3.0,label="Heading frequency")
    ax_fi.plot(fi_az,fi_display,color="#D55E00",lw=3.0,label="MSTd FI, 0 deg")
    mark_fb(ax_fi)
    ax_fi.set(xlim=(0,360),ylim=(0,1.24),xticks=[0,90,180,270,360],
              xlabel="Azimuth (deg)",ylabel="Within-curve normalized value")
    ax_fi.set_title("Heading frequency and MSTd discriminability")
    style_axis(ax_fi)
    ax_fi.legend(frameon=False,fontsize=10.0,loc="upper center",ncol=2,
                 bbox_to_anchor=(.5,1.01),handlelength=1.7,columnspacing=.8)
    im=draw_heading_2d(ax_joint,z)
    cb=fig.colorbar(im,ax=ax_joint,pad=.025,fraction=.052)
    cb.set_label(r"Probability density")
    cb.set_ticks([float(im.norm.vmin), float(im.norm.vmax)])
    cb.set_ticklabels(["Low", "High"])
    cb.outline.set_linewidth(1.3)
    for label,axis in zip("ABC",(ax_hist,ax_fi,ax_joint)): panel(axis,label,fontweight="normal")
    fig.subplots_adjust(left=.060,right=.965,bottom=.17,top=.86)
    base=save(fig,"figure3_macaque_heading_histogram_fisher_and_joint_distribution")
    np.savez_compressed(base.with_name(base.name+"_source_data.npz"),
                        heading_azimuth_deg=heading_az,
                        heading_histogram_azimuth_deg=hc,heading_histogram_percent=hp,
                        heading_histogram_display_smooth_percent=hs,
                        heading_display_normalized=heading_display,
                        mstd_fisher_azimuth_deg=fi_az,mstd_fisher_elevation_deg=0.0,
                        mstd_fisher_raw=fi_zero,mstd_fisher_display_normalized=fi_display,
                        joint_azimuth_edges_deg=np.asarray(z["joint_az_bin_edges"],float),
                        joint_elevation_edges_deg=np.asarray(z["joint_el_bin_edges"],float),
                        macaque_joint_density=np.asarray(z["joint_density"],float))


def figure3_larger_fonts() -> None:
    z=np.load(PUB/"head_movement_distributions.npz",allow_pickle=False)
    fi=load_fisher_summary(PUB,"RealMSTd")
    fi_az,fi_zero,fi_display=mstd_fi_zero_elevation_curve(fi)
    heading_az=np.asarray(z["azimuth_values"],float)%360
    hc,hp,_=hist_percent(heading_az,width=10)
    hs=periodic_smooth(hp,1.4)
    heading_display=hs/np.nanmax(hs)
    scaled={
        "font.size":17.5,
        "axes.titlesize":18.75,
        "axes.labelsize":17.5,
        "xtick.labelsize":15.6,
        "ytick.labelsize":15.6,
        "legend.fontsize":13.8,
    }
    with plt.rc_context(scaled):
        fig=plt.figure(figsize=(18.8,5.95))
        grid=fig.add_gridspec(1,3,width_ratios=[1.12,1.13,.98],wspace=.40)
        ax_hist=fig.add_subplot(grid[0,0]); ax_fi=fig.add_subplot(grid[0,1],sharex=ax_hist)
        ax_joint=fig.add_subplot(grid[0,2])
        draw_heading_histogram_with_speed_inset(ax_hist,z,hc,hp,hs,font_scale=1.25)
        ax_fi.plot(hc,heading_display,color="#008C7D",lw=3.4,label="Heading frequency")
        ax_fi.plot(fi_az,fi_display,color="#D55E00",lw=3.4,label="MSTd FI, 0 deg")
        mark_fb(ax_fi)
        ax_fi.set(xlim=(0,360),ylim=(0,1.30),xticks=[0,90,180,270,360],
                  xlabel="Azimuth (deg)",ylabel="Within-curve normalized value")
        ax_fi.set_title("Heading frequency and MSTd discriminability")
        style_axis(ax_fi)
        ax_fi.legend(frameon=False,loc="upper center",ncol=2,
                     bbox_to_anchor=(.5,1.035),handlelength=1.7,columnspacing=.8)
        im=draw_heading_2d(ax_joint,z)
        cb=fig.colorbar(im,ax=ax_joint,pad=.025,fraction=.052)
        cb.set_label(r"Probability density")
        cb.set_ticks([float(im.norm.vmin), float(im.norm.vmax)])
        cb.set_ticklabels(["Low", "High"])
        cb.ax.tick_params(labelsize=14.0,width=1.4,length=4.5)
        cb.outline.set_linewidth(1.3)
        for label,axis in zip("ABC",(ax_hist,ax_fi,ax_joint)):
            panel(axis,label,fontweight="normal",y=1.10)
        fig.subplots_adjust(left=.062,right=.965,bottom=.18,top=.84)
        base=save(fig,"figure3_macaque_heading_histogram_fisher_and_joint_distribution_larger_fonts")
        np.savez_compressed(base.with_name(base.name+"_source_data.npz"),
                            heading_azimuth_deg=heading_az,
                            heading_histogram_azimuth_deg=hc,heading_histogram_percent=hp,
                            heading_histogram_display_smooth_percent=hs,
                            heading_display_normalized=heading_display,
                            mstd_fisher_azimuth_deg=fi_az,mstd_fisher_elevation_deg=0.0,
                            mstd_fisher_raw=fi_zero,mstd_fisher_display_normalized=fi_display,
                            joint_azimuth_edges_deg=np.asarray(z["joint_az_bin_edges"],float),
                            joint_elevation_edges_deg=np.asarray(z["joint_el_bin_edges"],float),
                            macaque_joint_density=np.asarray(z["joint_density"],float))


def draw_pipeline(ax, *, box_width=.18, box_height=.50, box_y=.25, x_positions=None, decomposition_y=None):
    ax.axis("off"); xs=[.10,.42,.74] if x_positions is None else list(x_positions); names=["Optic flow","MT population","MST population"]; colors=["#3B82A0","#6B9F58","#C46A45"]
    center_y=box_y+.5*box_height
    for x,n,c in zip(xs,names,colors):
        ax.add_patch(Rectangle((x,box_y),box_width,box_height,facecolor=c,edgecolor="none",alpha=.92)); ax.text(x+.5*box_width,center_y,n,ha="center",va="center",color="white",fontsize=15)
    for a,b in zip(xs[:-1],xs[1:]): ax.annotate("",xy=(b-.015,center_y),xytext=(a+box_width+.015,center_y),arrowprops=dict(arrowstyle="-|>",lw=2.3,color=".15"))
    label_y=box_y+box_height+.055 if decomposition_y is None else float(decomposition_y)
    ax.text((xs[1]+box_width+xs[2])/2-.012,label_y,"decomposition",ha="center",va="bottom",fontsize=12.5,color=".20")
    ax.set(xlim=(0,1),ylim=(0,1))


def draw_rdm(ax,data,title,vmax=None,show_y=True):
    D=np.asarray(data["RDM"],float); az=np.asarray(data.get("azimuths",np.arange(D.shape[0])),float); vmax=float(np.nanmax(D)) if vmax is None else vmax
    im=ax.imshow(D,origin="lower",cmap=RDM_CMAP,vmin=0,vmax=vmax,interpolation="nearest")
    targets=[0,90,180,270]; idx=[int(np.argmin(abs(((az-t+180)%360)-180))) for t in targets]
    ax.set_xticks(idx,targets); ax.set_yticks(idx,targets if show_y else []); ax.set_xlabel("Azimuth (deg)");
    if show_y: ax.set_ylabel("Azimuth (deg)")
    ax.set_title(title, pad=9); ax.tick_params(width=1.5,length=5); return im


def model_column(axs,df,fi,rdm0,rdm45,title,*,show_fi_legend=True):
    plot_pd(axs[0],df.PD_az_plot_deg.to_numpy(float),title=title,color="#1B9E77"); plot_width(axs[1],df,color="#1B9E77")
    az=np.asarray(fi["az_vals"]); els=np.asarray(fi["el_vals"]); F=np.asarray(fi["F_azimuth"]); scale=max(np.nanmax(F[np.argmin(abs(els-e))]) for e in [-45,0,45])
    for e in [-45,0,45]: axs[2].plot(az,F[np.argmin(abs(els-e))]/scale,lw=2.8,color=EL_COLORS[e],label=f"{e:+g} deg")
    axs[2].set(xlim=(0,360),ylim=(0,1.06),xticks=[0,90,180,270,360],xlabel="Azimuth (deg)",ylabel="Normalized FI"); axs[2].set_title("Fisher information"); style_axis(axs[2])
    if show_fi_legend:
        axs[2].legend(frameon=False,loc="center",fontsize=9.5,handlelength=1.4,labelspacing=.3)
    vmax=max(np.nanmax(rdm0["RDM"]),np.nanmax(rdm45["RDM"])); draw_rdm(axs[3],rdm0,"RDM, 0 deg",vmax); draw_rdm(axs[4],rdm45,"RDM, +45 deg",vmax,False)


def figure4a() -> None:
    df=load_frames(["NormUniformFlow"])["NormUniformFlow"]; fi=load_fisher_summary(PUB,"NormUniformFlow"); r0=load_rdm_summary(PUB,"NormUniformFlow",0); r45=load_rdm_summary(PUB,"NormUniformFlow",45)
    fig=plt.figure(figsize=(17.5,7.4)); gs=fig.add_gridspec(2,5,height_ratios=[.52,1],hspace=.36,wspace=.52); top=fig.add_subplot(gs[0,:]); draw_pipeline(top); axs=[fig.add_subplot(gs[1,i]) for i in range(5)]; model_column(axs,df,fi,r0,r45,"Uniform-L2 preferred headings")
    for l,a in zip("BCDEF",axs):
        a.text(-.08,1.16,l,transform=a.transAxes,fontsize=17,fontweight="bold",va="top")
    top.text(-.015,1.02,"A",transform=top.transAxes,fontsize=17,fontweight="bold"); fig.subplots_adjust(left=.055,right=.985,bottom=.11,top=.95); save(fig,"figure4_uniform_l2_model_overview")


def slice_rdm(full,elev):
    az=np.asarray(full["az_vals"],float); els=np.asarray(full["el_vals"],float); X=np.asarray(full["X"],float).reshape(len(els),len(az),-1)[np.argmin(abs(els-elev))]
    return {"RDM":squareform(pdist(X,metric="cosine")),"azimuths":az}


def figure4b() -> None:
    flow=dict(np.load(PUB/"flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz")); mt=dict(np.load(PUB/"flow_mt_fullspace_rdm_fisher_no_mds__MT.npz")); mst=load_fisher_summary(PUB,"NormUniformFlow")
    reps=[("Optic flow",flow),("Model MT",mt),("Model MST",mst)]
    rdm_titles=["Optic-flow RDM","Model MT RDM","Model MST RDM"]
    sensitivity_titles=["Optic-flow Fisher metric","Model MT Fisher metric","Model MST Fisher metric"]
    rdms=[slice_rdm(d,0) if j<2 else load_rdm_summary(PUB,"NormUniformFlow",0)
          for j,(_,d) in enumerate(reps)]
    rdm_vmaxs=[float(np.nanmax(rdm["RDM"])) for rdm in rdms]
    model_df=load_frames(["NormUniformFlow"])["NormUniformFlow"]
    fig=plt.figure(figsize=(12.7,12.5)); gs=fig.add_gridspec(4,3,height_ratios=[.42,.78,1,.82],hspace=.56,wspace=.42); top=fig.add_subplot(gs[0,:]); draw_pipeline(top,box_width=.20,box_height=.62,box_y=.06,x_positions=[.03,.40,.77],decomposition_y=.47)
    panel(top,"A",x=-.045,y=1.05,fontweight="normal")
    tuning_gs=gs[1,:].subgridspec(1,2,wspace=.34)
    ax_pd=fig.add_subplot(tuning_gs[0,0]); plot_pd(ax_pd,model_df.PD_az_plot_deg.to_numpy(float),title="Predicted heading distribution",color="#1B9E77"); panel(ax_pd,"B",fontweight="normal")
    ax_width=fig.add_subplot(tuning_gs[0,1]); plot_width(ax_width,model_df,title="Predicted tuning widths",color="#1B9E77"); panel(ax_width,"C",fontweight="normal")
    fisher_azimuths=[]; fisher_zero=[]
    for j,(name,d) in enumerate(reps):
        rdm_ax=fig.add_subplot(gs[2,j])
        rdm_image=draw_rdm(rdm_ax,rdms[j],rdm_titles[j],rdm_vmaxs[j],j==0)
        panel(rdm_ax,chr(ord("D")+j),x=-.16,y=1.16,fontweight="normal")
        bar=fig.colorbar(rdm_image,ax=rdm_ax,fraction=.046,pad=.025,shrink=.78)
        bar.set_ticks([0,rdm_vmaxs[j]/2,rdm_vmaxs[j]],
                      labels=["0",f"{rdm_vmaxs[j]/2:.2f}",f"{rdm_vmaxs[j]:.2f}"])
        bar.ax.tick_params(labelsize=9,width=1.1,length=3)
        bar.outline.set_visible(False)
        ax=fig.add_subplot(gs[3,j]); az=np.asarray(d["az_vals"],float); els=np.asarray(d["el_vals"],float); F=np.asarray(d["F_azimuth"],float)
        curve=F[int(np.argmin(abs(els)))]
        ax.plot(az,curve/np.nanmax(curve),lw=3,color=EL_COLORS[0.0])
        ax.set(xlim=(0,360),ylim=(0,1.06),xticks=[0,90,180,270,360],xlabel="Azimuth (deg)")
        ax.set_title(sensitivity_titles[j]); style_axis(ax)
        panel(ax,chr(ord("G")+j),fontweight="normal")
        if j==0: ax.set_ylabel("Normalized value")
        fisher_azimuths.append(az); fisher_zero.append(curve)
    fig.subplots_adjust(left=.075,right=.98,bottom=.07,top=.97)
    base=save(fig,"figure4_flow_mt_mst_geometry_overview_0_elevation")
    np.savez_compressed(base.with_name(base.name+"_source_data.npz"),
                        representation_names=np.asarray([name for name,_ in reps]),
                        rdm_azimuth_deg=np.asarray(rdms[0]["azimuths"],float),
                        rdm_0_elevation=np.stack([np.asarray(rdm["RDM"],float) for rdm in rdms]),
                        rdm_display_vmax_per_panel=np.asarray(rdm_vmaxs),
                        rdm_distance_metric=np.asarray("cosine distance"),
                        fisher_azimuth_deg=np.stack(fisher_azimuths),
                        fisher_raw_0_elevation=np.stack(fisher_zero),
                        fisher_display_normalized=np.stack([curve/np.nanmax(curve) for curve in fisher_zero]),
                        model_preferred_azimuth_deg=model_df.PD_az_plot_deg.to_numpy(float),
                        model_tuning_width_deg=model_df.FWHM_width_deg.to_numpy(float))


def figure5() -> None:
    specs=[("Uniform","UnnormUniformFlow"),("Macaque","MacaqueFlow"),("Noise","NoiseFlow")]; frames=load_frames([k for _,k in specs])
    fig,axs=plt.subplots(5,3,figsize=(12.2,17.8)); fig.subplots_adjust(left=.08,right=.985,bottom=.055,top=.965,wspace=.48,hspace=.58)
    for j,(name,key) in enumerate(specs):
        fi=load_fisher_summary(PUB,key); r0=load_rdm_summary(PUB,key,0); r45=load_rdm_summary(PUB,key,45); model_column(axs[:,j],frames[key],fi,r0,r45,name,show_fi_legend=(j==len(specs)-1))
        if j: 
            for i in range(3): axs[i,j].set_ylabel("")
    save(fig,"figure5_tuning_space_models_without_uniform_l2_or_mstd")


def figure6() -> None:
    z=np.load(PUB/"mstd_grid_rdm_four_representations.npz"); az=np.asarray(z["stim_az"]); el=np.asarray(z["stim_el"])
    noise=np.load(PUB/"fullspace_rdm_downsampled__Model_MSTd_Noise_Flow.npz")["RDM"]
    mats=[("Optic flow",z["RDM_Optic_flow"]),("MT",z["RDM_MT"]),("MSTd neurons",z["RDM_MSTd_neurons"]),("Uniform-L2",z["RDM_UniformmL2"]),("Uniform",z["RDM_Uniform"]),("Macaque",z["RDM_Macaque"]),("Noise",noise)]
    fig=plt.figure(figsize=(15.8,7.6)); outer=fig.add_gridspec(1,2,width_ratios=[4.8,1.7],wspace=.24)
    rdm_grid=outer[0,0].subgridspec(2,8,hspace=.17,wspace=.34)
    rdm_slots=[rdm_grid[0,1:3],rdm_grid[0,3:5],rdm_grid[0,5:7],
               rdm_grid[1,0:2],rdm_grid[1,2:4],rdm_grid[1,4:6],rdm_grid[1,6:8]]
    levels=np.unique(el); ticks=[np.where(np.isclose(el,e))[0].mean() for e in levels]; labs=[f"{e:+g}" for e in levels]
    for i,(name,D) in enumerate(mats):
        ax=fig.add_subplot(rdm_slots[i]); vmax=float(np.nanmax(D)); im=ax.imshow(D,origin="lower",cmap=RDM_CMAP,vmin=0,vmax=vmax); ax.set_title(name,pad=7); ax.set_xticks(ticks,labs); ax.set_yticks(ticks,labs if i in (0,3) else []); ax.tick_params(labelsize=9,length=3.5,width=1.2,pad=2)
        if i in (0,3): ax.set_ylabel("Elevation (deg)")
        ax.set_xlabel("Elevation (deg)",fontsize=10.5,labelpad=3)
        cax=inset_axes(ax,width="31%",height="5%",loc="lower right",borderpad=.7); cb=fig.colorbar(im,cax=cax,orientation="horizontal",ticks=[0,vmax]); cb.ax.set_xticklabels(["0",f"{vmax:.2g}"]); cb.ax.tick_params(labelsize=7,length=2,pad=1); cb.outline.set_linewidth(.7)
        panel(ax,chr(ord("A")+i),y=1.14)
    correlation_grid=outer[0,1].subgridspec(3,1,height_ratios=[1,2,1],hspace=0)
    ax=fig.add_subplot(correlation_grid[1,0]); d=pd.read_csv(PUB/"fullspace_rdm_model_vs_mstd_residualized_by_flow_downsampled.csv")
    names=["Uniform-L2","Uniform","Macaque","Noise"]
    name_map={"Uniform-L2":"Model MSTd Uniform-L2","Uniform":"Model MSTd Uniform","Macaque":"Model MSTd Macaque Sampled Flow","Noise":"Model MSTd Noise Flow"}; x=np.arange(4); w=.34
    raw=np.array([d.loc[d.model==name_map[n],"raw_spearman_model_real"].iloc[0] for n in names]); part=np.array([d.loc[d.model==name_map[n],"partial_spearman_model_real_given_flow"].iloc[0] for n in names])
    rawlo=np.array([d.loc[d.model==name_map[n],"raw_spearman_ci_low"].iloc[0] for n in names]); rawhi=np.array([d.loc[d.model==name_map[n],"raw_spearman_ci_high"].iloc[0] for n in names]); plo=np.array([d.loc[d.model==name_map[n],"partial_spearman_ci_low"].iloc[0] for n in names]); phi=np.array([d.loc[d.model==name_map[n],"partial_spearman_ci_high"].iloc[0] for n in names])
    ax.bar(x-w/2,raw,w,color="#4C78A8",label="Raw",yerr=np.vstack([raw-rawlo,rawhi-raw]),capsize=4); ax.bar(x+w/2,part,w,color="#E17C45",label="Flow-regressed",yerr=np.vstack([part-plo,phi-part]),capsize=4)
    ax.set_xticks(x,names,rotation=25,ha="right"); ax.set_ylabel("Spearman correlation\nwith MSTd RDM"); ax.set_ylim(0,1.08); ax.set_title("RDM similarity",pad=9); ax.legend(frameon=False,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.27),fontsize=10); style_axis(ax); panel(ax,"H",y=1.14)
    fig.subplots_adjust(left=.06,right=.985,bottom=.11,top=.93); save(fig,"figure6_fullspace_rdms_with_similarity")


def upper_triangle_vector(D: np.ndarray) -> np.ndarray:
    D = np.asarray(D, float)
    return D[np.triu_indices_from(D, k=1)]


def annotated_metric_matrix(matrix: np.ndarray, labels: list[str], title: str,
                            cbar_label: str, stem: str, *, correlation: bool) -> None:
    fig, ax = plt.subplots(figsize=(8.7, 7.3))
    if correlation:
        im = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1, interpolation="nearest")
    else:
        im = ax.imshow(matrix, cmap="magma_r", vmin=0, vmax=float(np.nanmax(matrix)), interpolation="nearest")
    ax.set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(labels)), labels)
    threshold = .62 * float(np.nanmax(matrix)) if not correlation else .45
    for row in range(len(labels)):
        for col in range(len(labels)):
            value = matrix[row, col]
            dark = abs(value) > threshold if correlation else value > threshold
            ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                    color="white" if dark else "black", fontsize=11.5)
    ax.set_title(title, pad=10)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.6); ax.spines["bottom"].set_linewidth(1.6)
    ax.tick_params(width=1.5, length=5)
    cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.035)
    cb.set_label(cbar_label); cb.outline.set_linewidth(1.2)
    fig.subplots_adjust(left=.24,right=.91,bottom=.22,top=.91)
    save(fig, stem)


def rdm_elevation_comparisons() -> None:
    flow = dict(np.load(PUB / "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"))
    real = load_fisher_summary(PUB, "RealMSTd")
    datasets = [
        ("Flow 0 deg", slice_rdm(flow, 0)["RDM"]),
        ("Flow +45 deg", slice_rdm(flow, 45)["RDM"]),
        ("Uniform-L2 0 deg", load_rdm_summary(PUB, "NormUniformFlow", 0)["RDM"]),
        ("Uniform-L2 +45 deg", load_rdm_summary(PUB, "NormUniformFlow", 45)["RDM"]),
        ("MSTd 0 deg", slice_rdm(real, 0)["RDM"]),
        ("MSTd +45 deg", slice_rdm(real, 45)["RDM"]),
    ]
    labels = [label for label, _D in datasets]
    vectors = [upper_triangle_vector(D) for _label, D in datasets]
    correlations = np.eye(len(vectors))
    distances = np.zeros_like(correlations)
    standardized = [(v - np.mean(v)) / max(np.std(v, ddof=1), 1e-12) for v in vectors]
    for row in range(len(vectors)):
        for col in range(len(vectors)):
            correlations[row, col] = spearmanr(vectors[row], vectors[col]).statistic
            distances[row, col] = np.linalg.norm(standardized[row] - standardized[col])
    pd.DataFrame(correlations, index=labels, columns=labels).to_csv(
        OUT / "rdm_0_45_spearman_correlation_matrix.csv"
    )
    pd.DataFrame(distances, index=labels, columns=labels).to_csv(
        OUT / "rdm_0_45_zscored_euclidean_distance_matrix.csv"
    )
    annotated_metric_matrix(
        correlations, labels, "RDM pattern similarity across representations and elevations",
        "Spearman correlation", "rdm_0_45_spearman_correlation_comparison", correlation=True,
    )
    annotated_metric_matrix(
        distances, labels, "RDM pattern distance across representations and elevations",
        "Euclidean distance between z-scored RDM vectors",
        "rdm_0_45_zscored_euclidean_distance_comparison", correlation=False,
    )


def rdm_elevation_cosine_distance_comparison() -> None:
    flow = dict(np.load(PUB / "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"))
    real = load_fisher_summary(PUB, "RealMSTd")
    datasets = [
        ("Flow 0 deg", slice_rdm(flow, 0)["RDM"]),
        ("Flow +45 deg", slice_rdm(flow, 45)["RDM"]),
        ("Uniform-L2 0 deg", load_rdm_summary(PUB, "NormUniformFlow", 0)["RDM"]),
        ("Uniform-L2 +45 deg", load_rdm_summary(PUB, "NormUniformFlow", 45)["RDM"]),
        ("Macaque-stat 0 deg", load_rdm_summary(PUB, "MacaqueFlow", 0)["RDM"]),
        ("Macaque-stat +45 deg", load_rdm_summary(PUB, "MacaqueFlow", 45)["RDM"]),
        ("MSTd 0 deg", slice_rdm(real, 0)["RDM"]),
        ("MSTd +45 deg", slice_rdm(real, 45)["RDM"]),
    ]
    labels = [label for label, _D in datasets]
    vectors = [upper_triangle_vector(D) for _label, D in datasets]
    distances = np.zeros((len(vectors), len(vectors)), dtype=float)
    for row in range(len(vectors)):
        for col in range(len(vectors)):
            a = np.asarray(vectors[row], float)
            b = np.asarray(vectors[col], float)
            ok = np.isfinite(a) & np.isfinite(b)
            denom = float(np.linalg.norm(a[ok]) * np.linalg.norm(b[ok]))
            distances[row, col] = 1.0 - float(np.dot(a[ok], b[ok]) / denom) if denom > 0 else np.nan
    pd.DataFrame(distances, index=labels, columns=labels).to_csv(
        OUT / "rdm_0_45_cosine_distance_matrix_with_macaque.csv"
    )
    annotated_metric_matrix(
        distances,
        labels,
        "RDM cosine distance across representations and elevations",
        "Cosine distance between RDM vectors",
        "rdm_0_45_cosine_distance_comparison_with_macaque",
        correlation=False,
    )


def rdm_elevation_raw_euclidean_distance_comparison() -> None:
    flow = dict(np.load(PUB / "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"))
    real = load_fisher_summary(PUB, "RealMSTd")
    datasets = [
        ("Flow 0 deg", slice_rdm(flow, 0)["RDM"]),
        ("Flow +45 deg", slice_rdm(flow, 45)["RDM"]),
        ("Uniform-L2 0 deg", load_rdm_summary(PUB, "NormUniformFlow", 0)["RDM"]),
        ("Uniform-L2 +45 deg", load_rdm_summary(PUB, "NormUniformFlow", 45)["RDM"]),
        ("Macaque-stat 0 deg", load_rdm_summary(PUB, "MacaqueFlow", 0)["RDM"]),
        ("Macaque-stat +45 deg", load_rdm_summary(PUB, "MacaqueFlow", 45)["RDM"]),
        ("MSTd 0 deg", slice_rdm(real, 0)["RDM"]),
        ("MSTd +45 deg", slice_rdm(real, 45)["RDM"]),
    ]
    labels = [label for label, _D in datasets]
    vectors = [upper_triangle_vector(D) for _label, D in datasets]
    distances = np.zeros((len(vectors), len(vectors)), dtype=float)
    for row in range(len(vectors)):
        for col in range(len(vectors)):
            a = np.asarray(vectors[row], float)
            b = np.asarray(vectors[col], float)
            ok = np.isfinite(a) & np.isfinite(b)
            distances[row, col] = float(np.linalg.norm(a[ok] - b[ok]))
    pd.DataFrame(distances, index=labels, columns=labels).to_csv(
        OUT / "rdm_0_45_raw_euclidean_distance_matrix_with_macaque.csv"
    )
    annotated_metric_matrix(
        distances,
        labels,
        "RDM raw Euclidean distance across representations and elevations",
        "Euclidean distance between raw RDM vectors",
        "rdm_0_45_raw_euclidean_distance_comparison_with_macaque",
        correlation=False,
    )


def rdm_elevation_fullgrid_slice_distance_comparisons() -> None:
    z = np.load(PUB / "mstd_grid_rdm_four_representations.npz", allow_pickle=False)
    stim_el = np.asarray(z["stim_el"], float)
    source_mats = [
        ("Flow", z["RDM_Optic_flow"]),
        ("Uniform-L2", z["RDM_UniformmL2"]),
        ("Macaque-stat", z["RDM_Macaque"]),
        ("MSTd", z["RDM_MSTd_neurons"]),
    ]
    datasets = []
    for base_label, full_rdm in source_mats:
        for elevation in (0.0, 45.0):
            idx = np.where(np.isclose(stim_el, elevation))[0]
            if idx.size < 3:
                raise ValueError(f"Need at least 3 stimuli for elevation {elevation:g}, got {idx.size}")
            sub_rdm = np.asarray(full_rdm, float)[np.ix_(idx, idx)]
            datasets.append((f"{base_label} {'0' if elevation == 0 else '+45'} deg", sub_rdm))

    labels = [label for label, _D in datasets]
    vectors = [upper_triangle_vector(D) for _label, D in datasets]
    cosine = np.zeros((len(vectors), len(vectors)), dtype=float)
    raw_euclidean = np.zeros_like(cosine)
    z_euclidean = np.zeros_like(cosine)
    standardized = [(v - np.mean(v)) / max(np.std(v, ddof=1), 1e-12) for v in vectors]
    for row in range(len(vectors)):
        for col in range(len(vectors)):
            a = np.asarray(vectors[row], float)
            b = np.asarray(vectors[col], float)
            ok = np.isfinite(a) & np.isfinite(b)
            denom = float(np.linalg.norm(a[ok]) * np.linalg.norm(b[ok]))
            cosine[row, col] = 1.0 - float(np.dot(a[ok], b[ok]) / denom) if denom > 0 else np.nan
            raw_euclidean[row, col] = float(np.linalg.norm(a[ok] - b[ok]))
            z_euclidean[row, col] = float(np.linalg.norm(standardized[row][ok] - standardized[col][ok]))

    outputs = [
        (
            cosine,
            "rdm_0_45_fullgrid_slice_cosine_distance_matrix.csv",
            "RDM cosine distance from full-grid slice RDMs",
            "Cosine distance between full-grid slice RDM vectors",
            "rdm_0_45_fullgrid_slice_cosine_distance_comparison",
        ),
        (
            raw_euclidean,
            "rdm_0_45_fullgrid_slice_raw_euclidean_distance_matrix.csv",
            "RDM raw Euclidean distance from full-grid slice RDMs",
            "Euclidean distance between raw full-grid slice RDM vectors",
            "rdm_0_45_fullgrid_slice_raw_euclidean_distance_comparison",
        ),
        (
            z_euclidean,
            "rdm_0_45_fullgrid_slice_zscored_euclidean_distance_matrix.csv",
            "RDM z-scored Euclidean distance from full-grid slice RDMs",
            "Euclidean distance between z-scored full-grid slice RDM vectors",
            "rdm_0_45_fullgrid_slice_zscored_euclidean_distance_comparison",
        ),
    ]
    for matrix, csv_name, title, cbar_label, stem in outputs:
        pd.DataFrame(matrix, index=labels, columns=labels).to_csv(OUT / csv_name)
        annotated_metric_matrix(matrix, labels, title, cbar_label, stem, correlation=False)

    np.savez_compressed(
        OUT / "rdm_0_45_fullgrid_slice_distance_comparisons_source_data.npz",
        labels=np.asarray(labels),
        cosine_distance=cosine,
        raw_euclidean_distance=raw_euclidean,
        zscored_euclidean_distance=z_euclidean,
        source=np.asarray("Sub-RDMs extracted from mstd_grid_rdm_four_representations full-grid RDMs"),
    )


def legacy_neighbor_metric(X: np.ndarray, azimuths: np.ndarray, elevations: np.ndarray) -> np.ndarray:
    cube = np.asarray(X, float).reshape(len(elevations), len(azimuths), -1)
    step_rad = np.deg2rad(float(np.median(np.diff(np.sort(azimuths)))))
    metric = np.empty((len(elevations), len(azimuths)), float)
    rows = np.arange(len(azimuths))
    next_rows = (rows + 1) % len(azimuths)
    for elevation_index in range(len(elevations)):
        D = squareform(pdist(cube[elevation_index], metric="cosine"))
        metric[elevation_index] = (D[rows, next_rows] / step_rad) ** 2
    return metric


def plot_optic_flow_metric(metric: np.ndarray, azimuths: np.ndarray, elevations: np.ndarray,
                           title: str, ylabel: str, stem: str, definition: str) -> None:
    metric = np.asarray(metric, float)
    scale = max(float(np.nanmax(metric)), 1e-12)
    normalized = metric / scale
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), gridspec_kw={"width_ratios": [1.08, 1]})
    extent = [float(azimuths[0]), float(azimuths[-1] + np.median(np.diff(azimuths))),
              float(elevations[0] - 22.5), float(elevations[-1] + 22.5)]
    im = axes[0].imshow(normalized, origin="lower", aspect="auto", cmap="viridis", vmin=0, vmax=1, extent=extent)
    axes[0].set(xlim=(0,360),xticks=[0,90,180,270,360],yticks=elevations,xlabel="Azimuth (deg)",ylabel="Elevation (deg)")
    axes[0].set_title("Full heading space"); style_axis(axes[0])
    cb=fig.colorbar(im,ax=axes[0],fraction=.046,pad=.025); cb.set_label("Global-max normalized value"); cb.outline.set_linewidth(1.2)
    for elevation in (-45.0,0.0,45.0):
        index=int(np.argmin(np.abs(elevations-elevation)))
        axes[1].plot(azimuths,normalized[index],lw=3,color=EL_COLORS[elevation],label=f"{elevation:+g} deg")
    axes[1].set(xlim=(0,360),ylim=(0,1.06),xticks=[0,90,180,270,360],xlabel="Azimuth (deg)",ylabel=ylabel)
    axes[1].set_title("Elevation slices"); style_axis(axes[1]); axes[1].legend(frameon=False,loc="center",fontsize=10)
    fig.suptitle(title,fontsize=16,fontweight="normal",y=.99)
    fig.text(.5,.015,definition,ha="center",va="bottom",fontsize=10.5,color=".25")
    fig.subplots_adjust(left=.075,right=.975,bottom=.17,top=.85,wspace=.34)
    base=save(fig,stem)
    rows=[]
    for ei,elevation in enumerate(elevations):
        rows.extend({"azimuth_deg":azimuth,"elevation_deg":elevation,"raw_value":metric[ei,ai],
                     "global_max_normalized_value":normalized[ei,ai],"metric":title}
                    for ai,azimuth in enumerate(azimuths))
    pd.DataFrame(rows).to_csv(base.with_name(base.name+"_source_data.csv"),index=False)


def optic_flow_metric_candidates() -> None:
    z=dict(np.load(PUB/"flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"))
    az=np.asarray(z["az_vals"],float); els=np.asarray(z["el_vals"],float)
    candidates=[
        (np.asarray(z["F_azimuth"],float),"Optic-flow azimuthal Fisher component",
         r"Normalized $F_{az,az}$","optic_flow_metric_azimuth_fisher",
         r"$F_{az,az}=\|\partial x/\partial az\|^2/\sigma^2$ under constant isotropic Gaussian noise."),
        (np.asarray(z["F_elevation"],float),"Optic-flow elevation Fisher component",
         r"Normalized $F_{el,el}$","optic_flow_metric_elevation_fisher",
         r"$F_{el,el}=\|\partial x/\partial el\|^2/\sigma^2$ under constant isotropic Gaussian noise."),
        (np.asarray(z["F_area"],float),"Optic-flow joint 2D Fisher area",
         r"Normalized $\sqrt{\det F}$","optic_flow_metric_joint_fisher_area",
         r"$\sqrt{\det F}$ measures local two-dimensional area expansion, not sensitivity along one chosen direction."),
        (legacy_neighbor_metric(z["X"],az,els),"Legacy optic-flow adjacent-RDM metric",
         "Normalized legacy metric","optic_flow_metric_legacy_adjacent_rdm",
         r"Legacy control: $(d_{cos}(x_\theta,x_{\theta+\Delta})/\Delta\theta)^2$; this is not standard Fisher information."),
    ]
    for metric,title,ylabel,stem,definition in candidates:
        plot_optic_flow_metric(metric,az,els,title,ylabel,stem,definition)
    comparison_rows=[]
    for left_index,(left,left_title,*_rest) in enumerate(candidates):
        for right_index in range(left_index+1,len(candidates)):
            right,right_title,*_rest_right=candidates[right_index]
            comparison_rows.append({"metric_1":left_title,"metric_2":right_title,
                                    "pearson_r":float(np.corrcoef(np.ravel(left),np.ravel(right))[0,1]),
                                    "spearman_r":float(spearmanr(np.ravel(left),np.ravel(right)).statistic)})
    pd.DataFrame(comparison_rows).to_csv(OUT/"optic_flow_metric_candidate_correlations.csv",index=False)


def fullspace_mds_3d(distance_matrix: np.ndarray) -> Tuple[np.ndarray,float,float]:
    """Classical 3D MDS plus positive-eigenspectrum coverage and distance error."""
    D=np.asarray(distance_matrix,float); squared=D**2
    gram=-.5*(squared-squared.mean(axis=1,keepdims=True)-squared.mean(axis=0,keepdims=True)+squared.mean())
    values,vectors=np.linalg.eigh(gram); order=np.argsort(values)[::-1]
    positive=np.maximum(values[order[:3]],0.0)
    coordinates=vectors[:,order[:3]]*np.sqrt(positive)[None,:]
    coverage=float(positive.sum()/max(values[values>0].sum(),1e-12))
    embedded=squareform(pdist(coordinates)); upper=np.triu_indices_from(D,k=1)
    error=float(np.linalg.norm(D[upper]-embedded[upper])/max(np.linalg.norm(D[upper]),1e-12))
    return coordinates,coverage,error


def orient_flow_mds(coordinates: np.ndarray,azimuths: np.ndarray,elevations: np.ndarray) -> np.ndarray:
    """Rigidly orient MDS axes toward lateral, forward/backward, and elevation contrasts."""
    coordinates=np.asarray(coordinates,float); A=len(azimuths)
    def point(azimuth: float,elevation: float) -> np.ndarray:
        ai=int(np.argmin(np.abs(((azimuths-azimuth+180)%360)-180)))
        ei=int(np.argmin(np.abs(elevations-elevation)))
        return coordinates[ei*A+ai]
    anchors=np.column_stack([
        point(0,0)-point(180,0),
        point(90,0)-point(270,0),
        point(0,90)-point(0,-90),
    ])
    basis,_=np.linalg.qr(anchors)
    for index in range(3):
        if np.dot(basis[:,index],anchors[:,index])<0: basis[:,index]*=-1
    return coordinates@basis


def set_equal_3d_limits(ax: plt.Axes,coordinates: np.ndarray) -> None:
    lo=np.nanmin(coordinates,axis=0); hi=np.nanmax(coordinates,axis=0)
    center=.5*(lo+hi); radius=.55*float(np.max(hi-lo))
    ax.set_xlim(center[0]-radius,center[0]+radius)
    ax.set_ylim(center[1]-radius,center[1]+radius)
    ax.set_zlim(center[2]-radius,center[2]+radius)
    ax.set_box_aspect((1,1,1))


def optic_flow_rdm_fullspace_3d_mds_figures() -> None:
    """Contrast normalized-direction and raw-Euclidean optic-flow geometry."""
    source=dict(np.load(PUB/"flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"))
    X=np.asarray(source["X"],float); az=np.asarray(source["az_vals"],float); els=np.asarray(source["el_vals"],float)
    A=len(az); elevation_colors={-90.:"#6A3D9A",-45.:"#2C7BB6",0.:"#009E73",45.:"#D55E00",90.:"#B2182B"}
    fi=np.asarray(source["F_azimuth"],float); selected=[int(np.argmin(np.abs(els-e))) for e in (0.,45.)]
    flow_vectors=X.reshape(X.shape[0],-1,2)
    polar_X=np.concatenate([
        np.arctan2(flow_vectors[:,:,1],flow_vectors[:,:,0]),
        np.linalg.norm(flow_vectors,axis=2),
    ],axis=1)
    polar_fi=fisher_maps_from_matrix(
        polar_X,az,els,noise_model="const",fano=1.0,rate_floor_abs=1e-9,
        rate_floor_frac=.02,rectify_for_fi=False,
        tuning_smooth_sigma_deg=float(np.asarray(source["tuning_smooth_sigma_deg"]).item()),
    )["F_azimuth"]

    for stem_metric,metric,label,description,feature_matrix,fi_values,representation,fi_title,fi_ylabel in [
        ("cosine","cosine","Cosine distance","Normalized-direction geometry",X,fi,
         "raw flattened 15x15x2 optic-flow velocity fields","Raw-flow derivative FI","Normalized Fisher information"),
        ("euclidean","euclidean","Euclidean distance","Raw direction-and-magnitude geometry",X,fi,
         "raw flattened 15x15x2 optic-flow velocity fields","Raw-flow derivative FI","Normalized Fisher information"),
        ("polar_angle_magnitude_cosine","cosine","Cosine distance","Polar angle-and-magnitude geometry",polar_X,polar_fi,
         "per-pixel atan2(fy,fx) radians followed by per-pixel magnitude; channels concatenated without rescaling",
         "Polar-coordinate derivative metric","Normalized derivative metric"),
    ]:
        D=squareform(pdist(feature_matrix,metric=metric)); coordinates,coverage,error=fullspace_mds_3d(D)
        coordinates=orient_flow_mds(coordinates,az,els); cube=coordinates.reshape(len(els),A,3)
        fi_scale=max(float(np.nanmax(fi_values[index])) for index in selected)
        cardinal={target:int(np.argmin(np.abs(((az-target+180)%360)-180))) for target in (0,90,180,270)}
        asymmetry_rows=[]
        for elevation in (-45.,0.,45.):
            elevation_index=int(np.argmin(np.abs(els-elevation))); offset=elevation_index*A
            lateral=float(D[offset+cardinal[0],offset+cardinal[180]])
            forward_backward=float(D[offset+cardinal[90],offset+cardinal[270]])
            asymmetry_rows.append({"elevation_deg":elevation,"lateral_diameter":lateral,
                                   "forward_backward_diameter":forward_backward,
                                   "lateral_to_forward_backward_ratio":lateral/max(forward_backward,1e-12)})
        ring_rdms=[]
        for elevation in (0.,45.):
            index=int(np.argmin(np.abs(els-elevation))); sl=slice(index*A,(index+1)*A); ring_rdms.append(D[sl,sl])
        vmax=max(float(np.nanmax(rdm)) for rdm in ring_rdms)

        fig=plt.figure(figsize=(14.6,9.1)); grid=fig.add_gridspec(2,3,width_ratios=[1,1,1.20],height_ratios=[1,1.48],hspace=.28,wspace=.38)
        for column,(elevation,rdm) in enumerate(zip((0.,45.),ring_rdms)):
            ax=fig.add_subplot(grid[0,column]); image_rdm=ax.imshow(rdm,origin="lower",cmap=RDM_CMAP,vmin=0,vmax=vmax,interpolation="nearest")
            targets=[0,90,180,270]; indices=[int(np.argmin(np.abs(((az-target+180)%360)-180))) for target in targets]
            ax.set_xticks(indices,targets); ax.set_yticks(indices,targets); ax.set_xlabel("Azimuth (deg)"); ax.set_ylabel("Azimuth (deg)")
            ax.set_title(f"RDM, {elevation:+g} deg" if elevation else "RDM, 0 deg",pad=8); ax.tick_params(width=1.5,length=5)
            colorbar=fig.colorbar(image_rdm,ax=ax,fraction=.046,pad=.03); colorbar.set_label(label); colorbar.outline.set_visible(False); colorbar.ax.tick_params(labelsize=9.5,width=1.2,length=4)
            panel(ax,chr(ord("A")+column),y=1.07)

        ax3d=fig.add_subplot(grid[1,0:2])
        for elevation_index,elevation in enumerate(els):
            ring=cube[elevation_index]; closed=np.vstack([ring,ring[0]])
            emphasized=np.isclose(elevation,0) or np.isclose(elevation,45)
            ax3d.plot(closed[:,0],closed[:,1],color=elevation_colors[float(elevation)],
                      lw=3.0 if emphasized else 1.7,alpha=1.0 if emphasized else .55,label=f"{elevation:+g} deg")
            ax3d.scatter(ring[:,0],ring[:,1],color=elevation_colors[float(elevation)],
                         s=24 if emphasized else 12,alpha=1.0 if emphasized else .45)
        xy=coordinates[:,:2]; lo=np.nanmin(xy,axis=0); hi=np.nanmax(xy,axis=0); center=.5*(lo+hi); radius=.56*float(np.max(hi-lo))
        ax3d.set(xlim=(center[0]-radius,center[0]+radius),ylim=(center[1]-radius,center[1]+radius),xlabel="MDS 1",ylabel="MDS 2")
        ax3d.set_aspect("equal",adjustable="box"); style_axis(ax3d)
        ax3d.legend(frameon=False,ncol=1,loc="center left",bbox_to_anchor=(1.01,.38),fontsize=9.2,labelspacing=.38,handlelength=1.8)
        ax3d.set_title("Full-space 3D MDS (MDS 1-2 top view)",pad=8)
        ratio_text="High-dimensional asymmetry\n"+r"$d(0,180)/d(90,270)$"+"\n"+"\n".join(
            f"{row['elevation_deg']:+g} deg: {row['lateral_to_forward_backward_ratio']:.2f}"
            for row in asymmetry_rows)
        ax3d.text(1.02,.96,ratio_text,transform=ax3d.transAxes,ha="left",va="top",fontsize=9.5,
                  linespacing=1.25,bbox={"facecolor":"white","edgecolor":"none","alpha":.9,"pad":1.5})
        panel(ax3d,"C",x=-.18,y=1.08)

        fi_grid=grid[:,2].subgridspec(3,1,height_ratios=[1,2,1],hspace=0)
        ax_fi=fig.add_subplot(fi_grid[1,0])
        for elevation,index in zip((0.,45.),selected):
            ax_fi.plot(az,fi_values[index]/fi_scale,color=elevation_colors[elevation],lw=3,label=f"{elevation:+g} deg" if elevation else "0 deg")
        ax_fi.set(xlim=(0,360),ylim=(0,1.15),xticks=[0,90,180,270,360],xlabel="Azimuth (deg)",ylabel=fi_ylabel)
        ax_fi.set_title(fi_title,pad=9); style_axis(ax_fi); ax_fi.legend(frameon=False,loc="upper right")
        panel(ax_fi,"D",y=1.01)
        fig.suptitle(f"Optic-flow geometry: {description}",fontsize=18,fontweight="normal",y=.975)
        fig.subplots_adjust(left=.065,right=.975,bottom=.075,top=.89)
        stem=f"optic_flow_{stem_metric}_rdm_fullspace_3d_mds_fisher"
        base=save(fig,stem)
        np.savez_compressed(base.with_name(base.name+"_source_data.npz"),metric=np.asarray(metric),
                            representation=np.asarray(representation),feature_matrix=feature_matrix,
                            azimuth_deg=az,elevation_deg=els,full_rdm=D,rdm_elevation_0=ring_rdms[0],
                            rdm_elevation_45=ring_rdms[1],full_mds_3d=coordinates,F_azimuth=fi_values,
                            mds_positive_eigenspectrum_coverage=coverage,mds_normalized_distance_error=error,
                            asymmetry_elevation_deg=np.asarray([row["elevation_deg"] for row in asymmetry_rows]),
                            asymmetry_lateral_diameter=np.asarray([row["lateral_diameter"] for row in asymmetry_rows]),
                            asymmetry_forward_backward_diameter=np.asarray([row["forward_backward_diameter"] for row in asymmetry_rows]),
                            asymmetry_lateral_to_forward_backward_ratio=np.asarray([row["lateral_to_forward_backward_ratio"] for row in asymmetry_rows]),
                            noise_model=np.asarray(source["noise_model"]),
                            fi_tuning_smooth_sigma_deg=np.asarray(source["tuning_smooth_sigma_deg"]))
        rows=[]
        for elevation_index,elevation in enumerate(els):
            rows.extend({"elevation_deg":float(elevation),"azimuth_deg":float(angle),
                         "mds1":float(cube[elevation_index,azimuth_index,0]),
                         "mds2":float(cube[elevation_index,azimuth_index,1]),
                         "mds3":float(cube[elevation_index,azimuth_index,2])}
                        for azimuth_index,angle in enumerate(az))
        pd.DataFrame(rows).to_csv(base.with_name(base.name+"_mds_coordinates.csv"),index=False)
        pd.DataFrame(asymmetry_rows).to_csv(base.with_name(base.name+"_asymmetry.csv"),index=False)


def _orient_ring_mds(coordinates: np.ndarray, azimuths: np.ndarray) -> np.ndarray:
    """Orient a ring without changing its distances."""
    coordinates = np.asarray(coordinates, float) - np.mean(coordinates, axis=0, keepdims=True)

    def index(angle: float) -> int:
        return int(np.argmin(np.abs(((azimuths - angle + 180.0) % 360.0) - 180.0)))

    horizontal = coordinates[index(0.0)] - coordinates[index(180.0)]
    horizontal /= max(float(np.linalg.norm(horizontal)), 1e-12)
    vertical = np.array([-horizontal[1], horizontal[0]])
    if np.dot(vertical, coordinates[index(90.0)] - coordinates[index(270.0)]) < 0:
        vertical *= -1.0
    return coordinates @ np.column_stack([horizontal, vertical])


def _mds_distance_error(distance_matrix: np.ndarray, coordinates: np.ndarray) -> float:
    reconstructed = squareform(pdist(np.asarray(coordinates, float), metric="euclidean"))
    upper = np.triu_indices_from(distance_matrix, k=1)
    return float(
        np.linalg.norm(reconstructed[upper] - distance_matrix[upper])
        / max(np.linalg.norm(distance_matrix[upper]), 1e-12)
    )


def _annotate_mds_cardinals(ax: plt.Axes, coordinates: np.ndarray, azimuths: np.ndarray) -> None:
    offsets = {0: (6, 1), 90: (0, 7), 180: (-6, 1), 270: (0, -9)}
    alignments = {0: "left", 90: "center", 180: "right", 270: "center"}
    for angle in (0, 90, 180, 270):
        index = int(np.argmin(np.abs(((azimuths - angle + 180.0) % 360.0) - 180.0)))
        ax.annotate(
            str(angle), coordinates[index], xytext=offsets[angle], textcoords="offset points",
            ha=alignments[angle], va="center", fontsize=9.5, color="0.12",
        )


def optic_flow_highdimensional_geometry_figures() -> None:
    """Show high-dimensional global/local geometry alongside faithful MDS views."""
    source = dict(np.load(PUB / "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"))
    X_raw = np.asarray(source["X"], float)
    azimuths = np.asarray(source["az_vals"], float)
    elevations = np.asarray(source["el_vals"], float)
    n_azimuths = len(azimuths)
    delta_radians = float(np.deg2rad(np.median(np.diff(azimuths))))
    selected_elevations = (0.0, 45.0)
    curve_colors = {0.0: "#0072B2", 45.0: "#D55E00"}

    normalized = X_raw / np.maximum(np.linalg.norm(X_raw, axis=1, keepdims=True), 1e-12)
    configurations = (
        {
            "stem": "optic_flow_raw_euclidean_highdimensional_r_g_and_mds",
            "title": "Raw optic-flow geometry (direction and magnitude)",
            "features": X_raw,
            "rdm_metric": "euclidean",
            "rdm_label": "Euclidean distance",
            "geometry_label": "Flow units",
            "include_cosine_diagnostic": False,
        },
        {
            "stem": "optic_flow_normalized_highdimensional_r_g_chord_and_cosine_mds",
            "title": "Unit-normalized optic-flow geometry",
            "features": normalized,
            "rdm_metric": "cosine",
            "rdm_label": "Cosine dissimilarity",
            "geometry_label": "Normalized units",
            "include_cosine_diagnostic": True,
        },
    )

    for config in configurations:
        features = np.asarray(config["features"], float)
        records = []
        rings = []
        for elevation in selected_elevations:
            elevation_index = int(np.argmin(np.abs(elevations - elevation)))
            ring = features[elevation_index * n_azimuths:(elevation_index + 1) * n_azimuths]
            centroid = np.mean(ring, axis=0)
            excursion = np.linalg.norm(ring - centroid, axis=1)
            previous_distance = np.linalg.norm(ring - np.roll(ring, 1, axis=0), axis=1)
            next_distance = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
            local_metric = (previous_distance + next_distance) / (2.0 * delta_radians)

            cosine_rdm = squareform(pdist(ring, metric="cosine"))
            euclidean_rdm = squareform(pdist(ring, metric="euclidean"))
            if config["rdm_metric"] == "cosine":
                displayed_rdm = cosine_rdm
                faithful_rdm = np.sqrt(np.maximum(2.0 * cosine_rdm, 0.0))
            else:
                displayed_rdm = euclidean_rdm
                faithful_rdm = euclidean_rdm

            faithful_mds = _orient_ring_mds(classical_mds(faithful_rdm), azimuths)
            direct_cosine_mds = _orient_ring_mds(classical_mds(cosine_rdm), azimuths)
            faithful_error = _mds_distance_error(faithful_rdm, faithful_mds)
            cosine_error = _mds_distance_error(cosine_rdm, direct_cosine_mds)
            rings.append({
                "elevation": elevation,
                "displayed_rdm": displayed_rdm,
                "faithful_rdm": faithful_rdm,
                "excursion": excursion,
                "local_metric": local_metric,
                "faithful_mds": faithful_mds,
                "direct_cosine_mds": direct_cosine_mds,
                "faithful_error": faithful_error,
                "cosine_error": cosine_error,
            })
            records.extend({
                "representation": "unit_normalized" if config["rdm_metric"] == "cosine" else "raw",
                "elevation_deg": elevation,
                "azimuth_deg": float(angle),
                "global_excursion_from_ring_centroid": float(excursion[index]),
                "local_metric_ds_dtheta": float(local_metric[index]),
                "angular_step_deg": float(np.rad2deg(delta_radians)),
            } for index, angle in enumerate(azimuths))

        n_columns = 5 if config["include_cosine_diagnostic"] else 4
        fig, axes = plt.subplots(2, n_columns, figsize=(18.2 if n_columns == 5 else 15.2, 8.0))
        plt.subplots_adjust(left=.055, right=.975, bottom=.09, top=.88, wspace=.48, hspace=.48)
        rdm_max = max(float(np.nanmax(ring["displayed_rdm"])) for ring in rings)
        excursion_max = max(float(np.nanmax(ring["excursion"])) for ring in rings)
        metric_max = max(float(np.nanmax(ring["local_metric"])) for ring in rings)
        mds_limits = {}
        for key in ("faithful_mds", "direct_cosine_mds"):
            all_coordinates = np.vstack([ring[key] for ring in rings])
            radius = 1.24 * float(np.max(np.abs(all_coordinates)))
            mds_limits[key] = (-radius, radius)

        image = None
        source_arrays = {}
        for row, ring in enumerate(rings):
            elevation = float(ring["elevation"])
            color = curve_colors[elevation]
            image = axes[row, 0].imshow(
                ring["displayed_rdm"], origin="lower", cmap=RDM_CMAP,
                vmin=0.0, vmax=rdm_max, interpolation="nearest",
            )
            cardinal_indices = [int(np.argmin(np.abs(((azimuths - value + 180) % 360) - 180)))
                                for value in (0, 90, 180, 270)]
            axes[row, 0].set_xticks(cardinal_indices, [0, 90, 180, 270])
            axes[row, 0].set_yticks(cardinal_indices, [0, 90, 180, 270])
            axes[row, 0].set_xlabel("Azimuth (deg)")
            axes[row, 0].set_ylabel("Azimuth (deg)")

            axes[row, 1].plot(azimuths, ring["excursion"], color=color, lw=3.0)
            axes[row, 1].set(xlim=(0, 360), ylim=(0, excursion_max * 1.08),
                             xticks=[0, 90, 180, 270, 360], xlabel="Azimuth (deg)")
            axes[row, 1].set_ylabel(r"$r(\theta)$ (" + str(config["geometry_label"]) + ")")
            style_axis(axes[row, 1])

            axes[row, 2].plot(azimuths, ring["local_metric"], color=color, lw=3.0)
            axes[row, 2].set(xlim=(0, 360), ylim=(0, metric_max * 1.08),
                             xticks=[0, 90, 180, 270, 360], xlabel="Azimuth (deg)")
            axes[row, 2].set_ylabel(r"$g(\theta)=ds/d\theta$ (" + str(config["geometry_label"]) + "/rad)")
            style_axis(axes[row, 2])

            for column, (key, error_key) in enumerate((("faithful_mds", "faithful_error"),), start=3):
                coordinates = ring[key]
                axes[row, column].plot(
                    np.r_[coordinates[:, 0], coordinates[0, 0]],
                    np.r_[coordinates[:, 1], coordinates[0, 1]], color="#245C73", lw=2.6,
                )
                axes[row, column].scatter(coordinates[:, 0], coordinates[:, 1], s=34, color="#245C73", zorder=3)
                axes[row, column].set(xlim=mds_limits[key], ylim=mds_limits[key], xlabel="MDS 1", ylabel="MDS 2")
                axes[row, column].set_aspect("equal", adjustable="box")
                axes[row, column].text(.97, .04, f"distance error = {ring[error_key]:.3f}",
                                       transform=axes[row, column].transAxes, ha="right", va="bottom", fontsize=10)
                _annotate_mds_cardinals(axes[row, column], coordinates, azimuths)
                style_axis(axes[row, column])

            if config["include_cosine_diagnostic"]:
                column = 4
                coordinates = ring["direct_cosine_mds"]
                axes[row, column].plot(
                    np.r_[coordinates[:, 0], coordinates[0, 0]],
                    np.r_[coordinates[:, 1], coordinates[0, 1]], color="#7A5195", lw=2.6,
                )
                axes[row, column].scatter(coordinates[:, 0], coordinates[:, 1], s=34, color="#7A5195", zorder=3)
                axes[row, column].set(xlim=mds_limits["direct_cosine_mds"],
                                      ylim=mds_limits["direct_cosine_mds"], xlabel="MDS 1", ylabel="MDS 2")
                axes[row, column].set_aspect("equal", adjustable="box")
                axes[row, column].text(.97, .04, f"distance error = {ring['cosine_error']:.3f}",
                                       transform=axes[row, column].transAxes, ha="right", va="bottom", fontsize=10)
                _annotate_mds_cardinals(axes[row, column], coordinates, azimuths)
                style_axis(axes[row, column])

            axes[row, 0].text(-.35, .5, f"Elevation {elevation:+g} deg" if elevation else "Elevation 0 deg",
                              transform=axes[row, 0].transAxes, rotation=90, ha="center", va="center", fontsize=15)
            suffix = str(int(elevation)).replace("-", "m")
            source_arrays[f"rdm_elevation_{suffix}"] = ring["displayed_rdm"]
            source_arrays[f"faithful_mds_elevation_{suffix}"] = ring["faithful_mds"]
            source_arrays[f"direct_cosine_mds_elevation_{suffix}"] = ring["direct_cosine_mds"]

        top_titles = [str(config["rdm_label"]), "Global excursion", "Local metric",
                      "Faithful MDS" if config["rdm_metric"] == "euclidean" else "Chord-distance MDS"]
        if config["include_cosine_diagnostic"]:
            top_titles.append("Direct cosine MDS (diagnostic)")
        for column, title in enumerate(top_titles):
            axes[0, column].set_title(title, pad=9)
        for index, axis in enumerate(axes.ravel()):
            panel(axis, chr(ord("A") + index), x=-.18, y=1.10)
        colorbar = fig.colorbar(image, ax=list(axes[:, 0]), fraction=.035, pad=.025, shrink=.82)
        colorbar.set_label(str(config["rdm_label"]))
        colorbar.outline.set_visible(False)
        fig.suptitle(str(config["title"]), fontsize=18, fontweight="normal", y=.965)
        base = save(fig, str(config["stem"]))
        pd.DataFrame(records).to_csv(base.with_name(base.name + "_curves.csv"), index=False)
        np.savez_compressed(
            base.with_name(base.name + "_source_data.npz"),
            azimuth_deg=azimuths, elevation_deg=np.asarray(selected_elevations),
            feature_matrix=features, centroid_scope=np.asarray("within each fixed-elevation azimuth ring"),
            local_metric_definition=np.asarray("mean adjacent Euclidean segment length divided by angular step in radians"),
            **source_arrays,
        )


def optic_flow_centroid_distance_by_azimuth() -> None:
    """Plot the ordinary raw-flow distance from each azimuth-ring centroid."""
    source = dict(np.load(PUB / "flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"))
    features = np.asarray(source["X"], float)
    azimuths = np.asarray(source["az_vals"], float)
    elevations = np.asarray(source["el_vals"], float)
    n_azimuths = len(azimuths)
    rows = []
    curves = {}
    for elevation in (-45.0, 0.0, 45.0):
        elevation_index = int(np.argmin(np.abs(elevations - elevation)))
        ring = features[elevation_index * n_azimuths:(elevation_index + 1) * n_azimuths]
        centroid = np.mean(ring, axis=0)
        distance = np.linalg.norm(ring - centroid, axis=1)
        curves[elevation] = distance
        rows.extend({
            "azimuth_deg": float(azimuth),
            "elevation_deg": elevation,
            "distance_from_ring_centroid": float(value),
        } for azimuth, value in zip(azimuths, distance))

    if not np.allclose(curves[-45.0], curves[45.0], rtol=1e-10, atol=1e-12):
        raise RuntimeError("Expected symmetric -45 and +45 degree centroid-distance curves")

    fig, ax = plt.subplots(figsize=(8.2, 5.7))
    ax.plot(azimuths, curves[0.0], color="#0072B2", lw=3.4, label="0 deg elevation")
    ax.plot(azimuths, curves[45.0], color="#D55E00", lw=3.4, label="+/-45 deg elevation")
    ax.set(
        xlim=(0, 360), ylim=(0, 1.10 * max(np.max(curves[0.0]), np.max(curves[45.0]))),
        xticks=[0, 90, 180, 270, 360], xlabel="Azimuth (deg)",
        ylabel="Distance from optic-flow centroid",
    )
    style_axis(ax)
    ax.legend(frameon=False, loc="lower center", ncol=2)
    fig.subplots_adjust(left=.15, right=.97, bottom=.17, top=.96)
    base = save(fig, "optic_flow_centroid_distance_by_azimuth_raw_velocity")
    pd.DataFrame(rows).to_csv(base.with_name(base.name + "_source_data.csv"), index=False)
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        azimuth_deg=azimuths,
        elevation_deg=np.asarray([-45.0, 0.0, 45.0]),
        distance_from_ring_centroid=np.vstack([curves[-45.0], curves[0.0], curves[45.0]]),
        raw_flow_feature_matrix=features,
        feature_definition=np.asarray("flattened [u1,v1,...,u225,v225] optic-flow velocity components"),
        centroid_scope=np.asarray("mean raw flow vector within each fixed-elevation azimuth ring"),
        distance_definition=np.asarray("ordinary L2 norm ||x(theta)-ring centroid||_2"),
        normalization=np.asarray("none"),
    )


def optic_flow_centroid_distance_1d_2d_and_axis_ratio(include_pooled_density: bool = False) -> None:
    """Pair the raw-flow centroid map with azimuth slices and axis diagnostics."""
    source_path = ROOT / "final_figures_common_run_20260818" / "flow_geom" / "optic_flow_ellipsoid_fit.npz"
    source = dict(np.load(source_path))
    points = np.asarray(source["grid_pts"], float)
    features = np.asarray(source["X_full"], float)
    azimuths = np.sort(np.unique(np.mod(points[:, 0], 360.0)))
    elevations = np.sort(np.unique(points[:, 1]))
    lookup = {
        (float(azimuth) % 360.0, float(elevation)): index
        for index, (azimuth, elevation) in enumerate(points)
    }
    centroid = np.mean(features, axis=0)
    distance = np.linalg.norm(features - centroid, axis=1)
    distance_grid = np.asarray([
        [distance[lookup[(float(azimuth), float(elevation))]] for azimuth in azimuths]
        for elevation in elevations
    ])

    def heading_index(azimuth: float, elevation: float) -> int:
        return lookup[(float(azimuth) % 360.0, float(elevation))]

    diameter_rows = []
    for elevation in elevations:
        lateral = float(np.linalg.norm(
            features[heading_index(0.0, elevation)] - features[heading_index(180.0, elevation)]
        ))
        forward_backward = float(np.linalg.norm(
            features[heading_index(90.0, elevation)] - features[heading_index(270.0, elevation)]
        ))
        ratio = lateral / forward_backward if forward_backward > 1e-10 else np.nan
        diameter_rows.append({
            "elevation_deg": float(elevation),
            "left_right_diameter": lateral,
            "forward_backward_diameter": forward_backward,
            "left_right_to_forward_backward_ratio": ratio,
        })
    diameters = pd.DataFrame(diameter_rows)

    relationship_stem = PUB / "optic_flow_3d_centroid_mstd_density_relationship"
    relationship = dict(np.load(relationship_stem.with_suffix(".npz")))
    correlations = pd.read_csv(relationship_stem.with_name(relationship_stem.name + "_correlations.csv"))
    relationship_distance = np.asarray(relationship["downsampled_raw_centroid_distance"], float).ravel()
    relationship_density = np.asarray(relationship["mstd_density_relative_to_spherical_mean"], float).ravel()
    relationship_elevation = np.repeat(
        np.asarray(relationship["mstd_elevation_deg"], float),
        len(np.asarray(relationship["mstd_azimuth_deg"], float)),
    )

    if include_pooled_density:
        fig = plt.figure(figsize=(13.2, 8.4))
        grid = fig.add_gridspec(2, 3, wspace=.48, hspace=.72)
        ax_a, ax_b, ax_c, ax_d, ax_e, ax_f = [fig.add_subplot(grid[index // 3, index % 3]) for index in range(6)]
    else:
        fig = plt.figure(figsize=(20.1, 4.35))
        grid = fig.add_gridspec(1, 5, width_ratios=[1.28, 1.18, 1.0, .90, 1.0], wspace=.50)
        ax_a, ax_b, ax_c, ax_d, ax_e = [fig.add_subplot(grid[0, index]) for index in range(5)]
        ax_f = None

    for elevation, color, label in (
        (0.0, "#0072B2", "0 deg elevation"),
        (45.0, "#D55E00", "+/-45 deg elevation"),
    ):
        elevation_index = int(np.argmin(np.abs(elevations - elevation)))
        ax_a.plot(azimuths, distance_grid[elevation_index], color=color, lw=3.2, label=label)
    ax_a.set(
        xlim=(0, 360), xticks=[0, 90, 180, 270, 360], xlabel="Azimuth (deg)",
        ylabel="Distance from optic-flow centroid",
    )
    style_axis(ax_a)
    ax_a.legend(frameon=False, fontsize=10.5, loc="upper center",
                bbox_to_anchor=(.5, -.27), ncol=2, columnspacing=1.3, handlelength=2.2)
    ax_a.set_title("Azimuth slices", pad=9)
    panel(ax_a, "A", x=-.19)

    closed_azimuths = np.r_[azimuths, 360.0]
    closed_distance = np.column_stack([distance_grid, distance_grid[:, 0]])
    mesh = ax_b.pcolormesh(
        closed_azimuths, elevations, closed_distance, cmap=RDM_CMAP,
        shading="nearest", rasterized=False,
    )
    ax_b.set(
        xlim=(0, 360), ylim=(-90, 90), xticks=[0, 90, 180, 270, 360],
        yticks=[-90, -45, 0, 45, 90], xlabel="Azimuth (deg)", ylabel="Elevation (deg)",
    )
    ax_b.set_title("Full heading space", pad=9)
    style_axis(ax_b)
    colorbar = fig.colorbar(mesh, ax=ax_b, fraction=.046, pad=.035)
    colorbar.set_label("Distance")
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(width=1.3, length=4, labelsize=10)
    panel(ax_b, "B", x=-.19)

    ax_c.plot(
        diameters["elevation_deg"], diameters["left_right_diameter"],
        color="#0072B2", marker="o", ms=6.5, lw=3, label="Left-right",
    )
    ax_c.plot(
        diameters["elevation_deg"], diameters["forward_backward_diameter"],
        color="#D55E00", marker="o", ms=6.5, lw=3, label="Forward-backward",
    )
    ax_c.set(
        xlim=(-90, 90), ylim=(0, 1.12 * float(diameters["left_right_diameter"].max())),
        xticks=[-90, -45, 0, 45, 90], xlabel="Elevation (deg)",
        ylabel="Opposite-azimuth distance",
    )
    style_axis(ax_c)
    ax_c.legend(frameon=False, fontsize=10.5, loc="upper center",
                bbox_to_anchor=(.5, -.27), ncol=2, columnspacing=1.3, handlelength=2.2)
    ax_c.set_title("Within-elevation diameters", pad=9)
    panel(ax_c, "C", x=-.21, y=1.12)

    finite = np.isfinite(diameters["left_right_to_forward_backward_ratio"])
    ax_d.plot(
        diameters.loc[finite, "elevation_deg"],
        diameters.loc[finite, "left_right_to_forward_backward_ratio"],
        color="#2A7F62", marker="o", ms=6.5, lw=3,
    )
    ratio_mean = float(diameters.loc[finite, "left_right_to_forward_backward_ratio"].mean())
    ax_d.set(
        xlim=(-90, 90),
        ylim=(0, max(3.0, 1.14 * float(diameters.loc[finite, "left_right_to_forward_backward_ratio"].max()))),
        xticks=[-90, -45, 0, 45, 90], xlabel="Elevation (deg)",
        ylabel="Left-right / forward-backward",
    )
    ax_d.axhline(1.0, color="0.55", lw=1.5, ls="--", zorder=0)
    ax_d.text(.5, .70, f"Left-right is {ratio_mean:.2f}x longer",
              transform=ax_d.transAxes, ha="center", va="center", fontsize=11)
    style_axis(ax_d)
    ax_d.set_title("Axis ratio", pad=9)
    panel(ax_d, "D", x=-.20, y=1.16)

    valid = np.isfinite(relationship_distance) & np.isfinite(relationship_density)
    ax_e.scatter(
        relationship_distance[valid], relationship_density[valid], s=66,
        color="#2C6DB2", alpha=.78, edgecolor="white", linewidth=.7, zorder=3,
    )
    if not include_pooled_density:
        slope, intercept = np.polyfit(relationship_distance[valid], relationship_density[valid], 1)
        line_x = np.linspace(float(np.min(relationship_distance[valid])),
                             float(np.max(relationship_distance[valid])), 100)
        ax_e.plot(line_x, intercept + slope * line_x, color="0.18", lw=2.6, zorder=2)
    all_bins = correlations.iloc[0]
    without_poles = correlations.iloc[1]
    ax_e.text(
        .04, .96,
        f"All: rho = {all_bins['spearman_r']:.2f} "
        f"[{all_bins['spearman_bootstrap_ci_low']:.2f}, {all_bins['spearman_bootstrap_ci_high']:.2f}]\n"
        f"No poles: rho = {without_poles['spearman_r']:.2f} "
        f"[{without_poles['spearman_bootstrap_ci_low']:.2f}, {without_poles['spearman_bootstrap_ci_high']:.2f}]",
        transform=ax_e.transAxes, ha="left", va="top", fontsize=9.3,
    )
    ax_e.set(
        xlabel="Optic-flow centroid distance",
        ylabel="MSTd preferred density\n(relative to spherical mean)",
    )
    ax_e.set_title("Geometry-density relationship", pad=9)
    style_axis(ax_e)
    panel(ax_e, "E", x=-.23, y=1.12)

    pooled_rows = []
    if include_pooled_density and ax_f is not None:
        native_distance = np.asarray(relationship["downsampled_raw_centroid_distance"], float)
        native_elevations = np.asarray(relationship["mstd_elevation_deg"], float)
        native_azimuths = np.asarray(relationship["mstd_azimuth_deg"], float)
        nonpole_rows = np.abs(native_elevations) < 89.0
        nonpole_mask = np.broadcast_to(nonpole_rows[:, None], native_distance.shape)
        thresholds = np.quantile(native_distance[nonpole_mask], [1.0 / 3.0, 2.0 / 3.0])
        geometry_band = np.digitize(native_distance, thresholds, right=True)

        elevation_edges = np.array([-90.0, -67.5, -22.5, 22.5, 67.5, 90.0])
        solid_angle_by_elevation = np.deg2rad(45.0) * np.diff(np.sin(np.deg2rad(elevation_edges)))
        solid_angle = solid_angle_by_elevation[:, None] * np.ones((1, len(native_azimuths)))

        preferred = pd.read_csv(relationship_stem.with_name(relationship_stem.name + "_preferred_directions.csv"))
        preferred_azimuth = preferred["pd_az_deg"].to_numpy(float) % 360.0
        preferred_elevation = preferred["pd_el_deg"].to_numpy(float)
        azimuth_index = np.floor(((preferred_azimuth + 22.5) % 360.0) / 45.0).astype(int) % len(native_azimuths)
        elevation_index = np.digitize(preferred_elevation, elevation_edges[1:-1], right=False)
        elevation_index = np.clip(elevation_index, 0, len(native_elevations) - 1)
        cell_index = elevation_index * len(native_azimuths) + azimuth_index
        empirical_cell_counts = np.bincount(
            cell_index, minlength=len(native_elevations) * len(native_azimuths)
        ).reshape(native_distance.shape)

        band_masks = [(geometry_band == band) & nonpole_mask for band in range(3)]
        nonpole_area = float(np.sum(solid_angle[nonpole_mask]))

        def pooled_density(cell_counts: np.ndarray) -> np.ndarray:
            nonpole_count = float(np.sum(cell_counts[nonpole_mask]))
            baseline = nonpole_count / nonpole_area
            return np.asarray([
                (float(np.sum(cell_counts[mask])) / float(np.sum(solid_angle[mask]))) / baseline
                for mask in band_masks
            ])

        observed = pooled_density(empirical_cell_counts)
        rng = np.random.default_rng(20260911)
        probabilities = empirical_cell_counts.ravel() / float(np.sum(empirical_cell_counts))
        bootstrap = np.empty((5000, 3), float)
        for bootstrap_index in range(len(bootstrap)):
            sampled_counts = rng.multinomial(len(preferred), probabilities).reshape(native_distance.shape)
            bootstrap[bootstrap_index] = pooled_density(sampled_counts)
        ci_low, ci_high = np.percentile(bootstrap, [2.5, 97.5], axis=0)

        positions = np.arange(3)
        errors = np.vstack([observed - ci_low, ci_high - observed])
        ax_f.errorbar(
            positions, observed, yerr=errors, fmt="o", color="#2A7F62",
            ms=8.5, lw=2.4, capsize=5, capthick=2.0,
        )
        ax_f.axhline(1.0, color="0.55", lw=1.5, ls="--", zorder=0)
        ax_f.set(
            xlim=(-.5, 2.5), ylim=(0, max(2.15, 1.10 * float(np.max(ci_high)))),
            xticks=positions, xticklabels=["Low", "Intermediate", "High"],
            xlabel="Centroid-distance band",
            ylabel="MSTd density\n(relative to non-pole mean)",
        )
        ax_f.set_title("Pooled geometry bands", pad=9)
        style_axis(ax_f)
        panel(ax_f, "F", x=-.23, y=1.12)
        for band, label in enumerate(("Low", "Intermediate", "High")):
            pooled_rows.append({
                "centroid_distance_band": label,
                "lower_threshold": float("-inf") if band == 0 else float(thresholds[band - 1]),
                "upper_threshold": float("inf") if band == 2 else float(thresholds[band]),
                "n_heading_bins": int(np.sum(band_masks[band])),
                "solid_angle_sr": float(np.sum(solid_angle[band_masks[band]])),
                "relative_mstd_density": float(observed[band]),
                "bootstrap_ci_low": float(ci_low[band]),
                "bootstrap_ci_high": float(ci_high[band]),
                "bootstrap_iterations": len(bootstrap),
            })

    figure_axes = (ax_a, ax_b, ax_c, ax_d, ax_e) if ax_f is None else (ax_a, ax_b, ax_c, ax_d, ax_e, ax_f)
    for axis in figure_axes:
        axis.set_box_aspect(1.0)
    if include_pooled_density:
        fig.subplots_adjust(left=.075, right=.98, bottom=.09, top=.95)
        output_stem = "optic_flow_centroid_distance_1d_2d_axis_ratio_with_pooled_mstd_density"
    else:
        fig.subplots_adjust(left=.065, right=.985, bottom=.25, top=.88)
        output_stem = "optic_flow_centroid_distance_1d_2d_axis_ratio_raw_velocity"
    base = save(fig, output_stem)
    map_rows = []
    for elevation_index, elevation in enumerate(elevations):
        map_rows.extend({
            "azimuth_deg": float(azimuth),
            "elevation_deg": float(elevation),
            "distance_from_full_manifold_centroid": float(distance_grid[elevation_index, azimuth_index]),
        } for azimuth_index, azimuth in enumerate(azimuths))
    pd.DataFrame(map_rows).to_csv(base.with_name(base.name + "_map_data.csv"), index=False)
    diameters.to_csv(base.with_name(base.name + "_axis_diameters.csv"), index=False)
    correlations.to_csv(base.with_name(base.name + "_density_correlations.csv"), index=False)
    if pooled_rows:
        pd.DataFrame(pooled_rows).to_csv(base.with_name(base.name + "_pooled_density.csv"), index=False)
    pd.DataFrame({
        "optic_flow_centroid_distance": relationship_distance,
        "mstd_preferred_density_relative_to_spherical_mean": relationship_density,
        "elevation_deg": relationship_elevation,
    }).to_csv(base.with_name(base.name + "_density_relationship.csv"), index=False)
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        azimuth_deg=azimuths, elevation_deg=elevations,
        distance_from_full_manifold_centroid=distance_grid,
        left_right_diameter=diameters["left_right_diameter"].to_numpy(),
        forward_backward_diameter=diameters["forward_backward_diameter"].to_numpy(),
        left_right_to_forward_backward_ratio=diameters["left_right_to_forward_backward_ratio"].to_numpy(),
        mstd_grid_centroid_distance=relationship_distance,
        mstd_preferred_density_relative_to_spherical_mean=relationship_density,
        mstd_grid_elevation_deg=relationship_elevation,
        raw_flow_feature_matrix=features,
        feature_definition=np.asarray("flattened [u1,v1,...,u225,v225] optic-flow velocity components"),
        centroid_scope=np.asarray("mean raw flow vector over the full azimuth-by-elevation grid"),
        distance_definition=np.asarray("ordinary L2 norm in raw velocity-component space"),
        ratio_definition=np.asarray("d((0,elevation),(180,elevation)) / d((90,elevation),(270,elevation))"),
    )


def mstd_neuron_preferred_direction_centroid_distance() -> None:
    """Evaluate raw-flow centroid distance at each neuron's continuous preferred direction."""
    import make_fig1_optic_flow_geometry_pdist_metric_choice as flow_geometry

    flow_source = dict(np.load(
        ROOT / "final_figures_common_run_20260818" / "flow_geom" / "optic_flow_ellipsoid_fit.npz"
    ))
    canonical_features = np.asarray(flow_source["X_full"], float)
    centroid = np.mean(canonical_features, axis=0)
    preferred_path = PUB / "optic_flow_3d_centroid_mstd_density_relationship_preferred_directions.csv"
    preferred = pd.read_csv(preferred_path)
    preferred_azimuth = preferred["pd_az_deg"].to_numpy(float) % 360.0
    preferred_elevation = preferred["pd_el_deg"].to_numpy(float)
    neuron_flows = np.stack([
        flow_geometry.flow_vector_for_heading(azimuth, elevation, grid_size=(15, 15), flow_mag=4.0)
        for azimuth, elevation in zip(preferred_azimuth, preferred_elevation)
    ])
    neuron_distance = np.linalg.norm(neuron_flows - centroid, axis=1)

    # The flow generator is linear in translation. This quadratic form evaluates
    # a large uniform-sphere reference without materializing its 450-D vectors.
    basis = np.stack([
        flow_geometry.generate_optic_flow(
            vector, np.zeros(3), grid_size=(15, 15), focal_length=16,
            depth_planes=(2, 4, 8, 16, 32), add_noise=False,
        ).reshape(-1)
        for vector in np.eye(3)
    ])
    gram = basis @ basis.T
    centroid_projection = basis @ centroid
    centroid_squared_norm = float(np.dot(centroid, centroid))
    rng = np.random.default_rng(20260911)
    n_uniform = 200000
    uniform_azimuth = rng.uniform(0.0, 2.0 * np.pi, n_uniform)
    uniform_sin_elevation = rng.uniform(-1.0, 1.0, n_uniform)
    uniform_cos_elevation = np.sqrt(np.maximum(1.0 - uniform_sin_elevation ** 2, 0.0))
    uniform_vectors = 4.0 * np.column_stack([
        uniform_cos_elevation * np.cos(uniform_azimuth),
        -uniform_sin_elevation,
        uniform_cos_elevation * np.sin(uniform_azimuth),
    ])
    uniform_squared_distance = (
        np.einsum("ni,ij,nj->n", uniform_vectors, gram, uniform_vectors)
        - 2.0 * np.einsum("ni,i->n", uniform_vectors, centroid_projection)
        + centroid_squared_norm
    )
    uniform_distance = np.sqrt(np.maximum(uniform_squared_distance, 0.0))

    def distance_for_directions(azimuth_deg: np.ndarray, elevation_deg: np.ndarray) -> np.ndarray:
        azimuth_rad = np.deg2rad(np.asarray(azimuth_deg, float))
        elevation_rad = np.deg2rad(np.asarray(elevation_deg, float))
        vectors = 4.0 * np.stack([
            np.cos(elevation_rad) * np.cos(azimuth_rad),
            -np.sin(elevation_rad),
            np.cos(elevation_rad) * np.sin(azimuth_rad),
        ], axis=-1)
        squared = (
            np.einsum("...i,ij,...j->...", vectors, gram, vectors)
            - 2.0 * np.einsum("...i,i->...", vectors, centroid_projection)
            + centroid_squared_norm
        )
        return np.sqrt(np.maximum(squared, 0.0))

    n_bootstrap = 10000
    observed_bootstrap_mean = np.mean(
        neuron_distance[rng.integers(0, len(neuron_distance), (n_bootstrap, len(neuron_distance)))], axis=1
    )
    uniform_null_mean = np.mean(
        uniform_distance[rng.integers(0, len(uniform_distance), (n_bootstrap, len(neuron_distance)))], axis=1
    )
    elevation_matched_mean = np.empty(n_bootstrap, float)
    azimuth_matched_mean = np.empty(n_bootstrap, float)
    marginals_preserved_mean = np.empty(n_bootstrap, float)
    for bootstrap_index in range(n_bootstrap):
        random_azimuth = rng.uniform(0.0, 360.0, len(neuron_distance))
        random_elevation = np.rad2deg(np.arcsin(rng.uniform(-1.0, 1.0, len(neuron_distance))))
        elevation_matched_mean[bootstrap_index] = np.mean(
            distance_for_directions(random_azimuth, preferred_elevation)
        )
        azimuth_matched_mean[bootstrap_index] = np.mean(
            distance_for_directions(preferred_azimuth, random_elevation)
        )
        marginals_preserved_mean[bootstrap_index] = np.mean(
            distance_for_directions(preferred_azimuth, rng.permutation(preferred_elevation))
        )
    observed_mean = float(np.mean(neuron_distance))
    uniform_mean = float(np.mean(uniform_distance))
    observed_ci = np.percentile(observed_bootstrap_mean, [2.5, 97.5])
    null_p = float((1 + np.sum(uniform_null_mean >= observed_mean)) / (n_bootstrap + 1))
    null_distributions = {
        "Uniform sphere": uniform_null_mean,
        "Elevation matched": elevation_matched_mean,
        "Azimuth matched": azimuth_matched_mean,
        "Both marginals": marginals_preserved_mean,
    }
    null_summary_rows = []
    for label, values in null_distributions.items():
        interval = np.percentile(values, [2.5, 97.5])
        null_summary_rows.append({
            "comparison": label,
            "mean_centroid_distance": float(np.mean(values)),
            "interval_low": float(interval[0]),
            "interval_high": float(interval[1]),
            "p_one_sided_observed_greater": float(
                (1 + np.sum(values >= observed_mean)) / (len(values) + 1)
            ),
        })

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7))
    ax_a, ax_b, ax_c = axes
    distance_limits = (float(min(np.min(neuron_distance), np.min(uniform_distance))),
                       float(max(np.max(neuron_distance), np.max(uniform_distance))))

    scatter = ax_a.scatter(
        preferred_azimuth, preferred_elevation, c=neuron_distance, cmap=RDM_CMAP,
        vmin=distance_limits[0], vmax=distance_limits[1], s=54, alpha=.78,
        edgecolor="white", linewidth=.55,
    )
    ax_a.set(
        xlim=(0, 360), ylim=(-90, 90), xticks=[0, 90, 180, 270, 360],
        yticks=[-90, -45, 0, 45, 90], xlabel="Preferred azimuth (deg)",
        ylabel="Preferred elevation (deg)",
    )
    ax_a.set_title("Individual MSTd preferences", pad=9)
    style_axis(ax_a)
    colorbar = fig.colorbar(scatter, ax=ax_a, fraction=.046, pad=.035)
    colorbar.set_label("Centroid distance")
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(width=1.3, length=4, labelsize=10)
    panel(ax_a, "A", x=-.19, y=1.10)

    ax_b.scatter(
        preferred_azimuth, neuron_distance, s=52, color="#2C6DB2", alpha=.68,
        edgecolor="white", linewidth=.55,
    )
    ax_b.set(
        xlim=(0, 360), xticks=[0, 90, 180, 270, 360],
        xlabel="Preferred azimuth (deg)", ylabel="Distance from optic-flow centroid",
    )
    ax_b.set_title("Geometry at each preferred direction", pad=9)
    style_axis(ax_b)
    panel(ax_b, "B", x=-.19, y=1.10)

    bins = np.linspace(distance_limits[0], distance_limits[1], 18)
    ax_c.hist(
        uniform_distance, bins=bins, density=True, histtype="step", lw=3.0,
        color="0.35", label="Uniform sphere",
    )
    ax_c.hist(
        neuron_distance, bins=bins, density=True, histtype="step", lw=3.0,
        color="#2C6DB2", label="MSTd preferences",
    )
    ax_c.axvline(uniform_mean, color="0.35", lw=1.8, ls=":")
    ax_c.axvline(observed_mean, color="#2C6DB2", lw=1.8, ls=":")
    p_text = "p < 0.001" if null_p < .001 else f"p = {null_p:.3f}"
    ax_c.text(
        .04, .96,
        f"MSTd mean = {observed_mean:.2f}\n"
        f"95% CI [{observed_ci[0]:.2f}, {observed_ci[1]:.2f}]\n"
        f"Uniform mean = {uniform_mean:.2f}\n{p_text}",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=10.2,
    )
    ax_c.set(xlabel="Distance from optic-flow centroid", ylabel="Probability density")
    ax_c.set_title("Geometry sampled by MSTd", pad=9)
    style_axis(ax_c)
    ax_c.legend(frameon=False, loc="lower left", fontsize=10)
    panel(ax_c, "C", x=-.19, y=1.10)

    for axis in axes:
        axis.set_box_aspect(1.0)
    fig.subplots_adjust(left=.075, right=.98, bottom=.16, top=.90, wspace=.48)
    base = save(fig, "mstd_individual_preferred_direction_optic_flow_centroid_distance")
    output = preferred.copy()
    output["optic_flow_centroid_distance"] = neuron_distance
    output.to_csv(base.with_name(base.name + "_neuron_data.csv"), index=False)
    pd.DataFrame([{
        "n_neurons": len(neuron_distance),
        "observed_mean_centroid_distance": observed_mean,
        "observed_bootstrap_ci_low": float(observed_ci[0]),
        "observed_bootstrap_ci_high": float(observed_ci[1]),
        "uniform_sphere_mean_centroid_distance": uniform_mean,
        "monte_carlo_p_one_sided_observed_greater": null_p,
        "uniform_reference_directions": n_uniform,
        "bootstrap_iterations": n_bootstrap,
    }]).to_csv(base.with_name(base.name + "_statistics.csv"), index=False)
    pd.DataFrame(null_summary_rows).to_csv(base.with_name(base.name + "_matched_nulls.csv"), index=False)
    uniform_hist, histogram_edges = np.histogram(uniform_distance, bins=bins, density=True)
    neuron_hist, _ = np.histogram(neuron_distance, bins=bins, density=True)
    pd.DataFrame({
        "bin_left": histogram_edges[:-1], "bin_right": histogram_edges[1:],
        "uniform_sphere_density": uniform_hist, "mstd_preference_density": neuron_hist,
    }).to_csv(base.with_name(base.name + "_histogram_data.csv"), index=False)
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        preferred_azimuth_deg=preferred_azimuth,
        preferred_elevation_deg=preferred_elevation,
        neuron_centroid_distance=neuron_distance,
        uniform_sphere_centroid_distance=uniform_distance,
        observed_bootstrap_mean=observed_bootstrap_mean,
        uniform_sphere_null_mean=uniform_null_mean,
        elevation_matched_null_mean=elevation_matched_mean,
        azimuth_matched_null_mean=azimuth_matched_mean,
        marginals_preserved_null_mean=marginals_preserved_mean,
        full_manifold_centroid=centroid,
        distance_definition=np.asarray("ordinary L2 norm between exact raw optic-flow vector and full-grid centroid"),
        flow_representation=np.asarray("flattened [u1,v1,...,u225,v225], speed 4, no noise"),
    )


def optic_flow_centroid_geometry_mstd_allocation_single_row() -> None:
    """Summarize raw-flow geometry, pooled MSTd allocation, and matched nulls."""
    pooled_base = OUT / "optic_flow_centroid_distance_1d_2d_axis_ratio_with_pooled_mstd_density"
    neuron_base = OUT / "mstd_individual_preferred_direction_optic_flow_centroid_distance"
    geometry = dict(np.load(pooled_base.with_name(pooled_base.name + "_source_data.npz")))
    pooled = pd.read_csv(pooled_base.with_name(pooled_base.name + "_pooled_density.csv"))
    neuron_stats = pd.read_csv(neuron_base.with_name(neuron_base.name + "_statistics.csv")).iloc[0]
    matched_nulls = pd.read_csv(neuron_base.with_name(neuron_base.name + "_matched_nulls.csv"))

    azimuths = np.asarray(geometry["azimuth_deg"], float)
    elevations = np.asarray(geometry["elevation_deg"], float)
    distance_grid = np.asarray(geometry["distance_from_full_manifold_centroid"], float)
    left_right = np.asarray(geometry["left_right_diameter"], float)
    forward_backward = np.asarray(geometry["forward_backward_diameter"], float)
    ratio = np.asarray(geometry["left_right_to_forward_backward_ratio"], float)

    fig = plt.figure(figsize=(20.4, 4.45))
    grid = fig.add_gridspec(1, 5, width_ratios=[1.12, 1.08, 1.08, .92, 1.18], wspace=.52)
    axes = [fig.add_subplot(grid[0, index]) for index in range(5)]
    ax_a, ax_b, ax_c, ax_d, ax_e = axes

    for elevation, color, label in (
        (0.0, "#0072B2", "0 deg elevation"),
        (45.0, "#D55E00", "+/-45 deg elevation"),
    ):
        index = int(np.argmin(np.abs(elevations - elevation)))
        ax_a.plot(azimuths, distance_grid[index], color=color, lw=3.1, label=label)
    ax_a.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360], xlabel="Azimuth (deg)",
             ylabel="Distance from optic-flow centroid")
    ax_a.set_title("Azimuth slices", pad=9); style_axis(ax_a)
    ax_a.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.27),
                ncol=2, columnspacing=1.0, handlelength=2.0)

    closed_distance = np.column_stack([distance_grid, distance_grid[:, 0]])
    mesh = ax_b.pcolormesh(np.r_[azimuths, 360.0], elevations, closed_distance,
                           cmap=RDM_CMAP, shading="nearest", rasterized=False)
    ax_b.set(xlim=(0, 360), ylim=(-90, 90), xticks=[0, 90, 180, 270, 360],
             yticks=[-90, -45, 0, 45, 90], xlabel="Azimuth (deg)", ylabel="Elevation (deg)")
    ax_b.set_title("Full heading space", pad=9); style_axis(ax_b)
    colorbar = fig.colorbar(mesh, ax=ax_b, fraction=.046, pad=.035)
    colorbar.set_label("Distance"); colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(width=1.2, length=4, labelsize=9.5)

    ax_c.plot(elevations, left_right, color="#0072B2", marker="o", ms=6.3, lw=2.9, label="Left-right")
    ax_c.plot(elevations, forward_backward, color="#D55E00", marker="o", ms=6.3, lw=2.9,
              label="Forward-backward")
    ax_c.set(xlim=(-90, 90), ylim=(0, 1.12 * float(np.max(left_right))),
             xticks=[-90, -45, 0, 45, 90], xlabel="Elevation (deg)",
             ylabel="Opposite-azimuth distance")
    ax_c.set_title("Within-elevation diameters", pad=9); style_axis(ax_c)
    ax_c.legend(frameon=False, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, -.27),
                ncol=2, columnspacing=1.0, handlelength=2.0)
    finite = np.isfinite(ratio)
    ratio_mean = float(np.mean(ratio[finite]))
    ax_c.text(.5, .085, f"Left-right / forward-backward = {ratio_mean:.2f}",
              transform=ax_c.transAxes, ha="center", va="center", fontsize=10.2)

    positions = np.arange(len(pooled))
    observed = pooled["relative_mstd_density"].to_numpy(float)
    errors = np.vstack([
        observed - pooled["bootstrap_ci_low"].to_numpy(float),
        pooled["bootstrap_ci_high"].to_numpy(float) - observed,
    ])
    ax_d.errorbar(positions, observed, yerr=errors, fmt="o", color="#2A7F62",
                  ms=8.2, lw=2.3, capsize=5, capthick=1.9)
    ax_d.axhline(1.0, color="0.55", lw=1.4, ls="--", zorder=0)
    ax_d.set(xlim=(-.5, 2.5), ylim=(0, max(2.15, 1.08 * float(pooled["bootstrap_ci_high"].max()))),
             xticks=positions, xticklabels=["Low", "Middle", "High"],
             xlabel="Centroid-distance band", ylabel="MSTd density\n(relative to non-pole mean)")
    ax_d.set_title("Pooled allocation", pad=9); style_axis(ax_d)

    null_order = ["Both marginals", "Azimuth matched", "Elevation matched", "Uniform sphere"]
    null_table = matched_nulls.set_index("comparison").loc[null_order]
    labels = ["Observed MSTd", "Both marginals", "Azimuth matched", "Elevation matched", "Uniform sphere"]
    means = np.r_[float(neuron_stats["observed_mean_centroid_distance"]),
                  null_table["mean_centroid_distance"].to_numpy(float)]
    lows = np.r_[float(neuron_stats["observed_bootstrap_ci_low"]),
                 null_table["interval_low"].to_numpy(float)]
    highs = np.r_[float(neuron_stats["observed_bootstrap_ci_high"]),
                  null_table["interval_high"].to_numpy(float)]
    y_positions = np.arange(len(labels))[::-1]
    colors = ["#2C6DB2"] + ["0.42"] * 4
    for y_position, mean, low, high, color in zip(y_positions, means, lows, highs, colors):
        ax_e.errorbar(mean, y_position, xerr=np.array([[mean - low], [high - mean]]),
                      fmt="o", color=color, ms=7.4, lw=2.0, capsize=4)
    p_values = null_table["p_one_sided_observed_greater"].to_numpy(float)
    for y_position, high, p_value in zip(y_positions[1:], highs[1:], p_values):
        p_label = "p < 0.001" if p_value < .001 else f"p = {p_value:.2f}"
        ax_e.text(high + .035, y_position, p_label, ha="left", va="center", fontsize=8.8)
    ax_e.set_yticks(y_positions, [label.replace(" ", "\n", 1) for label in labels])
    ax_e.set_xlabel("Mean centroid distance")
    ax_e.set_title("Matched null models", pad=9); style_axis(ax_e)

    for label, axis in zip("ABCDE", axes):
        axis.set_box_aspect(1.0)
        panel(axis, label, x=-.20, y=1.12)
    fig.subplots_adjust(left=.055, right=.99, bottom=.25, top=.89)
    base = save(fig, "optic_flow_centroid_geometry_mstd_allocation_single_row")
    matched_nulls.to_csv(base.with_name(base.name + "_matched_nulls.csv"), index=False)
    pooled.to_csv(base.with_name(base.name + "_pooled_density.csv"), index=False)
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        azimuth_deg=azimuths, elevation_deg=elevations,
        distance_from_full_manifold_centroid=distance_grid,
        left_right_diameter=left_right,
        forward_backward_diameter=forward_backward,
        left_right_to_forward_backward_ratio=ratio,
        pooled_density=observed,
        pooled_density_ci_low=pooled["bootstrap_ci_low"].to_numpy(float),
        pooled_density_ci_high=pooled["bootstrap_ci_high"].to_numpy(float),
        observed_neuron_mean_centroid_distance=np.asarray(means[0]),
        comparison_mean_centroid_distance=means,
        comparison_interval_low=lows,
        comparison_interval_high=highs,
        comparison_labels=np.asarray(labels),
    )


def optic_flow_mstd_preferred_density_aligned_maps(include_geometry_context: bool = False) -> None:
    """Compare optic-flow excursion and MSTd preference density on one heading grid."""
    source_stem = PUB / "optic_flow_3d_centroid_mstd_density_relationship"
    source = dict(np.load(source_stem.with_suffix(".npz")))
    pooled_stem = OUT / "optic_flow_centroid_distance_1d_2d_axis_ratio_with_pooled_mstd_density"
    pooled = pd.read_csv(pooled_stem.with_name(pooled_stem.name + "_pooled_density.csv"))
    azimuths = np.asarray(source["mstd_azimuth_deg"], float)
    elevations = np.asarray(source["mstd_elevation_deg"], float)
    distance = np.asarray(source["downsampled_raw_centroid_distance"], float)
    density = np.asarray(source["mstd_density_relative_to_spherical_mean"], float)
    if distance.shape != density.shape or distance.shape != (len(elevations), len(azimuths)):
        raise ValueError("The optic-flow and MSTd maps must share the same heading grid")

    azimuth_edges = np.arange(-22.5, 382.5 + 1e-6, 45.0)
    elevation_edges = np.asarray([-90.0, -67.5, -22.5, 22.5, 67.5, 90.0])
    if include_geometry_context:
        fig = plt.figure(figsize=(15.8, 9.2))
        grid = fig.add_gridspec(2, 6, wspace=.45, hspace=.56)
        top_grid = grid[0, :].subgridspec(1, 3, wspace=.22)
        ax_curve = fig.add_subplot(top_grid[0, 0])
        ax_distance = fig.add_subplot(top_grid[0, 1])
        ax_density = fig.add_subplot(top_grid[0, 2])
        ax_diameters = fig.add_subplot(grid[1, 1:3])
        ax_allocation = fig.add_subplot(grid[1, 3:5])
        axes = [ax_curve, ax_distance, ax_density, ax_diameters, ax_allocation]

        full_azimuths = np.asarray(source["full_azimuth_deg"], float)
        full_elevations = np.asarray(source["full_elevation_deg"], float)
        full_distance = np.asarray(source["full_raw_centroid_distance"], float)
        for elevation, color, label in (
            (0.0, "#0072B2", "0 deg elevation"),
            (45.0, "#D55E00", "+/-45 deg elevation"),
        ):
            row = int(np.argmin(np.abs(full_elevations - elevation)))
            ax_curve.plot(full_azimuths, full_distance[row], color=color, lw=3.2, label=label)
        ax_curve.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360],
                     xlabel="Azimuth (deg)", ylabel="Distance from optic-flow centroid")
        ax_curve.set_title("Azimuth slices", pad=9)
        ax_curve.set_box_aspect(1.0)
        style_axis(ax_curve)
        ax_curve.legend(frameon=False, fontsize=10, loc="upper center",
                        bbox_to_anchor=(.5, -.27), ncol=2, columnspacing=1.1, handlelength=2.0)

        diameter_source = OUT / "optic_flow_centroid_distance_1d_2d_axis_ratio_raw_velocity_axis_diameters.csv"
        diameters = pd.read_csv(diameter_source)
        left_right = diameters["left_right_diameter"].to_numpy(float)
        forward_backward = diameters["forward_backward_diameter"].to_numpy(float)
        diameter_elevations = diameters["elevation_deg"].to_numpy(float)
        ratio = diameters["left_right_to_forward_backward_ratio"].to_numpy(float)
        for values, color, label in (
            (left_right, "#0072B2", "Left-right"),
            (forward_backward, "#D55E00", "Forward-backward"),
        ):
            ax_diameters.plot(diameter_elevations, values, marker="o", ms=6.5,
                              lw=3.0, color=color, label=label)
        ax_diameters.set(xlim=(-90, 90), ylim=(0, 1.12 * float(np.max(left_right))),
                         xticks=[-90, -45, 0, 45, 90], xlabel="Elevation (deg)",
                         ylabel="Opposite-azimuth distance")
        ratio_mean = float(np.nanmean(ratio))
        ax_diameters.text(.04, .96, f"Mean ratio = {ratio_mean:.2f}",
                          transform=ax_diameters.transAxes, ha="left", va="top", fontsize=10.2)
        ax_diameters.set_title("Within-elevation diameters", pad=9)
        ax_diameters.set_box_aspect(1.0)
        style_axis(ax_diameters)
        ax_diameters.legend(frameon=False, fontsize=10, loc="upper center",
                            bbox_to_anchor=(.5, -.27), ncol=2, columnspacing=1.1, handlelength=2.0)
    else:
        fig = plt.figure(figsize=(14.0, 5.3))
        grid = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.16, .90], wspace=.48)
        axes = [fig.add_subplot(grid[0, index]) for index in range(3)]
        ax_distance, ax_density, ax_allocation = axes

    for ax, values, title, norm, bar_label in (
        (ax_distance, distance, "Optic-flow centroid distance", None, "Raw-flow distance"),
        (ax_density, density, "MSTd preferred-direction density",
         PowerNorm(gamma=.55, vmin=0.0, vmax=float(np.max(density))),
         "Density / mean bin density"),
    ):
        shown = np.column_stack([values, values[:, 0]])
        mesh = ax.pcolormesh(azimuth_edges, elevation_edges, shown, cmap=RDM_CMAP,
                             norm=norm, shading="flat", rasterized=False)
        ax.set(xlim=(0, 360), ylim=(-90, 90),
               xticks=[0, 90, 180, 270, 360], yticks=[-90, -45, 0, 45, 90],
               xlabel="Azimuth (deg)", ylabel="Elevation (deg)")
        ax.set_title(title, pad=9)
        ax.set_box_aspect(1.0)
        style_axis(ax)
        bar = fig.colorbar(mesh, ax=ax, fraction=.046, pad=.028, shrink=.86)
        if not (include_geometry_context and ax is ax_distance):
            bar.set_label(bar_label)
        bar.outline.set_visible(False)
        bar.ax.tick_params(width=1.3, length=4, labelsize=10)
        if include_geometry_context and ax is ax_density:
            density_bar = bar

    ax = ax_allocation
    x = np.arange(len(pooled))
    y = pooled["relative_mstd_density"].to_numpy(float)
    lower = pooled["bootstrap_ci_low"].to_numpy(float)
    upper = pooled["bootstrap_ci_high"].to_numpy(float)
    ax.errorbar(x, y, yerr=np.vstack([y - lower, upper - y]), fmt="o",
                color="#2A7F62", ms=9, lw=2.6, capsize=6, capthick=2.0)
    ax.axhline(1.0, color="0.55", ls="--", lw=1.5)
    ax.set(xlim=(-.5, 2.5), ylim=(0, max(2.15, 1.10 * float(np.max(upper)))),
           xticks=x, xticklabels=["Low", "Middle", "High"],
           xlabel="Optic-flow distance band",
           ylabel="MSTd density\n(relative to non-pole mean)")
    ax.set_title("Preferred allocation by distance", pad=9)
    ax.set_box_aspect(1.0)
    style_axis(ax)

    for label, ax in zip("ABCDE", axes):
        panel(ax, label, x=-.18, y=1.12)
    if include_geometry_context:
        fig.subplots_adjust(left=.075, right=.975, bottom=.13, top=.93)
        # Square panels are height-constrained, so adjust their visible gaps directly.
        for shifted_ax, offset in ((ax_curve, .07), (ax_density, -.06),
                                   (density_bar.ax, -.06), (ax_diameters, .035),
                                   (ax_allocation, -.035)):
            position = shifted_ax.get_position()
            shifted_ax.set_position([position.x0 + offset, position.y0,
                                     position.width, position.height])
        stem = "optic_flow_mstd_preferred_density_aligned_maps_with_geometry_context"
    else:
        fig.subplots_adjust(left=.07, right=.98, bottom=.16, top=.90)
        stem = "optic_flow_mstd_preferred_density_aligned_maps"
    base = save(fig, stem)
    pooled.to_csv(base.with_name(base.name + "_pooled_density.csv"), index=False)
    rows = [{"azimuth_deg": float(azimuth), "elevation_deg": float(elevation),
             "raw_flow_centroid_distance": float(distance[ei, ai]),
             "mstd_density_relative_to_mean_bin_density": float(density[ei, ai])}
            for ei, elevation in enumerate(elevations)
            for ai, azimuth in enumerate(azimuths)]
    pd.DataFrame(rows).to_csv(base.with_name(base.name + "_map_data.csv"), index=False)
    source_arrays = dict(azimuth_deg=azimuths, elevation_deg=elevations,
                         raw_flow_centroid_distance=distance,
                         mstd_density_relative_to_mean_bin_density=density,
                         pooled_density=y, pooled_ci_low=lower, pooled_ci_high=upper,
                         pole_handling=np.asarray("pole rows shown in maps, excluded from pooled bands"))
    if include_geometry_context:
        source_arrays.update(full_azimuth_deg=full_azimuths,
                             full_elevation_deg=full_elevations,
                             full_raw_centroid_distance=full_distance,
                             diameter_elevation_deg=diameter_elevations,
                             left_right_diameter=left_right,
                             forward_backward_diameter=forward_backward,
                             left_right_to_forward_backward_ratio=ratio)
    np.savez_compressed(base.with_name(base.name + "_source_data.npz"), **source_arrays)


def centroid_density_reproduction() -> None:
    """Restyle the existing centroid-density analysis without recomputing it."""
    stem = PUB / "optic_flow_3d_centroid_mstd_density_relationship"
    z = dict(np.load(stem.with_suffix(".npz")))
    diameters = pd.read_csv(stem.with_name(stem.name + "_axis_diameters.csv"))
    correlations = pd.read_csv(stem.with_name(stem.name + "_correlations.csv"))
    elevation_test = pd.read_csv(stem.with_name(stem.name + "_large_elevation_test.csv")).iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.5))
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    positions = np.arange(len(diameters))
    bars = ax_a.bar(
        positions,
        diameters["high_dimensional_diameter"],
        width=.67,
        color=["#2A9D8F", "#4C78A8", "#7A7A7A"],
        edgecolor="none",
    )
    ax_a.set_xticks(positions, diameters["axis"])
    ax_a.set_ylabel("High-dimensional diameter")
    ax_a.set_title("Optic-flow manifold axes", pad=9)
    ax_a.set_ylim(0, float(diameters["high_dimensional_diameter"].max()) * 1.18)
    for bar, value in zip(bars, diameters["high_dimensional_diameter"]):
        ax_a.text(bar.get_x() + bar.get_width() / 2, float(value) + .42,
                  f"{value:.2f}", ha="center", va="bottom", fontsize=11.5)
    style_axis(ax_a); panel(ax_a, "A")

    full_az = np.asarray(z["full_azimuth_deg"], float)
    full_el = np.asarray(z["full_elevation_deg"], float)
    full_distance = np.asarray(z["full_raw_centroid_distance"], float)
    im_b = ax_b.imshow(
        full_distance,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        extent=[0, 360, full_el[0] - 7.5, full_el[-1] + 7.5],
    )
    ax_b.set(xlim=(0, 360), ylim=(-90, 90), xticks=[0, 90, 180, 270, 360],
             yticks=[-90, -45, 0, 45, 90], xlabel="Azimuth (deg)", ylabel="Elevation (deg)")
    ax_b.set_title("Distance from optic-flow centroid", pad=9)
    style_axis(ax_b)
    cb_b = fig.colorbar(im_b, ax=ax_b, fraction=.046, pad=.035)
    cb_b.set_label("Euclidean distance"); cb_b.outline.set_visible(False)
    cb_b.ax.tick_params(width=1.4, length=4.5, labelsize=10.5)
    panel(ax_b, "B")

    mstd_az = np.asarray(z["mstd_azimuth_deg"], float)
    mstd_el = np.asarray(z["mstd_elevation_deg"], float)
    density = np.asarray(z["mstd_density_relative_to_spherical_mean"], float)
    im_c = ax_c.imshow(
        density,
        origin="lower",
        aspect="auto",
        cmap="cividis",
        norm=PowerNorm(gamma=.55, vmin=0, vmax=float(np.nanmax(density))),
        extent=[0, 360, -112.5, 112.5],
    )
    ax_c.set(xlim=(0, 360), ylim=(-90, 90), xticks=[0, 90, 180, 270, 360],
             yticks=[-90, -45, 0, 45, 90], xlabel="Azimuth (deg)", ylabel="Elevation (deg)")
    ax_c.set_title("MSTd preferred-heading density", pad=9)
    style_axis(ax_c)
    cb_c = fig.colorbar(im_c, ax=ax_c, fraction=.046, pad=.035)
    cb_c.set_label("Density / spherical mean"); cb_c.outline.set_visible(False)
    cb_c.ax.tick_params(width=1.4, length=4.5, labelsize=10.5)
    ax_c.text(
        .03, .96,
        f"|Elevation| > 45 deg: {100 * elevation_test['observed_fraction']:.1f}%\n"
        f"Uniform sphere: {100 * elevation_test['uniform_sphere_fraction']:.1f}%\n"
        f"Exact binomial p = {elevation_test['exact_binomial_p']:.1e}",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=10.2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .86, "pad": 2.0},
    )
    panel(ax_c, "C")

    centroid = np.asarray(z["downsampled_raw_centroid_distance"], float).ravel()
    density_flat = density.ravel()
    abs_elevation = np.repeat(np.abs(mstd_el), len(mstd_az))
    scatter = ax_d.scatter(centroid, density_flat, c=abs_elevation, cmap="viridis",
                           s=72, edgecolor="white", linewidth=.8, zorder=3)
    slope, intercept = np.polyfit(centroid, density_flat, 1)
    line_x = np.linspace(float(centroid.min()), float(centroid.max()), 100)
    ax_d.plot(line_x, intercept + slope * line_x, color=".20", lw=2.8, zorder=2)
    ax_d.set(xlabel="Optic-flow centroid distance", ylabel="MSTd density / spherical mean")
    ax_d.set_title("Geometry-density relationship", pad=9)
    all_bins, nonpoles = correlations.iloc[0], correlations.iloc[1]
    ax_d.text(
        .03, .97,
        f"All bins: Spearman rho = {all_bins['spearman_r']:.2f} "
        f"[{all_bins['spearman_bootstrap_ci_low']:.2f}, {all_bins['spearman_bootstrap_ci_high']:.2f}]\n"
        f"Without poles: rho = {nonpoles['spearman_r']:.2f} "
        f"[{nonpoles['spearman_bootstrap_ci_low']:.2f}, {nonpoles['spearman_bootstrap_ci_high']:.2f}]",
        transform=ax_d.transAxes, ha="left", va="top", fontsize=10.2,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": .86, "pad": 2.0},
    )
    style_axis(ax_d)
    cb_d = fig.colorbar(scatter, ax=ax_d, fraction=.046, pad=.035)
    cb_d.set_label("|Elevation| (deg)"); cb_d.outline.set_visible(False)
    cb_d.ax.tick_params(width=1.4, length=4.5, labelsize=10.5)
    panel(ax_d, "D")

    fig.suptitle("Global optic-flow geometry and MSTd heading allocation",
                 fontsize=18, fontweight="normal", y=.985)
    fig.subplots_adjust(left=.075, right=.965, bottom=.09, top=.90, wspace=.35, hspace=.43)
    save(fig, "centroid_density_relationship_axes_reworked")


def mean_population_activity_reproduction() -> None:
    """Extract the mean-activity panel from the established activity analysis."""
    datasets = [
        ("Uniform-L2", "Uniform-L2", "#1B9E77"),
        ("Macaque", "Macaque", "#E7298A"),
        ("Uniform", "Uniform", "#7570B3"),
        ("MSTd neurons", "Real_MSTd", "#D95F02"),
    ]
    fig, ax = plt.subplots(figsize=(9.3, 5.2))
    rows = []
    for label, key, color in datasets:
        data = load_response_npz(PUB, key)
        normalized = unit_normalize_grid(response_grid(data))
        elevations = np.asarray(data["el_vals"], float)
        azimuths = np.asarray(data["az_vals"], float)
        elevation_index = int(np.argmin(np.abs(elevations)))
        curve = np.nanmean(normalized[elevation_index], axis=1)
        curve /= np.nanmean(curve) + 1e-12
        ax.plot(np.r_[azimuths, 360.0], np.r_[curve, curve[0]], color=color, lw=3.1, label=label)
        rows.extend({"population": label, "azimuth_deg": float(az),
                     "mean_activity_relative_to_azimuth_mean": float(value),
                     "elevation_deg": float(elevations[elevation_index])}
                    for az, value in zip(azimuths, curve))
    ax.set(xlim=(0, 360), xticks=[0, 90, 180, 270, 360],
           xlabel="Azimuth at 0 elevation (deg)", ylabel="Mean activity (relative mean)")
    ax.set_title("Mean population activity", pad=9)
    style_axis(ax)
    ax.legend(frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.015, .5),
              fontsize=10.5, labelspacing=.7, handlelength=2.4)
    fig.subplots_adjust(left=.12, right=.76, bottom=.15, top=.91)
    base = save(fig, "mean_population_activity_across_azimuth_axes_reworked")
    pd.DataFrame(rows).to_csv(base.with_name(base.name + "_source_data.csv"), index=False)


def figure7(n_iter: int) -> None:
    specs=[("MSTd population","Real_MSTd"),("Uniform-L2 model","Uniform-L2"),("Macaque-statistics model","Macaque")]; summaries=[]; curves=[]
    fig,axs=plt.subplots(1,3,figsize=(13.3,4.45)); fig.subplots_adjust(left=.075,right=.985,bottom=.19,top=.82,wspace=.34)
    for i,((label,key),ax) in enumerate(zip(specs,axs)):
        z=np.load(PUB/f"model_real_combined__{key}_fisher.npz"); az=np.asarray(z["az_vals"],float); els=np.asarray(z["el_vals"],float); X=np.asarray(z["X"],float); target=np.array([-45.,0.,45.]); ei=[int(np.argmin(abs(els-e))) for e in target]
        kw=dict(noise_model="const",fano=1.,rate_floor_abs=1e-9,rate_floor_frac=.02,rectify_for_fi=False,tuning_smooth_sigma_deg=7.5)
        maps=fisher_maps_from_matrix(X,az,els,**kw); units=fisher_unit_contributions(X,az,els,**kw)["F_azimuth"]
        curve=np.nanmean(maps["F_azimuth"][ei],axis=0); curve/=np.nanmax(curve); fw=circular_distance_deg(az,90)<=45; bw=circular_distance_deg(az,270)<=45
        per_f=np.nanmean(units[np.ix_(ei,fw,np.arange(units.shape[2]))],axis=(0,1)); per_b=np.nanmean(units[np.ix_(ei,bw,np.arange(units.shape[2]))],axis=(0,1)); stats=signflip_and_bootstrap_batched(per_f-per_b,n_iter,20260909+i)
        ax.plot(az,curve,color="#254E70",lw=3); ax.axvspan(45,135,color="#1B9E77",alpha=.10,lw=0); ax.axvspan(225,315,color="#D95F02",alpha=.10,lw=0); mark_fb(ax); ax.set(xlim=(0,360),ylim=(0,1.06),xticks=[0,90,180,270,360],xlabel="Azimuth (deg)"); ax.set_title(label); style_axis(ax)
        panel(ax,chr(ord("C")+i),fontweight="normal")
        if i==0: ax.set_ylabel("FI averaged across elevations")
        p=stats["signflip_p_one_sided_forward_gt_backward"]
        if p < .001:
            textp="p < 0.001"
        elif p < .01:
            textp=f"p = {p:.3f}"
        else:
            textp=f"p = {p:.2f}"
        ax.text(.50,.94,textp,transform=ax.transAxes,ha="center",va="top",fontsize=11)
        summaries.append({"population":label,"forward_mean":per_f.sum(),"backward_mean":per_b.sum(),**stats,"elevations":"-45,0,45","window_half_width_deg":45,"smoothing_sigma_deg":7.5})
        curves.extend({"population":label,"azimuth_deg":a,"normalized_mean_FI":v} for a,v in zip(az,curve))
    base=save(fig,"figure7_fi_forward_backward_pooled_elevations")
    pd.DataFrame(summaries).to_csv(base.with_name(base.name+"_statistics.csv"),index=False); pd.DataFrame(curves).to_csv(base.with_name(base.name+"_curves.csv"),index=False)


def main() -> None:
    global OUT
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--outdir",type=Path,default=OUT); p.add_argument("--n-iterations",type=int,default=100000); args=p.parse_args(); OUT=args.outdir
    setup_style(); figure1(); figure1(nonlinear_rotated=True); figure2("separate"); figure2("full_space"); mstd_sorted_tuning_heatmap(); figure3(); figure4a(); figure4b(); figure5(); figure6(); rdm_elevation_comparisons(); optic_flow_metric_candidates(); optic_flow_rdm_fullspace_3d_mds_figures(); optic_flow_highdimensional_geometry_figures(); optic_flow_centroid_distance_by_azimuth(); optic_flow_centroid_distance_1d_2d_and_axis_ratio(); optic_flow_centroid_distance_1d_2d_and_axis_ratio(include_pooled_density=True); mstd_neuron_preferred_direction_centroid_distance(); optic_flow_centroid_geometry_mstd_allocation_single_row(); optic_flow_mstd_preferred_density_aligned_maps(); optic_flow_mstd_preferred_density_aligned_maps(include_geometry_context=True); figure7(args.n_iterations); centroid_density_reproduction(); mean_population_activity_reproduction()
    print(f"[done] wrote reworked figures to {OUT.resolve()}")


if __name__ == "__main__":
    main()
