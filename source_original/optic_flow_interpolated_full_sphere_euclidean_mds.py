#!/usr/bin/env python3
"""Joint Euclidean MDS of interpolated raw flow fields over the full heading sphere."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import pdist, squareform

import mean_population_activity_with_mt_panels as style
from optic_flow_rdm_mds_fisher_elevations_publication import classical_mds


OUT=style.OUT/"joint_flow_mds_population_tuning_20261016"
SOURCE=style.PUB/"flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz"
STEM="optic_flow_full_sphere_interpolated_euclidean_mds3d_20261019"


def save(fig,stem):
    fig.canvas.draw()
    extra=list(fig.texts)+[label for ax in fig.axes if hasattr(ax,"zaxis")
                          for label in (ax.xaxis.label,ax.yaxis.label,ax.zaxis.label)]
    for ext in ["png","pdf","svg"]:
        fig.savefig(OUT/f"{stem}.{ext}",dpi=300 if ext=="png" else None,
                    bbox_inches="tight",bbox_extra_artists=extra,pad_inches=.15)
    plt.close(fig)


def heading_vectors(az,el):
    a,e=np.deg2rad(az),np.deg2rad(el)
    return np.column_stack([np.cos(e)*np.cos(a),-np.sin(e),np.cos(e)*np.sin(a)])


def interpolate_fields():
    with np.load(SOURCE) as z:
        az,el,original=z["az_vals"],z["el_vals"],z["X"]
    cube=original.reshape(len(el),len(az),-1)
    dense_az=np.arange(0.,360.,5.)
    dense_el=np.arange(-90.,91.,5.)
    az_spline=CubicSpline(np.r_[az,360.],np.concatenate([cube,cube[:,:1]],axis=1),
                          axis=1,bc_type="periodic")
    el_spline=CubicSpline(el,az_spline(dense_az),axis=0,bc_type="not-a-knot")
    dense=el_spline(dense_el)
    # Pole azimuth is undefined: one input field per pole enters the distance matrix.
    dense[0]=dense[0].mean(axis=0)
    dense[-1]=dense[-1].mean(axis=0)
    index=np.empty((len(dense_el),len(dense_az)),int)
    index[0]=0
    index[1:-1]=np.arange(1,1+(len(dense_el)-2)*len(dense_az)).reshape(len(dense_el)-2,-1)
    index[-1]=index[-2,-1]+1
    features=np.vstack([dense[0,0],dense[1:-1].reshape(-1,dense.shape[-1]),dense[-1,0]])
    stim_az=np.r_[np.nan,np.tile(dense_az,len(dense_el)-2),np.nan]
    stim_el=np.r_[-90.,np.repeat(dense_el[1:-1],len(dense_az)),90.]
    np.testing.assert_allclose(features[index],dense,atol=1e-12)
    # Interpolation must preserve every original sampled flow field.
    anchored=dense[np.searchsorted(dense_el,el)][:,np.searchsorted(dense_az,az)]
    np.testing.assert_allclose(anchored,cube,atol=1e-12)
    original_stim=np.array([(a,e) for e in el for a in az])
    coefficients=np.linalg.lstsq(heading_vectors(*original_stim.T),original,rcond=None)[0]
    reference=np.einsum("si,ij->sj",heading_vectors(np.nan_to_num(stim_az),stim_el),coefficients)
    diagnostics=dict(n_original_fields=len(original),n_unique_interpolated_headings=len(features),
                     azimuth_step_deg=5,elevation_step_deg=5,n_features=features.shape[1],
                     original_linear_heading_fit_relative_error=float(np.linalg.norm(
                         np.einsum("si,ij->sj",heading_vectors(*original_stim.T),coefficients)-original)/np.linalg.norm(original)),
                     interpolation_relative_error_against_linear_flow=float(
                         np.linalg.norm(features-reference)/np.linalg.norm(reference)))
    return features,index,dense_az,dense_el,stim_az,stim_el,original,diagnostics


def fit_joint(features,index,az,el):
    print(f"Computing joint Euclidean MDS: {len(features)} headings, {features.shape[1]} features",flush=True)
    distances=squareform(pdist(features,metric="euclidean"))
    coordinates=classical_mds(distances,dimensions=3)
    zero=coordinates[index[np.flatnonzero(el==0)[0]]]
    lateral=zero[np.flatnonzero(az==0)[0]]-zero[np.flatnonzero(az==180)[0]]
    forward=zero[np.flatnonzero(az==90)[0]]-zero[np.flatnonzero(az==270)[0]]
    first=lateral/np.linalg.norm(lateral)
    second=forward-first*np.dot(first,forward)
    second/=np.linalg.norm(second)
    third=np.cross(first,second)
    if np.dot(coordinates[-1]-coordinates[0],third)<0:
        third=-third
    basis=np.column_stack([first,second,third])
    np.testing.assert_allclose(basis.T@basis,np.eye(3),atol=1e-12)
    oriented=np.einsum("si,ij->sj",coordinates,basis)
    error=float(np.linalg.norm(pdist(oriented)-squareform(distances))/np.linalg.norm(squareform(distances)))
    return distances,coordinates,oriented,basis,error


def full_sphere(ax,mesh,az,el):
    closed=np.concatenate([mesh,mesh[:,:1]],axis=1)
    cmap=plt.get_cmap("twilight_shifted")
    norm=Normalize(0,360)
    facecolors=np.broadcast_to(cmap(norm(az+2.5))[None,:,:],(len(el),len(az),4)).copy()
    # The surface joins interpolated high-dimensional fields, not interpolated MDS coordinates.
    ax.plot_surface(closed[:,:,0],closed[:,:,1],closed[:,:,2],
                    facecolors=facecolors,rcount=len(el),ccount=len(az)+1,
                    shade=False,alpha=.28,linewidth=0,antialiased=True)
    for j,a in enumerate(az):
        if a%30==0:
            ax.plot(*mesh[:,j].T,color=cmap(norm(a)),lw=1.2,alpha=.85)
    for i,e in enumerate(el):
        if e%15==0 and abs(e)<90:
            ax.plot(*closed[i].T,color="0.3",lw=.85,alpha=.45)
    # Show dense samples, excluding duplicate pole azimuths.
    ax.scatter(*mesh[1:-1:2,::2].reshape(-1,3).T,
               c=np.tile(az[::2],len(mesh[1:-1:2])),cmap=cmap,norm=norm,
               s=8,alpha=.8,depthshade=False,linewidths=0)
    ax.scatter(*np.array([mesh[0,0],mesh[-1,0]]).T,color="0.35",s=20,depthshade=False)
    points=mesh.reshape(-1,3)
    span=np.ptp(points,axis=0)
    center=(points.max(axis=0)+points.min(axis=0))/2
    for setlim,c,s in zip([ax.set_xlim,ax.set_ylim,ax.set_zlim],center,span):
        setlim(c-.56*s,c+.56*s)
    ax.set_box_aspect(span,zoom=1.07)
    ax.set_proj_type("ortho")
    ax.view_init(elev=22,azim=-55)
    ax.set(xlabel="MDS 1",ylabel="MDS 2",zlabel="MDS 3")
    ax.grid(False)
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.pane.set_visible(False)
        axis.line.set_linewidth(1.7)
        axis.set_major_locator(MaxNLocator(3))
        axis.labelpad=5
    ax.tick_params(labelsize=11,pad=2)
    return ScalarMappable(norm=norm,cmap=cmap)


def plot(oriented,index,az,el):
    mesh=oriented[index]
    fig=plt.figure(figsize=(22,6.4))
    grid=fig.add_gridspec(1,3,left=.055,right=.935,bottom=.15,top=.82,
                         width_ratios=[1,1,1.25],wspace=.34)
    rings=[mesh[np.flatnonzero(el==e)[0]] for e in [0,45]]
    horizontal=np.vstack(rings)[:,:2]
    low,high=horizontal.min(axis=0),horizontal.max(axis=0)
    pad=.10*(high-low)
    for i,ring in enumerate(rings):
        ax=fig.add_subplot(grid[i])
        closed=np.vstack([ring,ring[0]])
        ax.plot(closed[:,0],closed[:,1],color="#2878B5",lw=3)
        ax.scatter(ring[::3,0],ring[::3,1],color="#2878B5",s=33,zorder=3)
        ax.set(xlabel="MDS 1",ylabel="MDS 2",xlim=(low[0]-pad[0],high[0]+pad[0]),
               ylim=(low[1]-pad[1],high[1]+pad[1]))
        ax.set_aspect("equal",adjustable="box")
        style.style_axis(ax)
    ax=fig.add_subplot(grid[2],projection="3d")
    colored=full_sphere(ax,mesh,az,el)
    cax=fig.add_axes([.955,.26,.011,.43])
    cb=fig.colorbar(colored,cax=cax,ticks=[0,90,180,270,360])
    cb.set_label("Azimuth (deg)",labelpad=8)
    cb.outline.set_visible(False)
    for i,title in enumerate(["0 deg elevation","45 deg elevation","Full heading sphere"]):
        slot=grid[i].get_position(fig)
        fig.text((slot.x0+slot.x1)/2,.865,title,ha="center",fontsize=16)
        fig.text(slot.x0-.018,.94,chr(65+i),fontsize=18)
    save(fig,STEM)
    fig=plt.figure(figsize=(9,8))
    ax=fig.add_axes([.03,.06,.78,.86],projection="3d")
    colored=full_sphere(ax,mesh,az,el)
    cb=fig.colorbar(colored,cax=fig.add_axes([.88,.25,.025,.5]),ticks=[0,90,180,270,360])
    cb.set_label("Azimuth (deg)")
    cb.outline.set_visible(False)
    save(fig,STEM+"_sphere_only")


def main():
    style.setup_style()
    OUT.mkdir(parents=True,exist_ok=True)
    features,index,az,el,stim_az,stim_el,original,stats=interpolate_fields()
    distances,coordinates,oriented,basis,error=fit_joint(features,index,az,el)
    stats["mds3d_relative_pairwise_distance_error"]=error
    np.savez_compressed(OUT/f"{STEM}_source.npz",interpolated_flow_features=features,
                        original_flow_features=original,euclidean_rdm=distances,
                        coordinates=coordinates,displayed_3d_coordinates=oriented,
                        display_basis=basis,mesh_to_unique_heading_index=index,
                        azimuth_deg=stim_az,elevation_deg=stim_el,
                        mesh_azimuth_deg=az,mesh_elevation_deg=el,source_file=str(SOURCE))
    plot(oriented,index,az,el)
    (OUT/f"{STEM}_diagnostics.json").write_text(json.dumps(stats,indent=2)+"\n")
    (OUT/f"{STEM}_README.md").write_text(
        "# Euclidean MDS of the full interpolated optic-flow heading sphere\n\n"
        "The original full-grid raw flow cache contains 24 azimuths, five elevations "
        "(-90,-45,0,45,90), and 450 fx/fy features. Each component is interpolated "
        "periodically in azimuth with a cubic spline and across elevation with a "
        "not-a-knot cubic spline, to 5-degree spacing in both coordinates. All original "
        "sampled fields are preserved. Neither flow magnitude nor any feature is normalized.\n\n"
        "The two poles enter the fit once each; pole azimuth is undefined (NaN). The full "
        "distance matrix comprises 2,522 unique headings, including both poles and all "
        "nonpole azimuth/elevation combinations. One classical 3D Euclidean MDS is fitted "
        "jointly. The zero- and 45-degree slices and full surface use these same coordinates "
        "and one orthonormal display basis. The basis aligns with zero-elevation lateral "
        "and fore-aft contrasts and upward elevation. No per-ring refit, recentering, or "
        "axis normalization is applied. The full 3D plot has equal distance units along "
        "all axes and an orthographic oblique view. Azimuth colors cycle continuously; "
        "the poles are grey. Surface lines and points describe the manifold, not a "
        "background grid. Left-panel points are every third interpolated azimuth (15 deg); "
        "the lines include all 5-degree samples.\n\n"
        "Interpolation acts on the original high-dimensional flow fields BEFORE distances "
        "and MDS, never on fitted MDS coordinates. Interpolated fields are estimates, not "
        "additional observations. Diagnostics compare them with the independently fitted "
        "linear mapping from physical heading vectors to the original analytic flow fields; "
        "that mapping is only a validation reference, not the displayed interpolation. "
        "Interpolation and embedding errors are reported in the JSON. The NPZ includes "
        "all interpolated fields, heading labels, Euclidean RDM, joint coordinates, "
        "display basis, and surface mesh indices. Previous two-elevation fits are retained. "
        "Combined and sphere-only versions are saved as PNG/PDF/SVG.\n")
    print(json.dumps(stats,indent=2),flush=True)
    print("Saved:",OUT/STEM,flush=True)


if __name__=="__main__":
    main()
