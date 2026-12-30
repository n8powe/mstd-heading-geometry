#!/usr/bin/env python3
"""Recompose cached toy results with a compact manifold and allocation panels."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

import simple_model_additional_diagnostics_20260917 as toy
import figure6_fullspace_rdms_with_geometry_allocation_20260919 as geometry


PUB=toy.OUTDIR
OUT=geometry.OUT/"toy_model_compact_manifold_geometry_allocation_20261016"
STEM="toy_model_nnmf_1d_and_2d_ellipsoid_compact_manifold_with_geometry_allocation"


def draw_positive_manifold(ax):
    """A positive-orthant schematic with three explicit axes and an Nth-axis cue."""
    angle=np.deg2rad(30)
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    theta=np.linspace(0,2*np.pi,361)
    center=np.array([2.4,2.1])
    ring=np.column_stack([1.25*np.cos(theta),.60*np.sin(theta)])@rotation.T+center
    axis_angles=np.deg2rad([0,38,90,-5,-13,-22])
    projection=np.vstack([np.cos(axis_angles),np.sin(axis_angles)])
    # Positive feature coordinates whose common display projection gives this ring.
    features=np.full((len(ring),6),.03)
    residual=ring-features@projection.T
    features[:,[2,5]]+=np.linalg.solve(projection[:,[2,5]],residual.T).T
    if np.min(features)<=0:
        raise ValueError("Schematic leaves the positive orthant")
    np.testing.assert_allclose(features@projection.T,ring)
    axes=[(0,3.65,r"$x_1$",(5,-6)),(1,1.45,r"$x_2$",(5,3)),
          (2,3.2,r"$x_3$",(-5,5)),(5,2.75,r"$x_N$",(5,-2))]
    for index,length,label,offset in axes:
        endpoint=length*projection[:,index]
        ax.annotate("",xy=endpoint,xytext=(0,0),
                    arrowprops=dict(arrowstyle="-|>",lw=2.3,
                                    color=".45" if index==5 else ".18",mutation_scale=14))
        ax.annotate(label,xy=endpoint,xytext=offset,textcoords="offset points",
                    fontsize=12.5,color=".35" if index==5 else ".15",
                    ha="left",va="bottom" if index in (1,2) else "top")
    ax.text(1.65,-.37,r"$\cdots$",rotation=-11,fontsize=18,
            ha="center",va="center",color=".35")
    ax.plot(*ring.T,color="#345D79",lw=3.3,zorder=3)
    major=np.array([[-1.25,0],[1.25,0]])@rotation.T+center
    minor=np.array([[0,-.60],[0,.60]])@rotation.T+center
    ax.plot(*major.T,color="#BA641A",lw=2.0,ls=":",zorder=4)
    ax.plot(*minor.T,color="#2878B5",lw=2.0,ls="--",zorder=4)
    ax.annotate("Major axis",xy=center+.70*rotation[:,0],xytext=(3.05,1.10),
                fontsize=11.5,color="#A65515",ha="center",va="top",
                arrowprops=dict(arrowstyle="-",lw=1.25,color="#A65515",shrinkA=3,shrinkB=4))
    ax.annotate("Minor axis",xy=center+.43*rotation[:,1],xytext=(1.55,3.25),
                fontsize=11.5,color="#2878B5",ha="center",va="bottom",
                arrowprops=dict(arrowstyle="-",lw=1.25,color="#2878B5",shrinkA=3,shrinkB=4))
    ax.set(xlim=(-.25,4.15),ylim=(-1.40,3.75))
    ax.set_aspect("equal",adjustable="box")
    ax.set_axis_off()
    np.savez_compressed(OUT/"compact_manifold_schematic_source.npz",ring_projected_xy=ring,
                        ring_positive_features_6d=features,feature_axes_projection=projection,
                        displayed_feature_axis_indices=np.array([0,1,2,5]),
                        major_axis_xy=major,minor_axis_xy=minor,rotation_matrix=rotation,center_xy=center,
                        role="conceptual illustration, not measured population activity")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    sources=[PUB/f"toy_model_1d_{variant}_14stable__nmf_fro.npz"
             for variant in ("circle_ordered","ellipse_uniform_angle","ellipse_high_aspect")]
    sources += [PUB/f"{name}__nmf_fro.npz" for name in (
        "ellipsoid_2d_pref","ellipsoid_2d_azimuth_rdms","ellipsoid_2d_pooled_response")]
    sources += [PUB/f"ellipsoid_2d_slice_fi__nmf_fro__el{e}.npz" for e in (-45,0,45)]
    cache=geometry.OUT/"figure6_fine_optic_flow_centroid_distance_step5.npz"
    for path in sources+[cache]:
        if not path.exists():
            raise FileNotFoundError(f"Required cached data missing; will not retrain: {path}")
    shutil.copyfile(cache,OUT/cache.name)

    captured=[]
    original_save=toy.savefig
    try:
        toy.savefig=lambda fig,path:captured.append(fig)
        toy.make_combined_1d_2d_toy_model_figure(
            include_input_schematic=False,output_stem=str(OUT/STEM))
    finally:
        toy.savefig=original_save
    if len(captured)!=1:
        raise ValueError("Expected exactly one cached toy-results figure")
    fig=captured[0]
    toy_axes=list(fig.axes)
    if len(toy_axes)!=20:
        raise ValueError("Expected four rows of five cached toy-result panels")
    for ax in toy_axes:
        for text in list(ax.texts):
            if text.get_text() in [chr(i) for i in range(ord("F"),ord("Y")+1)]:
                text.remove()
    old_height=fig.get_size_inches()[1]
    new_height=15.2
    extra_height=new_height-old_height
    fig.set_size_inches(17.2,new_height,forward=True)
    # Preserve the top four rows' physical sizes; reserve the added height below.
    for ax in list(fig.axes):
        box=ax.get_position(original=True)
        ax.set_position([box.x0,(box.y0*old_height+extra_height)/new_height,
                         box.width,box.height*old_height/new_height])
    bottom=fig.add_gridspec(1,4,left=.075,right=.985,bottom=.055,top=.235,
                           width_ratios=[.80,1,1,1.28],wspace=.46)
    schematic=fig.add_subplot(bottom[0,0])
    draw_positive_manifold(schematic)
    map_axes=[fig.add_subplot(bottom[0,1]),fig.add_subplot(bottom[0,2])]
    previous_out=geometry.OUT
    try:
        geometry.OUT=OUT
        before_maps=set(fig.axes)
        geometry.plot_fine_distance_map(fig,map_axes[0],"AA")
        geometry.plot_mstd_density_map(fig,map_axes[1],"AB")
        map_colorbars=[a for a in fig.axes if a not in before_maps]
        before_scatter=set(fig.axes)
        stats=geometry.plot_headingwise_allocation_with_macaque_model_broken(fig,bottom[0,3],"AC")
        scatter_axes=[a for a in fig.axes if a not in before_scatter]
    finally:
        geometry.OUT=previous_out
    map_axes[0].set_title("Optic-flow\ncentroid distance",fontsize=12.5,pad=10)
    map_axes[1].set_title("MSTd preferred-direction\ndensity",fontsize=12.5,pad=10)
    scatter_axes[0].set_title("Preferred density\nby geometry",fontsize=12.5,pad=10)
    for ax in map_axes:
        ax.tick_params(labelsize=10.5)
        ax.xaxis.label.set_size(11.5)
        ax.yaxis.label.set_size(11.5)
    for ax in scatter_axes:
        ax.tick_params(labelsize=10.5)
        ax.xaxis.label.set_size(11.5)
        ax.yaxis.label.set_size(11.5)
    for cax in map_colorbars:
        cax.remove()
    for ax in map_axes:
        image=ax.collections[0]
        low,high=image.get_clim()
        cax=inset_axes(ax,width="4.5%",height="88%",loc="center left",
                       bbox_to_anchor=(1.035,0,1,1),bbox_transform=ax.transAxes,borderpad=0)
        bar=fig.colorbar(image,cax=cax,orientation="vertical",ticks=[low,high])
        bar.ax.set_yticklabels(["0" if value==0 else f"{value:.1f}" for value in (low,high)])
        bar.outline.set_visible(False)
        bar.ax.tick_params(labelsize=9.5,width=1.2,length=4,pad=3)
    fig.canvas.draw()
    bottom_label_y=max(a.get_position().y1 for a in map_axes+[scatter_axes[0]])+.030
    for row,label in enumerate("FGHI"):
        top=max(ax.get_position().y1 for ax in toy_axes[row*5:(row+1)*5])
        fig.text(.018,top+.015,label,fontsize=17,fontweight="normal",va="top",ha="left")
    for label,ax in zip("JKLM",[schematic]+map_axes+[scatter_axes[0]]):
        fig.text(ax.get_position().x0-.025,bottom_label_y,label,fontsize=17,
                 fontweight="normal",va="top",ha="left")
    original_save(fig,OUT/STEM)
    pd.DataFrame([stats]).to_csv(OUT/f"{STEM}_allocation_statistics.csv",index=False)
    density_source=PUB/"optic_flow_3d_centroid_mstd_density_relationship.npz"
    sources.extend([cache,density_source,
                    PUB/"geometry_revision/panel_data/fig7_v2_panels_i_k.csv",
                    PUB/"geometry_revision/stats/module_b_preferred_density_stats.csv"])
    with np.load(density_source) as z:
        density=z["mstd_density_relative_to_spherical_mean"]
    fine=dict(np.load(cache))
    np.savez_compressed(OUT/f"{STEM}_geometry_source.npz",
                        mstd_density_relative_to_spherical_mean=density,
                        fine_centroid_azimuth_deg=fine["azimuth_deg"],
                        fine_centroid_elevation_deg=fine["elevation_deg"],
                        fine_centroid_distance=fine["distance_from_full_manifold_centroid"])
    manifest=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources]
    (OUT/"source_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (OUT/"README.md").write_text(
        "# Compact toy-model and geometry/allocation figure\n\n"
        f"[Figure]({STEM}.png); PDF and SVG use the same stem.\n\n"
        "The four toy-result rows are regenerated using the existing plotting function and cached data, "
        "including its existing 14-stable-run selection for the 1D conditions. No model is trained or filtered anew. "
        "Those rows retain their original physical panel sizes. One letter labels each toy-result row: "
        "F (circle), G (ellipse), H (higher-aspect ellipse), and I (2D ellipsoid). "
        "The four bottom panels are individually labeled J (schematic), K (flow centroid map), "
        "L (MSTd density map), and M (allocation comparison).\n\n"
        "Panel J is a compact, tilted conceptual elliptical ring in an illustrative projected feature space. "
        "Three prominent coordinate arrows are labeled x_1, x_2 and x_3; an ellipsis and x_N arrow "
        "indicate the unshown dimensions. This follows the sparse labeled state-space schematic convention "
        "in Gao et al., Fig. 1 (https://ganguli-gang.stanford.edu/pdf/17.theory.measurement.pdf), "
        "without reproducing the original figure. "
        "The saved six-dimensional feature coordinates are strictly positive and reproduce the displayed "
        "ring through the saved common projection. Major and minor axes are labeled; no sampled or "
        "preferred-direction points are shown. This schematic is not a measured embedding or an analysis normalization.\n\n"
        "Panels K-M reuse the panels of figure6_geometry_allocation_split_headingwise_broken_macaque_model: "
        "fine-grid optic-flow centroid distance, MSTd preferred-direction density, and the heading-wise "
        "MSTd/macaque-model allocation comparison with a broken y-axis. Their numerical inputs and "
        "statistical methods are unchanged. The MSTd p value is from the existing rotation-null analysis; "
        "the macaque-model p value is the existing ordinary Spearman test. No new significance claim is made. "
        "The two heatmap colorbars are vertical and positioned outside their respective right edges.\n\n"
        "See the summary, allocation-statistics and headingwise-data CSVs, geometry/schematic NPZs, "
        "and source_manifest.json for provenance. Previous figures and scripts are untouched.\n")
    print("Saved:",OUT/STEM,flush=True)


if __name__=="__main__":
    main()
