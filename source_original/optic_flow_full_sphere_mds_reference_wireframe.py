#!/usr/bin/env python3
"""Render the fitted flow sphere as the user's reference-style colored wireframe."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import numpy as np

import optic_flow_interpolated_full_sphere_euclidean_mds as original


OUT=original.OUT
PARENT=original.STEM
STEM=PARENT+"_reference_wireframe_matched_view_compact_elev20_rings_only"


def save(fig,stem):
    fig.canvas.draw()
    extra=list(fig.texts)+[label for ax in fig.axes if hasattr(ax,"zaxis")
                          for label in [ax.xaxis.label,ax.yaxis.label,ax.zaxis.label]]
    for ext in ["png","pdf","svg"]:
        fig.savefig(OUT/f"{stem}.{ext}",dpi=300 if ext=="png" else None,
                    bbox_inches="tight",bbox_extra_artists=extra,pad_inches=.16)
    plt.close(fig)


def wireframe(ax,mesh,az,el):
    cmap=plt.get_cmap("hsv")
    norm=Normalize(0,360)
    closed=np.concatenate([mesh,mesh[:,:1]],axis=1)
    for i,e in enumerate(el):
        if e%15==0 and abs(e)<90:
            ax.plot(*closed[i].T,color="0.5",alpha=.4,lw=.8)
    for e,ls in [(0,"-"),(45,"--")]:
        i=np.flatnonzero(el==e)[0]
        ax.plot(*closed[i].T,color="0.25",lw=1.7,ls=ls,alpha=.85)
    ei=np.flatnonzero((el%15==0)&(abs(el)<90))
    ai=np.flatnonzero(az%15==0)
    points=mesh[ei[:,None],ai[None,:]].reshape(-1,3)
    ax.scatter(*points.T,c=np.tile(az[ai],len(ei)),cmap=cmap,norm=norm,s=25,
               depthshade=False,edgecolors="none",alpha=1)
    ax.scatter(*np.array([mesh[0,0],mesh[-1,0]]).T,color="0.35",s=28,depthshade=False)
    all_points=mesh.reshape(-1,3)
    span=np.ptp(all_points,axis=0)
    center=(all_points.max(axis=0)+all_points.min(axis=0))/2
    for setlim,c,s in zip([ax.set_xlim,ax.set_ylim,ax.set_zlim],center,span):
        setlim(c-.57*s,c+.57*s)
    # A single orthogonal axis permutation puts the long axes in the horizontal plane.
    ax.set_box_aspect(span,zoom=1.0)
    ax.set_proj_type("persp",focal_length=1.)
    ax.view_init(elev=20,azim=-60)
    ax.set(xlabel="MDS 1",ylabel="MDS 2",zlabel="MDS 3")
    ax.set_xticks([-10,0,10])
    ax.set_yticks([-10,0,10])
    ax.set_zticks([-4,0,4])
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.pane.set_facecolor((.97,.97,.97,1))
        axis.pane.set_edgecolor((.9,.9,.9,1))
        axis.line.set_linewidth(1.3)
        axis._axinfo["grid"].update(color=(.84,.84,.84,1),linewidth=.65)
        axis.labelpad=7
    ax.tick_params(labelsize=11,pad=2)
    ax.grid(True)
    return ScalarMappable(norm=norm,cmap=cmap)


def colorbar(fig,artist,rect):
    cb=fig.colorbar(artist,cax=fig.add_axes(rect),orientation="horizontal",
                    ticks=[0,90,180,270,360])
    cb.set_label("Azimuth (deg)",labelpad=5)
    cb.outline.set_visible(False)
    cb.ax.tick_params(width=1.4,length=5,labelsize=12)


def legend(ax):
    ax.legend(handles=[Line2D([],[],color="0.25",lw=1.7,ls=ls,label=f"{e} deg elevation")
                       for e,ls in [(0,"-"),(45,"--")]],
              loc="upper center",bbox_to_anchor=(.5,.94),ncol=2,frameon=False,
              fontsize=11,handlelength=2.2,columnspacing=1.3)


def main():
    original.style.setup_style()
    source=OUT/f"{PARENT}_source.npz"
    with np.load(source) as z:
        previous=z["displayed_3d_coordinates"]
        index=z["mesh_to_unique_heading_index"]
        az=z["mesh_azimuth_deg"]
        el=z["mesh_elevation_deg"]
    permutation=np.array([2,0,1])
    coordinates=previous[:,permutation]
    np.testing.assert_allclose(np.linalg.norm(coordinates,axis=1),np.linalg.norm(previous,axis=1))
    mesh=coordinates[index]
    fig=plt.figure(figsize=(14.8,7.4))
    rings=[mesh[np.flatnonzero(el==e)[0]] for e in [0,45]]
    horizontal=np.vstack(rings)[:,[1,2]]
    low,high=horizontal.min(axis=0),horizontal.max(axis=0)
    pad=.1*(high-low)
    for i,(ring,e) in enumerate(zip(rings,[0,45])):
        ax=fig.add_axes([.075,.57 if i==0 else .16,.32,.27])
        closed=np.vstack([ring,ring[0]])
        ax.plot(closed[:,1],closed[:,2],color="#2878B5",lw=3)
        ax.scatter(ring[::3,1],ring[::3,2],color="#2878B5",s=35,zorder=3)
        ax.set(xlabel="MDS 2",ylabel="MDS 3",
               xlim=(low[0]-pad[0],high[0]+pad[0]),ylim=(low[1]-pad[1],high[1]+pad[1]))
        ax.set_aspect("equal",adjustable="box")
        original.style.style_axis(ax)
        title_y=.90 if i==0 else .46
        fig.text(.235,title_y,f"{e} deg elevation",ha="center",fontsize=16)
        fig.text(.025,title_y+.06,chr(65+i),fontsize=18)
    ax=fig.add_axes([.35,.16,.64,.77],projection="3d")
    artist=wireframe(ax,mesh,az,el)
    legend(ax)
    fig.canvas.draw()
    position=ax.get_position()
    fig.text((position.x0+position.x1)/2,.90,"Full heading sphere",ha="center",fontsize=16)
    fig.text(position.x0-.02,.96,"C",fontsize=18)
    colorbar(fig,artist,[position.x0+.025,.11,position.width-.05,.022])
    save(fig,STEM)
    fig=plt.figure(figsize=(10,8.8))
    ax=fig.add_axes([.035,.15,.92,.78],projection="3d")
    artist=wireframe(ax,mesh,az,el)
    legend(ax)
    colorbar(fig,artist,[.17,.075,.66,.025])
    save(fig,STEM+"_sphere_only")
    np.savez_compressed(OUT/f"{STEM}_display_source.npz",coordinates=coordinates,
                        axis_permutation=permutation,mesh_to_unique_heading_index=index,
                        mesh_azimuth_deg=az,mesh_elevation_deg=el,parent_source=str(source))
    (OUT/f"{STEM}_rendering.json").write_text(json.dumps(dict(
        reference_image=str(original.style.ROOT/"s-blob-v1-IMAGE-2OF6B0RTTK8.png"),
        parent_source=str(source),new_fit=False,axis_permutation=[2,0,1],
        axis_rescaling=False,filled_surface=False,point_display_step_deg=15,
        meridian_lines=False,azimuth_rings=True,
        curve_vertex_step_deg=5,color_map="hsv",view_elevation_deg=20,view_azimuth_deg=-60,
        camera_projection="perspective, focal_length=1",pole_points="one grey point per pole; azimuth undefined",
        horizontal_slices="MDS 2 versus MDS 3 after the shared axis permutation",
        metric="Euclidean on original interpolated raw fx/fy fields"),indent=2)+"\n")
    print("Saved reference-style wireframe figures:",OUT/STEM,flush=True)


if __name__=="__main__":
    main()
