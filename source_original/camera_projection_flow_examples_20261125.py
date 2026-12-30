#!/usr/bin/env python3
"""Audit actual pinhole aperture and display the three camera implementations.

Raw model input tensors are saved unchanged. The second figure converts their
vectors to longitude/latitude velocities for a common display, not model input.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
import train_uniform_l2_spherical_nmf_20261125 as models
import spherical_fov_flow_geometry as spherical

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'camera_projection_flow_examples_20261125'
ANGLES=[45.,90.,135.]

def fields(method,pipe):
    i,j=np.meshgrid(np.arange(15.),np.arange(15.))
    if method=='legacy_pinhole':
        f=16.;c=7.5
        flow=np.array([pipe['generate_optic_flow'](pipe['az_el_to_vector'](a,0,4),[0,0,0],
             grid_size=(15,15),focal_length=16,depth_planes=models.DEPTH,add_noise=False) for a in ANGLES])
    elif method=='pinhole90':
        f=7.5;c=7.
        cam=models.Camera('pinhole90',pipe);flow=np.array([cam(a,0) for a in ANGLES])
    else:
        cam=models.Camera('spherical90',pipe);flow=np.array([cam(a,0) for a in ANGLES])
        lam,phi=cam.lam,cam.phi
        angular=np.stack([flow[...,0]/np.cos(phi),-flow[...,1]],axis=-1)
        boundary=np.deg2rad(np.array([[-45,-45],[45,-45],[45,45],[-45,45],[-45,-45]]))
        return flow,lam,phi,angular,boundary
    x=(i-c)/f;y=(j-c)/f
    # Rays in [forward,right,up]. Pinhole generator returns derivatives of
    # normalized image coordinates, so q_dot=[0,u,-v].
    q=np.stack([np.ones_like(x),x,-y],axis=-1);norm=np.linalg.norm(q,axis=-1)
    rays=q/norm[...,None]
    lam=np.arctan2(rays[...,1],rays[...,0]);phi=np.arcsin(rays[...,2])
    elam,ephi=spherical.tangent_basis(lam,phi)
    qdot=np.stack([np.zeros_like(flow[...,0]),flow[...,0],-flow[...,1]],axis=-1)
    dr=(qdot-rays[None]*np.sum(qdot*rays[None],axis=-1)[...,None])/norm[None,...,None]
    angular=np.stack([np.sum(dr*elam,axis=-1)/np.cos(phi),np.sum(dr*ephi,axis=-1)],axis=-1)
    edge=np.linspace(-.5,14.5,81)
    bx=np.r_[edge,np.full(81,14.5),edge[::-1],np.full(81,-.5),-.5]
    by=np.r_[np.full(81,-.5),edge,np.full(81,14.5),edge[::-1],-.5]
    qx=(bx-c)/f;qy=-(by-c)/f
    boundary=np.stack([np.arctan(qx),np.arctan2(qy,np.sqrt(1+qx*qx))],axis=-1)
    # Check the conversion against an independent infinitesimal ray update.
    step=1e-7
    nx=x[None]+step*flow[...,0];ny=y[None]+step*flow[...,1]
    next_lam=np.arctan(nx);next_phi=np.arctan2(-ny,np.sqrt(1+nx*nx))
    np.testing.assert_allclose((next_lam-lam)/step,angular[...,0],atol=2e-7,rtol=2e-6)
    np.testing.assert_allclose((next_phi-phi)/step,angular[...,1],atol=2e-7,rtol=2e-6)
    return flow,lam,phi,angular,boundary

def export(fig,stem):
    for ext in ['pdf','svg','png']:
        FigureCanvasAgg(fig);fig.savefig(OUT/f'{stem}.{ext}',dpi=160,bbox_inches='tight',pad_inches=.25)
    fig.savefig(OUT/f'{stem}_preview.png',dpi=60,bbox_inches='tight',pad_inches=.2)
    plt.close(fig)

def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','DejaVu Sans'],
        'font.size':19,'axes.titlesize':24,'axes.labelsize':20,'xtick.labelsize':16,'ytick.labelsize':16,
        'axes.titleweight':'normal','axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':1.8,'lines.linewidth':2.5,'svg.fonttype':'none','pdf.fonttype':42})
    pipe=models.load_pipeline()
    methods=[('legacy_pinhole','Legacy pinhole\n47.22° sampled span; 50.19° edges'),
             ('pinhole90','Corrected pinhole\n90° at pixel boundaries'),
             ('spherical90','Spherical / equirectangular\n90° at cell boundaries')]
    all_data={};stats=[]
    for key,label in methods:
        flow,lam,phi,angular,boundary=fields(key,pipe)
        all_data[key]=(flow,lam,phi,angular,boundary)
        np.savez_compressed(OUT/f'flow_fields_{key}_az45_90_135_el0.npz',azimuth_deg=ANGLES,
            elevation_deg=0.,translation_magnitude=4.,rotation=np.zeros(3),depths=models.DEPTH,
            flow_model_input_uv=flow,image_v_positive_down=True,
            ray_longitude_rad=lam,ray_latitude_rad=phi,
            angular_velocity_longitude_latitude_rad=angular,boundary_longitude_latitude_rad=boundary)
        for n,a in enumerate(ANGLES):
            stats.append(dict(method=key,azimuth=a,mean_native_magnitude=np.linalg.norm(flow[n],axis=-1).mean(),
                max_native_magnitude=np.linalg.norm(flow[n],axis=-1).max(),
                mean_spherical_tangent_speed_deg=np.rad2deg(np.sqrt((angular[n,...,0]*np.cos(phi))**2+angular[n,...,1]**2)).mean()))
    # Actual MT input component values: do not normalize individual arrows or panels.
    fig,axes=plt.subplots(3,3,figsize=(22,21))
    fig.subplots_adjust(left=.18,right=.98,bottom=.10,top=.94,wspace=.30,hspace=.30)
    # Uniform stride: adding index 7 to 0,2,...14 creates artificial 6,7,8 bands.
    use=np.arange(0,15,2);ii,jj=np.meshgrid(use,use)
    for row,(key,label) in enumerate(methods):
        flow,lam,phi,angular,boundary=all_data[key]
        # Spherical generator stores latitude south-to-north. Reverse its rows
        # for this image-row display only; preserve saved model-input tensors.
        display_flow=flow[:,::-1] if key=='spherical90' else flow
        for col,a in enumerate(ANGLES):
            ax=axes[row,col];u=display_flow[col,jj,ii,0];v=-display_flow[col,jj,ii,1]
            q=ax.quiver(ii,14-jj,u,v,angles='xy',scale_units='xy',scale=.55,color='#24567a',
                width=.006,headwidth=3.4,headlength=4.4,pivot='tail')
            ax.scatter(ii,14-jj,s=5,color='#657580',alpha=.35,zorder=0)
            ax.set(xlim=(-1,15),ylim=(-1,15),aspect='equal',xticks=[0,7,14],yticks=[0,7,14])
            ax.set_xticklabels(['0','7','14']);ax.set_yticklabels(['14','7','0'])
            if row==0:ax.set_title(f'Heading azimuth {a:g}°',pad=20)
            if row==2:ax.set_xlabel('Image column')
            if col==0:
                ax.set_ylabel('Image row (up on page)',labelpad=10)
                ax.text(-.48,.5,label,transform=ax.transAxes,ha='center',va='center',rotation=90,fontsize=22)
            ax.text(-.12,1.04,chr(97+row*3+col),transform=ax.transAxes,fontsize=25)
            if row==2 and col==2:ax.quiverkey(q,.60,-.17,.5,'0.5 native units',labelpos='E',coordinates='axes',fontproperties={'size':16})
    fig.text(.5,.035,'Actual model inputs • same numerical arrow scale in every panel • v negated for an upward display\nNative component units differ between pinhole and spherical representations.',ha='center',fontsize=19)
    export(fig,'flow_fields_native_components')
    # Same retinal angular coordinates and the same angular-velocity arrow scale.
    fig,axes=plt.subplots(3,3,figsize=(23,22))
    fig.subplots_adjust(left=.18,right=.98,bottom=.10,top=.94,wspace=.30,hspace=.30)
    for row,(key,label) in enumerate(methods):
        flow,lam,phi,angular,boundary=all_data[key]
        for col,a in enumerate(ANGLES):
            ax=axes[row,col];bd=np.rad2deg(boundary)
            ax.fill(bd[:,0],bd[:,1],color='#f2f4f6',zorder=0);ax.plot(bd[:,0],bd[:,1],color='#5d6770',lw=2)
            q=ax.quiver(np.rad2deg(lam[jj,ii]),np.rad2deg(phi[jj,ii]),
                np.rad2deg(angular[col,jj,ii,0]),np.rad2deg(angular[col,jj,ii,1]),
                angles='xy',scale_units='xy',scale=6.,color='#24567a',width=.005,
                headwidth=3.5,headlength=4.4,pivot='tail')
            ax.scatter(np.rad2deg(lam[jj,ii]),np.rad2deg(phi[jj,ii]),s=5,color='#657580',alpha=.35,zorder=0)
            foe=90-a
            # Positive physical right gives a rightward FOE: manuscript az45.
            ax.plot(foe,0,'+',color='#222222',ms=13,mew=2.5)
            ax.annotate('FOE',(foe,0),xytext=(-9 if foe>0 else 9,11),textcoords='offset points',
                ha='right' if foe>0 else 'left',fontsize=15)
            ax.set(xlim=(-52,52),ylim=(-52,52),aspect='equal',xticks=[-45,0,45],yticks=[-45,0,45])
            if row==0:ax.set_title(f'Heading azimuth {a:g}°',pad=20)
            if row==2:ax.set_xlabel('Retinal longitude (deg)')
            if col==0:
                ax.set_ylabel('Retinal latitude (deg)')
                ax.text(-.48,.5,label,transform=ax.transAxes,ha='center',va='center',rotation=90,fontsize=22)
            ax.text(-.12,1.04,chr(97+row*3+col),transform=ax.transAxes,fontsize=25)
            if row==2 and col==2:ax.quiverkey(q,.58,-.18,30,'30° / time unit',labelpos='E',coordinates='axes',fontproperties={'size':16})
    fig.text(.5,.035,'Same angular axes and angular-velocity arrow scale in every panel • grey boundary = camera coverage\n+ marks the focus of expansion, including when it lies outside the legacy field.',ha='center',fontsize=19)
    export(fig,'flow_fields_common_angular_coordinates')
    pd.DataFrame(stats).to_csv(OUT/'flow_summary.csv',index=False)
    rows=[]
    for key,f,c in [('legacy_pinhole',16.,7.5),('pinhole90',7.5,7.)]:
        centers=np.rad2deg(np.arctan((np.array([0.,14.])-c)/f))
        edges=np.rad2deg(np.arctan((np.array([-.5,14.5])-c)/f))
        rows.append(dict(camera=key,focal_pixels=f,principal_point=c,
            leftmost_center_deg=centers[0],rightmost_center_deg=centers[1],center_span_deg=np.diff(centers)[0],
            left_boundary_deg=edges[0],right_boundary_deg=edges[1],boundary_span_deg=np.diff(edges)[0]))
    rows.append(dict(camera='spherical90',focal_pixels=np.nan,principal_point=np.nan,
        leftmost_center_deg=-42,rightmost_center_deg=42,center_span_deg=84,
        left_boundary_deg=-45,right_boundary_deg=45,boundary_span_deg=90))
    pd.DataFrame(rows).to_csv(OUT/'camera_field_of_view.csv',index=False)
    (OUT/'CAPTIONS.txt').write_text('Example optic-flow fields at manuscript azimuth45,90,135 degrees, elevation0, translation magnitude4, zero rotation and no added noise. All methods use the same five numerical depth values2,4,8,16,32. Pinhole depth is axial; spherical depth is radial. Rows show the original f16/c7.5 pinhole, corrected f7.5/c7 pinhole, and90-degree spherical/equirectangular generator. The native-component figure displays the actual MT inputs with one numerical vector scale and upward plotting convention(v negated). Spherical rows are reversed for image-row display only, because the generator stores latitude south-to-north. These native units are not identical physical coordinates across camera models. The angular-coordinate figure converts the saved inputs into retinal longitude/latitude velocities, using one common angular display scale. It changes only the display, not any trained-model inputs. Camera coverage is outlined; plus signs mark the expected focus of expansion. Uniformly strided grid samples at pixel0,2,...14 are shown; NPZ files contain all225 original vectors. Tiny dots mark vector anchors.\n')
    source=[Path(__file__),ROOT/'common_run_scripts/mst_pipeline_beyeler_norm.py',Path(models.__file__)]
    pd.DataFrame([dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in source]).to_csv(OUT/'source_manifest.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=='__main__':main()
