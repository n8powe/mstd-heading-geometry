"""Seven discussion figures; camera now, matched diagnostics after completion."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-xuexin-summary')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,time,shutil
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from threadpoolctl import threadpool_limits
import combined_geometry_prior_diagnostics_20261126 as study
import camera_projection_flow_examples_20261125 as cameras
from stimulus_space_2d_flow_mt_model_real_mstd import load_real_mstd

ROOT=study.ROOT;PARENT=study.OUT;OUT=PARENT/'06_summary_for_Xuexin'
SCHEMES=['none','features_l2','divisive_global','divisive_local']
COLORS={'none':'#7570b3','features_l2':'#1b9e77','divisive_global':'#d95f02','divisive_local':'#b94b82'}

def setup():
    for p in [OUT,OUT/'figures',OUT/'source_data',OUT/'review']:p.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Helvetica','font.size':17,'axes.titlesize':19,'axes.titleweight':'normal',
        'axes.labelsize':18,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.8,
        'xtick.labelsize':15,'ytick.labelsize':15,'lines.linewidth':3,'svg.fonttype':'none','pdf.fonttype':42})
    (OUT/'FIGURE_PLAN.txt').write_text(
        '01normalization: matched-prior baseline comparison across all9schemes.\n'
        '02normalization/activity: nonpole elevation-collapsed mean activity; unfiltered/6MADfiltered MSTd; equal-unit-mean sensitivity.\n'
        '03depth: raw high-dimensional optic-flow centroid radius and local stretch for baseline/near-center/near-rim.\n'
        '04depth: width interactions across matched priors and4representative normalization schemes.\n'
        '05speed: width interactions across matched priors and the same4schemes.\n'
        '06speed: forward/backward FI interactions, independent-Poisson assumption.\n'
        '07camera: old versus corrected pinhole and spherical90; azimuth45/90/135; common retinal coordinates and arrow scale.\n'
        'All9schemes are retained in01and in the full diagnostics; four schemes in detailed panels are declared before interaction results finish.\n'
        'Camera exports independently; other summary exports wait for the complete matched analysis.\n')

def save(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=160,bbox_inches='tight',pad_inches=.15)
    fig.savefig(OUT/'review'/f'{name}.png',dpi=45,bbox_inches='tight');plt.close(fig)

def label(ax,letter,x=-.13,y=1.06):ax.text(x,y,letter,transform=ax.transAxes,fontsize=23,fontweight='normal',va='bottom')

def camera_figure():
    pipe=cameras.models.load_pipeline();methods=['legacy_pinhole','pinhole90','spherical90']
    titles=['Legacy pinhole','Corrected 90° pinhole','Spherical 90°']
    fig,axes=plt.subplots(3,3,figsize=(21,19));fig.subplots_adjust(left=.16,right=.98,bottom=.12,top=.94,wspace=.25,hspace=.32)
    use=np.arange(0,15,2);jj,ii=np.meshgrid(use,use,indexing='ij');data=[]
    for row,(method,title) in enumerate(zip(methods,titles)):
        native,lam,phi,angular,boundary=cameras.fields(method,pipe)
        if method!='legacy_pinhole':
            cam=study.d.s.c.CalibratedCamera(method)
            native=np.array([cam(a,0,4.,(0,0,0)) for a in cameras.ANGLES]);lam=cam.lam;phi=cam.phi
            angular=np.stack([native[...,0]/np.cos(phi),-native[...,1]],axis=-1)*np.pi/180
        np.savez_compressed(OUT/'source_data'/f'camera_{method}_az45_90_135.npz',azimuth_deg=cameras.ANGLES,
            flow_input=native,longitude_rad=lam,latitude_rad=phi,angular_velocity_rad_s=angular,
            boundary_rad=boundary,translation_m_s=4.,depths_m=cameras.models.DEPTH,
            depth_convention=np.array('same axial depth planes for every camera'),
            input_units=np.array('normalized image-plane velocity' if method=='legacy_pinhole' else 'retinal tangent degrees/s'))
        a90=angular[1];assert np.mean(a90[...,0]*lam)>0 and np.mean(a90[...,1]*phi)>0
        if method!='spherical90':
            # Independently recover the FOE from the affine normalized-image flow.
            raw,_,_,_,_=cameras.fields(method,pipe)
            focal,center=(16.,7.5) if method=='legacy_pinhole' else (7.5,7.)
            y,x=np.meshgrid(np.arange(15),np.arange(15),indexing='ij');x=(x-center)/focal;y=(y-center)/focal
            design=np.column_stack([np.ones(225),x.ravel(),y.ravel()])
        for col,a in enumerate(cameras.ANGLES):
            ax=axes[row,col];bd=np.rad2deg(boundary)
            ax.fill(bd[:,0],bd[:,1],color='#eef0f2',zorder=0);ax.plot(bd[:,0],bd[:,1],color='.35',lw=2)
            q=ax.quiver(np.rad2deg(lam[jj,ii]),np.rad2deg(phi[jj,ii]),np.rad2deg(angular[col,jj,ii,0]),
                np.rad2deg(angular[col,jj,ii,1]),angles='xy',scale_units='xy',scale=6,color='#24567a',
                width=.006,headwidth=3.5,headlength=4.5,pivot='tail')
            foe=90-a;ax.plot(foe,0,'+',color='#b83b35',ms=16,mew=3)
            ax.annotate('FOE',(foe,0),xytext=(-10 if foe>0 else 10,14),textcoords='offset points',
                ha='right' if foe>0 else 'left',fontsize=16,color='#9b302a')
            ax.set(xlim=(-55,55),ylim=(-55,55),aspect='equal',xticks=[-45,0,45],yticks=[-45,0,45])
            if row==0:ax.set_title(f'Azimuth {a:g}°',pad=15)
            if row==2:ax.set_xlabel('Retinal longitude (deg)')
            if col==0:
                ax.set_ylabel('Retinal latitude (deg)')
                ax.text(-.43,.5,title,rotation=90,transform=ax.transAxes,ha='center',va='center',fontsize=21)
            label(ax,chr(97+row*3+col),x=-.15,y=1.03)
            residual=np.nan;measured_foe=np.nan
            if method!='spherical90':
                coefficients=np.linalg.lstsq(design,raw[col].reshape(-1,2),rcond=None)[0]
                xy=-np.linalg.solve(coefficients[1:].T,coefficients[0])
                measured_foe=np.rad2deg(np.arctan(xy[0]))
                residual=np.linalg.norm(design@coefficients-raw[col].reshape(-1,2))/np.linalg.norm(raw[col])
                assert residual<1e-12;np.testing.assert_allclose(measured_foe,foe,atol=1e-10)
            left,right=np.rad2deg(boundary[:,0]).min(),np.rad2deg(boundary[:,0]).max()
            data.append(dict(camera=method,azimuth_deg=a,expected_FOE_longitude_deg=foe,
                fitted_FOE_longitude_deg=measured_foe,relative_affine_fit_residual=residual,
                left_boundary_deg=left,right_boundary_deg=right,FOE_within_horizontal_boundary=left-1e-9<=foe<=right+1e-9))
            if row==2 and col==2:ax.quiverkey(q,.45,-.23,30,'30°/s',labelpos='E',coordinates='axes',fontproperties={'size':16})
    fig.text(.5,.045,'Grey regions show actual camera coverage; + marks the focus of expansion.\n'
        'Legacy: 47.2° sample-center span (50.2° boundaries). Corrected cameras: 90° boundaries.\n'
        'Same 4 m/s translation, axial depth planes and angular arrow scale; no rotation.',ha='center',fontsize=17)
    save(fig,'07_projection_flow_fields_and_FOE')
    pd.DataFrame(data).to_csv(OUT/'source_data/camera_FOE_and_aperture_validation.csv',index=False)
    (OUT/'CAMERA_CAPTION.txt').write_text(
        'Optic flow at heading azimuth45,90,135degrees and zero elevation. Grey regions mark each camera aperture; red plus signs mark the focus of expansion. The legacy pinhole spans47.2degrees between sample centers and50.2degrees between pixel boundaries. Thus the FOE for45/135degree headings falls outside its actual field of view. Corrected pinhole and spherical cameras cover90degrees at the boundaries, placing these FOEs at the field edges. All rows use the same4m/s translation, zero rotation, equal averaging over2,4,8,16,32m AXIALdepth planes, common angular coordinates and common arrow scale. Vectors are displayed with positive vertical velocity upward; native input components and angular display velocities are saved separately. Affine fits to the pinhole flows independently recover the stated FOEs with relative residuals below2e-15.\n')

def smooth_line(ax,az,y,**kw):
    x=np.r_[az,360.];v=np.r_[y,y[0]];fine=np.linspace(0,360,721)
    line=ax.plot(fine,PchipInterpolator(x,v)(fine),**kw)[0]
    ax.plot(az,y,'o',color=line.get_color(),ms=5,alpha=line.get_alpha() or 1.)

def activity_figure():
    path=ROOT/'common_run_scripts/all_neurons_mstd.csv'
    aa,ee,Xfull,idsfull=load_real_mstd(path,outlier_mad_k=np.inf)
    a,e,Xkept,idskept=load_real_mstd(path,outlier_mad_k=6.)
    np.testing.assert_array_equal(a,aa);np.testing.assert_array_equal(e,ee)
    az=np.arange(0,360,45.);elev=np.array([-45.,0.,45.]);weights=np.cos(np.deg2rad(elev));weights/=weights.sum()
    def collapse(X,angles,elevations):
        rings=np.array([X[np.flatnonzero(np.isclose(angles,azimuth)&np.isclose(elevations,el))[0]] for el in elev for azimuth in az])
        return np.einsum('e,eau->au',weights,rings.reshape(3,8,-1),optimize=False)
    neural={'MSTd all':collapse(Xfull,a,e),'MSTd6-MAD filtered':collapse(Xkept,a,e)}
    rows=[];curves=[]
    for identity,ids,X in [('all',idsfull,Xfull),('kept',idskept,Xkept)]:
        mean=X.mean(axis=0);peak=X.max(axis=0);top=max(1,int(np.ceil(.01*len(ids))))
        for uid,m,p in zip(ids,mean,peak):rows.append(dict(population=identity,neuron_id=str(uid),sphere_mean_rate=m,
            sphere_peak_rate=p,kept_by_existing_filter=str(uid) in set(map(str,idskept))))
        print('NEURAL',identity,'n',len(ids),'top1percent_activity_fraction',np.sort(mean)[-top:].sum()/mean.sum(),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'source_data/neural_activity_filter_audit.csv',index=False)
    fig,axes=plt.subplots(2,2,figsize=(21,13),layout='constrained')
    for col,(prior,priorlabel) in enumerate(study.PRIORS.items()):
        folder=study.prior_folder(prior)
        with np.load(folder/'models/none/evaluation.npz') as z:headings=z['native_headings']
        models={}
        for scheme in SCHEMES:
            R=np.hstack([np.load(folder/'models'/scheme/f'nmf_run_{i+1:02d}.npz')['native_response'] for i in range(14)])
            models[scheme]=collapse(R,headings[:,0],headings[:,1])
        for row,mode in enumerate(['raw pooled','equal neuron means']):
            ax=axes[row,col]
            for scheme,R in models.items():
                C=R if row==0 else R/np.maximum(R.mean(axis=0,keepdims=True),1e-12)
                curve=C.mean(axis=1);curve/=curve.mean()
                smooth_line(ax,az,curve,label=study.d.SCHEMES[scheme],color=COLORS[scheme])
                curves.extend(dict(prior=prior,population=scheme,weighting=mode,azimuth_deg=x,relative_activity=y) for x,y in zip(az,curve))
            for name,color,ls in [('MSTd all','.6',':'),('MSTd6-MAD filtered','black','-')]:
                R=neural[name];C=R if row==0 else R/np.maximum(R.mean(axis=0,keepdims=True),1e-12)
                curve=C.mean(axis=1);curve/=curve.mean()
                smooth_line(ax,az,curve,label=f'{name} (n={R.shape[1]})',color=color,ls=ls,lw=3.6)
                curves.extend(dict(prior=prior,population=name,weighting=mode,azimuth_deg=x,relative_activity=y) for x,y in zip(az,curve))
            ax.set(title=priorlabel+'\n'+mode,xlabel='Azimuth (deg)',ylabel='Relative mean activity',xticks=[0,90,180,270,360])
            label(ax,chr(97+row*2+col),x=-.10,y=1.04)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=14)
    save(fig,'02_normalization_elevation_collapsed_activity_robustness')
    pd.DataFrame(curves).to_csv(OUT/'source_data/elevation_collapsed_activity_curves.csv',index=False)
    np.savez_compressed(OUT/'source_data/neural_elevation_collapsed_activity.npz',azimuth_deg=az,elevation_deg=elev,elevation_weights=weights,
        all_responses=neural['MSTd all'],kept_responses=neural['MSTd6-MAD filtered'],all_ids=idsfull.astype(str),kept_ids=idskept.astype(str))
    return len(idsfull),len(idskept)

def geometry_figure():
    table=pd.read_csv(ROOT/'depth_geometry_tuning_diagnostic_20261126/geometry_by_heading.csv')
    q=table[(table.representation=='flow_raw')&table.condition.isin(['baseline','center_near','rim_near'])]
    fig,axes=plt.subplots(1,2,figsize=(19,6),layout='constrained')
    for name,color,text in [('baseline','#555555','Baseline depth average'),('center_near','#2482a4','Near central surfaces'),('rim_near','#ca6b32','Near peripheral surfaces')]:
        p=q[q.condition==name].sort_values('azimuth_deg');az=p.azimuth_deg.to_numpy()
        smooth_line(axes[0],az,p.centroid_distance.to_numpy(),label=text,color=color)
        # Stretch belongs at edge midpoints; preserve the measured locations.
        axes[1].plot(p.stretch_midpoint_azimuth_deg,p.stretch_per_radian,label=text,color=color,marker='o',ms=5)
    for i,(ax,title,ylabel) in enumerate(zip(axes,['Optic-flow global excursion','Optic-flow local stretch'],['Distance to centroid','ds/dtheta per radian'])):
        ax.set(title=title,xlabel='Azimuth (deg)',ylabel=ylabel,xticks=[0,90,180,270,360]);label(ax,chr(97+i))
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=14)
    save(fig,'03_depth_effect_on_high_dimensional_flow_geometry');q.to_csv(OUT/'source_data/depth_geometry.csv',index=False)

def interaction_figures():
    source=PARENT/'05_prior_normalization_depth_speed_interactions/population_metrics_cluster_bootstrap.csv'
    table=pd.read_csv(source);selected=[]
    for domain,kind,name in [('depth','width','04_depth_prior_interactions'),('speed','width','05_speed_prior_width_interactions'),
                             ('speed','FI','06_speed_prior_FI_interactions')]:
        fig,axes=plt.subplots(2,2,figsize=(20,13),layout='constrained')
        if domain=='depth':conditions=['baseline','center_near','rim_near'];x=np.arange(3)
        else:
            speeds=[.125,.25,.5,1,2,4,8,16,32];conditions=['baseline' if v==4 else f'speed_{v:g}' for v in speeds];x=np.array(speeds)
        for i,(scheme,ax) in enumerate(zip(SCHEMES,axes.ravel())):
            for prior,color in [('uniform','#2878a0'),('macaque','#d95f02')]:
                items=[('width_fixed0_forward_backward','-'),('width_fixed0_lateral','--')] if kind=='width' else [('FI_forward_backward_poisson','-')]
                for metric,ls in items:
                    q=table[(table.prior==prior)&(table.scheme==scheme)&(table.metric==metric)].set_index('condition').loc[conditions].reset_index()
                    selected.append(q);text=study.PRIORS[prior]+(' lateral' if metric.endswith('lateral') else (' forward/backward' if kind=='width' else ''))
                    ax.plot(x,q.estimate,color=color,ls=ls,marker='o',markersize=6,label=text)
                    ax.fill_between(x,q.ci_low,q.ci_high,color=color,alpha=.12)
            ax.set_title(study.d.SCHEMES[scheme]);ax.set_ylabel('Median tuning width (deg)' if kind=='width' else 'FI forward/backward ratio')
            if domain=='speed':
                ax.set_xscale('log',base=2);ax.set_xticks([.125,.5,2,4,16,32],[.125,.5,2,4,16,32]);ax.set_xlabel('Translation speed (m/s)')
                ax.axvspan(3,6,color='.7',alpha=.15,zorder=0)
            else:ax.set_xticks(x,['Baseline','Near center','Near periphery'])
            label(ax,chr(97+i),x=-.10)
        handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False,fontsize=14)
        save(fig,name)
    pd.concat(selected,ignore_index=True).drop_duplicates().to_csv(OUT/'source_data/selected_interaction_metrics.csv',index=False)

def finish():
    source=PARENT/'05_prior_normalization_depth_speed_interactions/figures/matched_prior_normalization_baseline_comparison_14runs'
    for ext in ['pdf','svg','png']:shutil.copy2(source.with_suffix('.'+ext),OUT/'figures'/('01_normalization_matched_prior_comparison.'+ext))
    geometry_figure();interaction_figures();nall,nkept=activity_figure()
    shutil.copy2(PARENT/'05_prior_normalization_depth_speed_interactions/paired_prior_interaction_contrasts.csv',OUT/'source_data/paired_prior_interaction_contrasts.csv')
    (OUT/'CAPTIONS_AND_METHODS.txt').write_text(
        '01. Matched azimuth-prior comparison across9normalization schemes. Both groups share elevation/speed/rotation draws;14runs x64units per cell. Error bars are95%seed-block bootstrap intervals.\n\n'
        f'02. Relative population activity collapsed over-45,0,+45elevation using normalized cos(elevation)weights; poles omitted because azimuth is undefined. MSTd Gu2006VISUAL responses: all{nall}complete neurons versus{nkept}after the existing6MADfilter on peak responses per elevation. No neurons are removed to improve model agreement. Raw pooled curves retain unit gains; lower panels divide each unit by its own elevation-collapsed azimuthal mean before pooling. Every population curve is scaled by its angular mean; this is not a comparison of absolute firing rates or simultaneous fluctuations. Eight native azimuth samples are marked; periodic PCHIP is display-only.\n\n'
        '03. Distances and neighboring-point stretch measured directly in high-dimensional analytic flow space. Spatial depth maps share mean inverse depth. Curves therefore demonstrate a layout effect beyond uniform gain. Centroid uses26unique native headings.\n\n'
        '04. Fixed0elevation widths for forward/backward(solid)and lateral(dashed)groups under baseline,near-center,near-periphery depths. Groups are frozen by baseline native26vector-sum preference. Blue/orange: matched uniform/macaque azimuth priors. Bands:95%14seed-block bootstrap intervals.\n\n'
        '05. The same width comparisons across0.125..32m/s; shaded3-6m/s is the training range. Fits and normalizers remain fixed.\n\n'
        '06. Forward/backward FI ratio under independent Poisson variance and7.5degreecircular Gaussian tuning smoothing. Sectors are+/-45degrees around90/270. Bands:95%seed-block bootstrap intervals.\n\n'
        '07. Common angular-coordinate optic-flow fields at azimuth45,90,135and0elevation. Actual camera coverage is grey. Red+shows FOE. Legacy normalized-image projection has47.2degree sample-center span and50.2degree boundary span; its FOE for45/135headings lies outside that aperture. Corrected pinhole and spherical cameras have90degree boundaries, placing those FOEs at the edge. Same4m/s translation and2,4,8,16,32mAXIALdepth planes in all rows; zero rotation. Native input arrays and common-display longitude/latitude velocities are separately saved. Pinhole FOEs are independently recovered from affine image-flow fits.\n')
    figures=list((OUT/'figures').glob('*.pdf'));assert len(figures)==7
    for p in figures:
        for ext in ['.svg','.png']:assert p.with_suffix(ext).exists()
    study.d.atomic_json(OUT/'SUMMARY_COMPLETE.json',dict(figures=7,neural_all=nall,neural_kept=nkept,
        excluded=nall-nkept,camera_FOE_verified=True,source_analysis_complete=True))
    study.d.atomic_json(OUT/'STATUS.json',dict(state='complete',figures=7))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');parser.add_argument('--camera-only',action='store_true');args=parser.parse_args()
    setup()
    try:
        camera_figure()
        if args.camera_only:return
        if args.wait:
            study.d.atomic_json(OUT/'STATUS.json',dict(state='camera ready; waiting for matched diagnostics'))
            while not (PARENT/'COMPLETE.json').exists():
                if (PARENT/'ERROR.json').exists():raise RuntimeError('Matched diagnostics failed; see parent ERROR.json')
                time.sleep(10)
        elif not (PARENT/'COMPLETE.json').exists():raise RuntimeError('Matched analysis is not complete; use--wait')
        finish()
    except Exception as error:
        study.d.atomic_json(OUT/'ERROR.json',dict(error_type=type(error).__name__,message=str(error)));raise

if __name__=='__main__':
    with threadpool_limits(1):main()
