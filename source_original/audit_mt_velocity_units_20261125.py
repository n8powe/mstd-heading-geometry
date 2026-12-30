#!/usr/bin/env python3
"""Audit flow-to-MT speed calibration; never apply old MST weights to new MT."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
from pathlib import Path
import ast,json,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist,squareform
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import train_uniform_l2_spherical_nmf_20261125 as base
import camera_projection_flow_examples_20261125 as display
from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix

ROOT=base.ROOT;OUT=ROOT/'mt_velocity_calibration_audit_20261125'
CAMERAS=[('legacy_pinhole','Legacy pinhole'),('pinhole90','Pinhole 90°'),('spherical90','Spherical 90°')]
CASES=[('native','Current numerical inputs','#666666'),('flat_degrees','×180/π (flat approximation)','#b56c36'),
       ('retinal_degrees','Retinal tangent, degrees/s','#1c7095')]
PREF=np.array([2.,4.,8.,16.,32.]);DEG=180/np.pi

def convert(flow,key):
    if key=='spherical90':return flow*DEG
    f,c=(16.,7.5) if key=='legacy_pinhole' else (7.5,7.)
    yy,xx=np.meshgrid(np.arange(15),np.arange(15),indexing='ij')
    q=np.stack([np.ones_like(xx),(xx-c)/f,-(yy-c)/f],axis=-1)
    n=np.linalg.norm(q,axis=-1);r=q/n[...,None]
    qdot=np.stack([np.zeros_like(flow[...,0]),flow[...,0],-flow[...,1]],axis=-1)
    dr=(qdot-r*np.sum(qdot*r,axis=-1)[...,None])/n[...,None]
    lam=np.arctan2(r[...,1],r[...,0]);phi=np.arcsin(r[...,2])
    elam,ephi=display.spherical.tangent_basis(lam,phi)
    return DEG*np.stack([np.sum(dr*elam,axis=-1),-np.sum(dr*ephi,axis=-1)],axis=-1)

def mt_batch(F,gain=4.5,paper_expression=False,prefs=PREF,s0=.33):
    mag=np.linalg.norm(F,axis=-1);angle=np.arctan2(F[...,1],F[...,0])
    pref=np.linspace(-np.pi,np.pi,8,endpoint=False)
    cosine=np.cos(angle[...,None]-pref)
    direction=np.exp(gain*(cosine-1) if paper_expression else gain*cosine-1)
    speed=np.exp(-np.log2((mag[...,None]+s0)/(prefs+s0))**2/(2*1.16**2))
    return (direction[...,None]*speed[...,None,:]).reshape(F.shape[:-1]+(40,))

def camera_function(key,pipe):
    if key=='legacy_pinhole':
        return lambda a,e,m,w:pipe['generate_optic_flow'](pipe['az_el_to_vector'](a,e,m),w,
            grid_size=(15,15),focal_length=16,depth_planes=base.DEPTH,add_noise=False)
    cam=base.Camera(key,pipe)
    return lambda a,e,m,w:cam(a,e,m,w)

def checks(pipe):
    rng=np.random.default_rng(441);F=rng.normal(size=(4,15,15,2))
    actual=np.array([pipe['BeyelerMTModel'](norm_mode='none')(f) for f in F])
    np.testing.assert_allclose(mt_batch(F),actual,rtol=1e-12,atol=1e-12)
    a=mt_batch(F*DEG);b=mt_batch(F,prefs=PREF/DEG,s0=.33/DEG)
    np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)
    canonical=mt_batch(F,gain=4.5,paper_expression=True)
    np.testing.assert_allclose(actual,np.exp(3.5)*canonical,rtol=1e-12,atol=1e-12)
    # The original scaled3 implementation has the same missing conversion.
    path=ROOT/'mst_methods_compare_scaled3.py';tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BeyelerMTModel']
    env={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    for f in F:np.testing.assert_allclose(env['BeyelerMTModel'](norm_mode='none')(f),pipe['BeyelerMTModel'](norm_mode='none')(f),atol=1e-12)
    # Coordinate conversion checked by finite differences of the unit viewing ray.
    for key,_ in CAMERAS:
        if key=='spherical90':continue
        f,c=(16.,7.5) if key=='legacy_pinhole' else (7.5,7.)
        yy,xx=np.meshgrid(np.arange(15),np.arange(15),indexing='ij');x=(xx-c)/f;y=(yy-c)/f
        q=np.stack([np.ones_like(x),x,-y],axis=-1);r=q/np.linalg.norm(q,axis=-1,keepdims=True)
        lam=np.arctan(x);phi=np.arctan2(-y,np.sqrt(1+x*x));elam,ephi=display.spherical.tangent_basis(lam,phi)
        dt=1e-5;qdot=np.stack([np.zeros_like(F[...,0]),F[...,0],-F[...,1]],axis=-1)
        plus=q+dt*qdot;minus=q-dt*qdot
        dr=(plus/np.linalg.norm(plus,axis=-1,keepdims=True)-minus/np.linalg.norm(minus,axis=-1,keepdims=True))/(2*dt)
        expected=DEG*np.stack([np.sum(dr*elam,axis=-1),-np.sum(dr*ephi,axis=-1)],axis=-1)
        np.testing.assert_allclose(convert(F,key),expected,rtol=1e-7,atol=1e-7)
    (OUT/'VALIDATION.txt').write_text('PASS vectorized MT agrees with actual class.\nPASS input degrees conversion equals consistent rescaling of both preferred speeds and s0.\nPASS original scaled3 MT matches current class.\nPASS current direction expression differs from canonical same-gain expression by exp(3.5).\nPASS exact pinhole tangent conversion agrees with independently updated viewing rays.\n')

def training_diagnostics(pipe):
    rows=[];hist=[];curves={};bins=np.geomspace(1e-5,500,100)
    for key,label in CAMERAS:
        fn=camera_function(key,pipe)
        for dataset,condition in [('Uniform','NormUniformFlow'),('Macaque','MacaqueFlow')]:
            meta=np.load(ROOT/'corrected_camera90_manuscript_20261125'/condition/'training_headings.npy')
            assert meta.shape==(6000,6)
            # Store scalar speeds and five channel energies only, not duplicate
            # 6000x9000 training matrices on the nearly full disk.
            speeds={case:[] for case,_,_ in CASES};energies={case:[] for case,_,_ in CASES}
            for start in range(0,len(meta),100):
                batch=meta[start:start+100]
                native=np.array([fn(a,e,m,w) for a,e,m,*w in batch])
                versions=[native,native*DEG,convert(native,key)]
                for (case,_,_),F in zip(CASES,versions):
                    speeds[case].append(np.linalg.norm(F,axis=-1).astype(np.float32).ravel())
                    mt=mt_batch(F).reshape(len(F),225,8,5)
                    energy=np.sum(mt*mt,axis=(1,2))
                    energy/=energy.sum(1,keepdims=True)
                    energies[case].append(energy)
            for case,case_label,color in CASES:
                v=np.concatenate(speeds[case]);e=np.vstack(energies[case]);counts,_=np.histogram(v,bins)
                curve=counts/len(v);curves[(key,dataset,case)]=(bins,curve,e.mean(0))
                q=np.percentile(v,[5,50,95])
                row=dict(camera=key,dataset=dataset,calibration=case,n_stimuli=6000,n_vectors=len(v),
                    speed_p05=q[0],speed_median=q[1],speed_p95=q[2],fraction_below_2=float(np.mean(v<2)),
                    fraction_above_32=float(np.mean(v>32)),fraction_within_2_32=float(np.mean((v>=2)&(v<=32))))
                row.update({f'global_L2_squared_energy_speed_{int(s)}':x for s,x in zip(PREF,e.mean(0))});rows.append(row)
                hist.extend(dict(camera=key,dataset=dataset,calibration=case,lower=bins[i],upper=bins[i+1],fraction=curve[i]) for i in range(len(curve)))
            print('TRAINING SPEED AUDIT',key,dataset,flush=True)
    table=pd.DataFrame(rows);table.to_csv(OUT/'training_speed_and_channel_statistics.csv',index=False)
    pd.DataFrame(hist).to_csv(OUT/'training_speed_histograms.csv',index=False)
    return table,curves

def geometry_diagnostics(pipe):
    rows=[];data={};grid=base.native_grid();az=np.arange(0,360,15.);el=np.array([-90,-45,0,45,90.])
    dense=np.array([(a,e) for e in el for a in az])
    for key,label in CAMERAS:
        fn=camera_function(key,pipe)
        native=np.array([fn(a,e,4.,[0,0,0]) for a,e in grid])
        full=np.array([fn(a,e,4.,[0,0,0]) for a,e in dense])
        raw0=mt_batch(native).reshape(26,-1)
        # Symmetry-related distances should remain ties; global L2 otherwise
        # changes ranks through roundoff despite leaving cosine unchanged.
        d0=np.round(pdist(raw0,'cosine'),10)
        for case,case_label,color in CASES:
            N=native if case=='native' else native*DEG if case=='flat_degrees' else convert(native,key)
            F=full if case=='native' else full*DEG if case=='flat_degrees' else convert(full,key)
            X=mt_batch(N).reshape(26,-1);Xfine=mt_batch(F).reshape(120,-1)
            for norm in ['none','l2_global']:
                A=X.copy();C=Xfine.copy()
                if norm=='l2_global':
                    A/=np.linalg.norm(A,axis=1,keepdims=True)+1e-12
                    C/=np.linalg.norm(C,axis=1,keepdims=True)+1e-12
                radius=np.linalg.norm(C-A.mean(0),axis=1).reshape(5,24)
                Fi=fisher_maps_from_matrix(C,az,el,noise_model='const',fano=1.,rate_floor_abs=1e-9,
                    rate_floor_frac=.02,rectify_for_fi=False,tuning_smooth_sigma_deg=7.5)['F_azimuth']
                row=dict(camera=key,calibration=case,normalization=norm,
                    centroid_radius_lateral_foreaft_el0=float(radius[2,[0,12]].mean()/radius[2,[6,18]].mean()),
                    peak_FI_0_over_45=float(Fi[2].max()/Fi[3].max()),
                    MT_cosine_RDM_spearman_vs_native=float(spearmanr(np.round(pdist(A,'cosine'),10),d0).statistic),
                    unnormalized_MT_mean_response=float(X.mean()),unnormalized_MT_norm_mean=float(np.linalg.norm(X,axis=1).mean()))
                rows.append(row)
                data[(key,case,norm)]=dict(radius=radius,FI=Fi,azimuth=az,elevation=el,RDM=squareform(pdist(A,'cosine')))
                np.savez_compressed(OUT/'source_data'/f'{key}_{case}_{norm}_MT_geometry.npz',
                    **data[(key,case,norm)],native_headings=grid,centroid=A.mean(0))
            # Additional paper direction-bandwidth comparison with speed held fixed.
            paper=mt_batch(N,gain=3.,paper_expression=True).reshape(26,-1)
            rows.append(dict(camera=key,calibration=case,normalization='paper_direction_gain3_control',
                MT_cosine_RDM_spearman_vs_native=float(spearmanr(np.round(pdist(paper,'cosine'),10),d0).statistic),
                unnormalized_MT_mean_response=float(paper.mean()),unnormalized_MT_norm_mean=float(np.linalg.norm(paper,axis=1).mean())))
    pd.DataFrame(rows).to_csv(OUT/'MT_geometry_calibration_comparison.csv',index=False)
    return pd.DataFrame(rows),data

def figures(curves,geometry):
    fig,axs=plt.subplots(3,3,figsize=(25,21));fig.subplots_adjust(left=.08,right=.97,top=.94,bottom=.08,wspace=.40,hspace=.50)
    for row,(key,label) in enumerate(CAMERAS):
        ax=axs[row,0]
        for case,case_label,color in CASES:
            bins,h,e=curves[(key,'Uniform',case)]
            ax.stairs(100*h,bins,color=color,label=case_label,lw=2.7)
        ax.axvspan(2,32,color='#c0d6dc',alpha=.18)
        ax.set(xscale='log',xlim=(.005,200),title=label+'\nSpeed inputs: same 6,000 stimuli',xlabel='Numeric speed presented to MT',ylabel='% of flow vectors / log bin')
        ax=axs[row,1]
        for case,case_label,color in CASES:
            e=curves[(key,'Uniform',case)][2]
            ax.plot(PREF,100*e,color=color,marker='o',ms=8,label=case_label)
        ax.set(xscale='log',xticks=PREF,xticklabels=[str(int(s)) for s in PREF],title='MT speed-channel allocation',xlabel='Preferred-speed channel',ylabel='% squared activity after L2')
        ax=axs[row,2]
        for case,case_label,color in CASES:
            d=geometry[(key,case,'l2_global')];az=d['azimuth'];r=d['radius'][2]
            ax.plot(np.r_[az,360],np.r_[r,r[0]],color=color,label=case_label)
        ax.set(title='MT centroid distance after L2',xlabel='Azimuth at 0° elevation (deg)',ylabel='Distance to sphere centroid',xlim=(0,360),xticks=[0,90,180,270,360])
    for i,ax in enumerate(axs.flat):ax.text(-.14,1.12,chr(97+i),transform=ax.transAxes,fontsize=28)
    fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,fontsize=19)
    save(fig,'MT_velocity_units_and_channel_calibration')
    # Direction response on a common unit peak separates amplitude from bandwidth.
    fig,axs=plt.subplots(1,2,figsize=(20,8));fig.subplots_adjust(left=.08,right=.97,bottom=.22,top=.87,wspace=.32)
    v=np.geomspace(.01,150,500)
    for s in PREF:
        y=np.exp(-np.log2((v+.33)/(s+.33))**2/(2*1.16**2))
        axs[0].plot(v,y,label=f'{s:g}°/s')
    axs[0].set(xscale='log',title='Speed channels in physical units',xlabel='Retinal speed (deg/s)',ylabel='Speed response')
    axs[0].legend(frameon=False,fontsize=16,ncol=2)
    a=np.linspace(-180,180,500)
    for k,label,color in [(4.5,'Current bandwidth: gain 4.5','#666666'),(3.,'Paper bandwidth: gain 3','#1c7095')]:
        y=np.exp(k*(np.cos(np.deg2rad(a))-1))
        axs[1].plot(a,y,color=color,label=label)
    axs[1].set(title='Direction tuning at matched unit peak',xlabel='Direction offset (deg)',ylabel='Relative response')
    axs[1].legend(frameon=False,fontsize=16)
    fig.text(.5,.05,'Current expression exp(4.5 cos Δθ − 1) also adds a global gain exp(3.5) ≈ 33.1\nrelative to exp[4.5(cos Δθ − 1)]; global L2 removes this gain but not speed calibration or bandwidth.',ha='center',fontsize=19)
    save(fig,'MT_speed_and_direction_parameter_audit')

def save(fig,stem):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/f'{stem}.{ext}',dpi=150,bbox_inches='tight',pad_inches=.2)
    fig.savefig(OUT/'review'/f'{stem}.png',dpi=48,bbox_inches='tight');plt.close(fig)

def report(speeds,geo):
    selected=speeds[(speeds.dataset=='Uniform')&speeds.calibration.isin(['native','retinal_degrees'])]
    source='https://bionicvisionlab.org/publications/2016-sparse-decomposition-model/2016-sparse-decomposition-model.pdf'
    text='''MT VELOCITY-UNIT CALIBRATION AUDIT

CONFIRMED LOCAL CODE ISSUE
The original mst_pipeline_beyeler_norm.py, its scaled3 derivative, and the recent matched-camera builders pass generator components directly to MT. mag=norm(flow) is compared with numeric preferred speeds2,4,8,16,32 and offset0.33. There is no explicit conversion to degrees/s in these code paths. Pinhole components are derivatives of normalized image coordinates (x/f,y/f); spherical components are local orthonormal tangent velocities in radians/time. Thus these values are not already the degree/time quantities used to label the channels. If seconds and meters are the intended physical units of v,w,Z, the calibration is inconsistent. If the old flow units were only arbitrary stimulus units, this is instead an uncalibrated phenomenological speed parameterization; it should not be described as a direct physiological degree/s match.

PAPER CHECK
Beyeler2016 Eq6 uses preferred speeds2,4,8,16,32deg/s, speed offset0.33 and bandwidth1.16. Eq5 uses exp[3(cos(delta)-1)]. We verified those specifications in the paper, but could not recover its exact image-velocity-to-degree/s conversion from the retrieved methods, so we do not claim our physical conversion reproduces their private implementation.
Source: '''+source+'''

CALIBRATIONS TESTED
native: current values unchanged.
flat_degrees: multiply both components by180/pi. Exact for orthonormal spherical tangent components; central-field approximation for pinhole normalized-image derivatives.
retinal_degrees: for pinhole, q=(1,x/f,-y/f), r=q/||q||, dr=(I-rr^T)q_dot/||q|| with q_dot=(0,u,-v). Project dr onto orthonormal retinal tangents and multiply180/pi. Sphere: multiply native tangent components180/pi. These are retinal angular velocities, not raw equirectangular longitude velocity (the latter has a1/cos(latitude) factor).

All versions are evaluated on exactly the saved6,000Uniform and6,000Macaque training headings/magnitudes/rotations for each camera. Histograms and channel energies are streamed; no training weights are changed. Pinhole/sphere retain their respective axial/radial-depth assumptions. Native26 and dense120 responses at translation magnitude4, rotation0 supply the geometry/FI control, using constant variance and7.5deg circular smoothing. The actual training speeds3–6 and rotations+/-0.1 are retained, rather than silently changing to paper training speeds.
Spearman comparisons round cosine distances to10decimal places before ranking to preserve geometric symmetry ties. Channel-energy fractions average each stimulus's squared activity distribution after global L2; they are not counts of neurons. Native speeds are numerical values, not mislabeled degrees/s. Neither a high fraction below2 nor a high fraction above32 alone establishes inadequate tuning.

WHY L2 DOES NOT FIX THIS
Changing flow speed changes which speed channels activate before normalization. Global L2 cannot undo a redistribution among channels. Multiplying the input by180/pi is equivalent to dividing both preferred speeds AND the offset0.33 by180/pi, not to leaving channel parameters unchanged. We verified this identity numerically.

ADDITIONAL DIRECTION DIFFERENCE
Current direction expression is exp(4.5 cos(delta)-1), while canonical gain4.5 would be exp[4.5(cos(delta)-1)]: the current expression has an extra global factor exp(3.5)=33.115. L2 removes that global factor (up to floating point epsilon), so it does not explain normalized geometry. The gain4.5 versus the paper's3 changes direction bandwidth; measured separately at matched peak. No changes to the main model are made here.

INTERPRETATION
Low occupancy of a speed channel alone does not establish a defect: a stimulus distribution can legitimately contain slow motion and speed channels have broad overlapping responses. The dimensional calibration mismatch is established from the equations/code. The old and recently rebuilt MST ensembles were learned on their original MT spaces; applying those same weights to these altered inputs would be an invalid trained-model comparison. Accordingly no existing MST predictions are recomputed with old weights. A calibrated model requires matched retraining after the physical speed convention and scene parameters are chosen. This audit does not establish whether geometry or priors caused the previous allocation shifts.

UNIFORM TRAINING INPUTS
'''+selected[['camera','calibration','speed_median','speed_p05','speed_p95','fraction_below_2','fraction_above_32']].to_string(index=False)+'\n\nMT geometry controls\n'+geo[geo.normalization=='l2_global'][['camera','calibration','centroid_radius_lateral_foreaft_el0','peak_FI_0_over_45','MT_cosine_RDM_spearman_vs_native']].to_string(index=False)+'\n'
    (OUT/'REPORT.txt').write_text(text)
    (OUT/'configuration.json').write_text(json.dumps(dict(cameras=CAMERAS,calibrations=CASES,preferred_speeds=PREF.tolist(),s0=.33,sigma_log2=1.16,direction_gain_current=4.5,direction_gain_paper=3,training_samples_per_prior=6000,model_retraining=False),indent=2))
    files=[Path(__file__),ROOT/'common_run_scripts/mst_pipeline_beyeler_norm.py',ROOT/'mst_methods_compare_scaled3.py',Path(base.__file__)]
    pd.DataFrame([dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]).to_csv(OUT/'source_manifest.csv',index=False)

def main():
    for folder in [OUT,OUT/'source_data',OUT/'review']:folder.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','DejaVu Sans'],
        'font.size':21,'axes.titlesize':24,'axes.labelsize':22,'xtick.labelsize':18,'ytick.labelsize':18,
        'axes.titleweight':'normal','axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':1.8,'lines.linewidth':3,'svg.fonttype':'none','pdf.fonttype':42})
    pipe=base.load_pipeline()
    with threadpool_limits(2):
        checks(pipe);speeds,curves=training_diagnostics(pipe);geo,geometry=geometry_diagnostics(pipe)
        figures(curves,geometry);report(speeds,geo)
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(validated=True,training_priors=2,cameras=3,calibrations=3,retraining=False)))
    print('MT UNIT AUDIT COMPLETE',OUT,flush=True)

if __name__=='__main__':main()
