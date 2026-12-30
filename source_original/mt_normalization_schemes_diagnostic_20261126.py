"""Matched NMF normalization diagnostic; calibrated MT; no pipeline mutations.

X shape=(stimuli,features). Column statistics are learned on training data only.
Run with --runs14 --workers3. Resumable atomic fit files and progressive figures.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-normalization-schemes')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,time,warnings,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist,squareform
from scipy.stats import spearmanr
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits
import translation_speed_tuning_sensitivity_20261126 as s
from real_mstd_fi_forward_backward_stats import fisher_unit_contributions

ROOT=s.ROOT;OUT=ROOT/'calibrated_mt_normalization_schemes_diagnostic_20261126'
SOURCE=s.SOURCES['calibrated_MT']
PRIOR_LABEL='Uniform-prior'
SCHEMES={'none':'No normalization','features_l2':'L2 over features','stimuli_l2':'L2 over training stimuli',
         'both_l2':'L2 over both axes','features_l1':'L1 over features','stimuli_l1':'L1 over training stimuli',
         'both_l1':'L1 over both axes','divisive_global':'Global divisive RMS',
         'divisive_local':'Local divisive RMS'}

def atomic_json(path,data):
    temp=path.with_suffix('.temporary.json');temp.write_text(json.dumps(data,indent=2));temp.replace(path)

def transform(X,scheme,stats):
    Y=np.array(X,dtype=np.float64,copy=True)
    if scheme.startswith(('stimuli_','both_')):
        Y/=stats['column_'+scheme.rsplit('_',1)[1]][None,:]
    if scheme.startswith(('features_','both_')):
        power=1 if scheme.endswith('l1') else 2
        norm=np.sum(Y,axis=1) if power==1 else np.linalg.norm(Y,axis=1)
        Y/=np.maximum(norm[:,None],1e-12)
    if scheme=='divisive_global':
        Y/=np.sqrt(stats['sigma_global']**2+np.mean(Y**2,axis=1,keepdims=True))
    if scheme=='divisive_local':
        cube=Y.reshape(-1,225,40)
        cube/=np.sqrt(stats['sigma_local'][None,:,None]**2+np.mean(cube**2,axis=2,keepdims=True))
    assert np.isfinite(Y).all() and np.min(Y)>=0
    return Y

def prepare():
    for p in [OUT,OUT/'models',OUT/'source_data',OUT/'figures',OUT/'review']:p.mkdir(exist_ok=True)
    meta=np.load(SOURCE/'models/NormUniformFlow/training_headings.npy')
    np.testing.assert_array_equal(meta,np.load(SOURCE/'models/UnnormUniformFlow/training_headings.npy'))
    np.save(OUT/'source_data/training_headings.npy',meta)
    path=OUT/'source_data/raw_training_MT.npy'
    if not path.exists():
        tmp=path.with_name('raw_training_MT.temporary.npy')
        X=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float64,shape=(6000,9000))
        cam=s.c.CalibratedCamera('pinhole90')
        for start in range(0,6000,100):
            F=np.array([cam(a,e,m,w) for a,e,m,*w in meta[start:start+100]])
            X[start:start+len(F)]=s.c.calibration.mt_batch(F).reshape(len(F),9000)
        X.flush();del X;tmp.replace(path)
    X=np.load(path,mmap_mode='r')
    assert np.isfinite(X).all() and X.min()>=0
    rms=np.sqrt(np.mean(X.reshape(-1,225,40)**2,axis=2))
    stats=dict(column_l1=np.maximum(np.sum(X,axis=0),1e-12),column_l2=np.maximum(np.linalg.norm(X,axis=0),1e-12),
        sigma_global=np.array(np.median(np.sqrt(np.mean(X**2,axis=1)))),
        sigma_local=np.maximum(np.median(rms,axis=0),1e-12))
    np.savez_compressed(OUT/'source_data/training_normalization_parameters.npz',**stats)
    with np.load(SOURCE/'models/UnnormUniformFlow/evaluation.npz') as z:
        evaluation={k:z[k] for k in ['native_headings','dense_headings','az_vals','el_vals']}
        raw_n=z['native_mt'];raw_d=z['dense_mt']
    audits=[]
    for scheme in SCHEMES:
        folder=OUT/'models'/scheme;folder.mkdir(exist_ok=True)
        N=transform(raw_n,scheme,stats);D=transform(raw_d,scheme,stats)
        np.savez_compressed(folder/'evaluation.npz',**evaluation,native_mt=N,dense_mt=D)
        T=transform(X[:100],scheme,stats)
        audits.append(dict(scheme=scheme,train_test_statistics='training only',minimum=T.min(),
            row_l1_min=T.sum(1).min(),row_l1_max=T.sum(1).max(),
            row_l2_min=np.linalg.norm(T,axis=1).min(),row_l2_max=np.linalg.norm(T,axis=1).max()))
        if scheme in ['features_l1','features_l2','both_l1','both_l2']:
            norms=np.sum(T,axis=1) if scheme.endswith('l1') else np.linalg.norm(T,axis=1)
            np.testing.assert_allclose(norms,1,atol=1e-10)
        if scheme in ['none','features_l2']:
            key='UnnormUniformFlow' if scheme=='none' else 'NormUniformFlow'
            with np.load(SOURCE/'models'/key/'evaluation.npz') as z:
                np.testing.assert_allclose(N,z['native_mt'],atol=1e-10,rtol=1e-10)
                np.testing.assert_allclose(D,z['dense_mt'],atol=1e-10,rtol=1e-10)
            for i in range(14):
                p=SOURCE/'models'/key/f'nmf_run_{i+1:02d}.npz';target=folder/p.name
                if not target.exists():target.symlink_to(p.resolve())
    pd.DataFrame(audits).to_csv(OUT/'source_data/normalization_validation.csv',index=False)
    # Exact baseline fit-path reproduction checks for both reused ensembles.
    for scheme in ['none','features_l2']:
        with np.load(OUT/'models'/scheme/'nmf_run_01.npz') as z:
            W=z['W'];R=z['dense_response']
        with np.load(OUT/'models'/scheme/'evaluation.npz') as z:D=z['dense_mt']
        np.testing.assert_allclose(np.einsum('sd,ud->su',D,W,optimize=True),R,rtol=1e-10,atol=1e-9)
    # L1/L2 equivalence is a test, not an assumption.
    factors=np.sum(raw_d,axis=1)/np.linalg.norm(raw_d,axis=1)
    pd.DataFrame(dict(**{k:evaluation['dense_headings'][:,i] for i,k in enumerate(['azimuth','elevation'])},
        L1_over_L2=factors)).to_csv(OUT/'source_data/L1_L2_ratio_by_heading.csv',index=False)
    config=dict(n_training=6000,n_features=9000,MT_shape=[15,15,8,5],components=64,seeds=list(range(12,26)),
        camera='calibrated90degree pinhole, retinal tangent velocities deg/s',depth_planes_m=s.c.base.DEPTH.tolist(),
        training_prior='existing uniform model headings, unchanged (uniform elevation angle, not uniform solid angle)',
        metadata_source=str(SOURCE/'models/NormUniformFlow/training_headings.npy'),
        training_translations_m_s=[3,6],training_rotations='same saved nuisance rotations',evaluation_translation_m_s=4,
        evaluation_rotation_rad_s=0,schemes=SCHEMES,both_order='columns over training stimuli FIRST, then rows over features',
        column_statistics='training data only, same saved gains applied to evaluation',
        divisive='x / sqrt(sigma^2 + mean(pool x^2)); exponent2; sigma=training median pool RMS',
        global_pool='all9000features',local_pool='40direction/speed channels per receptive field225pools',
        divisive_scope='mathematical diagnostic variants, not a fit to a particular biological normalization circuit',
        NMF=dict(solver='mu',init='random',max_iter=1400,tol=1e-4),
        FI_sigma_deg=7.5,neural_reference='same246kept Gu2006 visual neurons for all matched comparisons',
        readout='X @ W.T, NOT reconstruction coefficients; also export basis-row-L2 gain control',
        no_existing_outputs_modified=True)
    atomic_json(OUT/'CONFIGURATION.json',config)
    (OUT/'METHODS.txt').write_text(
        'CALIBRATED MT NORMALIZATION DIAGNOSTIC\n\nX has6000stimuli(rows) and9000features(columns).\n'
        'Features: each stimulus divided by its L1 or L2 norm across9000features.\n'
        'Stimuli: each feature divided by its training L1 or L2 norm across6000stimuli; static fitted gains at evaluation.\n'
        'Both: training-column scaling first, then per-stimulus normalization. This is one ordered pass, not iterative balancing.\n'
        'Divisive RMS: x/sqrt(sigma^2+mean_pool(x^2)); global9000or local40channel pools.\n'
        'Sigma is the median training pool RMS; these parameters are declared controls, not optimized for neural agreement.\n'
        'All9conditions share identical uniform-prior samples, camera, depths, MT tuning, seeds12..25 and64components.\n'
        'Existing none/L2features fits are reused after input/reprojection checks; all7other schemes are freshly trained.\n'
        'Each full ensemble has14runs=896units. Early progressive figures explicitly state run/unit counts.\n'
        'Tuning uses basis projections, native26vector-sum preferences, existing circularFWHM,7.5degreeFI tuning smoothing.\n'
        'Raw and basis-row-L2 readouts are both exported because factorization scale can influence activity/FI comparisons.\n'
        'Numerical warnings, iteration limits, reconstruction errors and fit seeds are recorded; no favorable runs selected.\n'
        'Model response units are not spikes/sec; activity curves are relative to their angular means.\n'
        'Neural means pool nonsimultaneously recorded neurons, not population trial fluctuations.\n'
        'Stage1 covers a fixed uniform prior to isolate normalization; it does not retrain macaque-prior or ICA variants.\n')
    print('PREPARED',flush=True)

WORKER_CACHE={}
def fit(job):
    scheme,run=job;folder=OUT/'models'/scheme;target=folder/f'nmf_run_{run+1:02d}.npz'
    if target.exists():return dict(scheme=scheme,run=run+1,reused=True)
    with threadpool_limits(2):
        if WORKER_CACHE.get('scheme')!=scheme:
            WORKER_CACHE.clear()
            with np.load(OUT/'source_data/training_normalization_parameters.npz') as z:stats={k:z[k] for k in z.files}
            WORKER_CACHE.update(scheme=scheme,X=transform(np.load(OUT/'source_data/raw_training_MT.npy',mmap_mode='r'),scheme,stats))
        X=WORKER_CACHE['X'];start=time.monotonic()
        model=NMF(n_components=64,init='random',random_state=12+run,solver='mu',max_iter=1400,tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');H=model.fit_transform(X)
        W=model.components_
        assert np.isfinite(W).all() and np.isfinite(H).all()
        with np.load(folder/'evaluation.npz') as z:
            N=z['native_mt'];D=z['dense_mt']
        nr=np.einsum('sd,ud->su',N,W,optimize=True);dr=np.einsum('sd,ud->su',D,W,optimize=True)
        assert np.isfinite(nr).all() and np.isfinite(dr).all()
        counts={}
        for w in caught:counts[str(w.message)]=counts.get(str(w.message),0)+1
        meta=dict(seed=12+run,run=run+1,scheme=scheme,iterations=int(model.n_iter_),iteration_limit=model.n_iter_>=1400,
            seconds=time.monotonic()-start,relative_reconstruction_error=float(model.reconstruction_err_/np.linalg.norm(X)),warning_counts=counts)
        temp=target.with_suffix('.temporary.npz')
        np.savez_compressed(temp,W=W,training_coefficients=H,native_response=nr,dense_response=dr,metadata=np.array(json.dumps(meta)))
        temp.replace(target)
        return meta

def metrics(cube,native_response,headings,az,el):
    dense=np.array([(a,e) for e in el for a in az]);R=cube.reshape(-1,cube.shape[-1])
    pa,pe=s.preferred_directions(headings,native_response)
    width=s.fwhm_beyeler_style(dense,R,width_method='preferred_el',fine_deg=.5,rectify=True,
        use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
    result=dict(native_response=native_response,dense_response=R,PD_az_plot_deg=pa,PD_el_plot_deg=pe,FWHM_width_deg=width)
    kw=dict(s.KW)
    for noise in ['const','poisson']:
        kw['noise_model']=noise
        result['FI_'+noise]=s.fisher_maps_from_matrix(R,az,el,**kw)['F_azimuth']
    for e in [0,45]:result['RDM'+str(e)]=squareform(pdist(cube[np.argmin(abs(el-e))],'cosine'))
    r=np.linalg.norm(cube[np.argmin(abs(el))]-native_response.mean(axis=0),axis=1)
    result['centroid_distance_el0']=r
    return result

def save(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=135,bbox_inches='tight')
    fig.savefig(OUT/'review'/f'{name}.png',dpi=40,bbox_inches='tight');plt.close(fig)

def render(runs):
    plt.rcParams.update({'font.family':'Helvetica','font.size':14,'axes.titleweight':'normal','axes.spines.top':False,
        'axes.spines.right':False,'axes.linewidth':1.5,'lines.linewidth':2.5,'svg.fonttype':'none'})
    with np.load(OUT/'models/none/evaluation.npz') as e:
        az=e['az_vals'];el=e['el_vals'];headings=e['native_headings']
    with np.load(SOURCE/'source_data/model_real_combined__Real_MSTd_fisher.npz') as z:real=z['X'].reshape(len(el),len(az),-1)
    rn=np.array([real[np.argmin(abs(el-ee)),np.argmin(abs(az-a))] for a,ee in headings])
    ref=metrics(real,rn,headings,az,el);data={};rows=[];fitrows=[]
    for scheme in SCHEMES:
        files=[OUT/'models'/scheme/f'nmf_run_{r+1:02d}.npz' for r in range(runs)]
        if not all(p.exists() for p in files):continue
        nr=[];dr=[];unitdr=[]
        with np.load(OUT/'models'/scheme/'evaluation.npz') as z:D=z['dense_mt']
        for p in files:
            with np.load(p) as z:
                W=z['W'];nr.append(z['native_response']);dr.append(z['dense_response'])
                unitdr.append(z['dense_response']/np.maximum(np.linalg.norm(W,axis=1),1e-12)[None,:])
                m=json.loads(str(z['metadata']));fitrows.append(dict(scheme=scheme,run=m.get('run'),iterations=m.get('iterations'),
                    seconds=m.get('seconds'),relative_reconstruction_error=m.get('relative_reconstruction_error'),iteration_limit=m.get('iterations',0)>=1400))
        R=np.hstack(dr).reshape(len(el),len(az),-1)
        d=metrics(R,np.hstack(nr),headings,az,el);d['basis_row_L2_dense_response']=np.hstack(unitdr)
        np.savez_compressed(OUT/'source_data'/f'{scheme}_population_{runs}runs.npz',**d,az_vals=az,el_vals=el,native_headings=headings)
        data[scheme]=d
    from manuscript_revision_statistics_20261121 import width_curve,rho
    frame=lambda d:pd.DataFrame({k:d[k] for k in ['PD_az_plot_deg','PD_el_plot_deg','FWHM_width_deg']})
    refw=width_curve(frame(ref),np.ones((1,len(ref['FWHM_width_deg']))))[0]
    i0=np.argmin(abs(el));i45=np.argmin(abs(el-45));fw=abs((az-90+180)%360-180)<=45;bw=abs((az-270+180)%360-180)<=45
    for scheme,d in [('MSTd_reference',ref)]+list(data.items()):
        R=d['dense_response'].reshape(len(el),len(az),-1);rr=d['centroid_distance_el0'];wr=width_curve(frame(d),np.ones((1,R.shape[-1])))[0]
        m=dict(scheme=scheme,n_runs=runs if scheme!='MSTd_reference' else np.nan,n_units=R.shape[-1],
            width_curve_rho=rho(wr,refw),centroid_FB_lateral_ratio=rr[[6,18]].mean()/rr[[0,12]].mean(),
            RDM0_rho=rho(d['RDM0'][np.triu_indices(24,1)],ref['RDM0'][np.triu_indices(24,1)]),
            RDM45_rho=rho(d['RDM45'][np.triu_indices(24,1)],ref['RDM45'][np.triu_indices(24,1)]))
        for mode in ['raw','equal_unit_mean','basis_row_L2']:
            if mode=='basis_row_L2' and scheme=='MSTd_reference':continue
            C=R if mode=='raw' else (R/np.maximum(R.mean(axis=(0,1),keepdims=True),1e-12) if mode=='equal_unit_mean' else d['basis_row_L2_dense_response'].reshape(R.shape))
            T=real if mode!='equal_unit_mean' else real/np.maximum(real.mean(axis=(0,1),keepdims=True),1e-12)
            a=C[i0].mean(axis=1);a/=a.mean();b=T[i0].mean(axis=1);b/=b.mean()
            m['activity_RMSE_'+mode]=np.sqrt(np.mean((a-b)**2))
        for noise in ['const','poisson']:
            F=d['FI_'+noise];m['FI_0_over_45_'+noise]=F[i0].max()/F[i45].max();m['FI_forward_backward_'+noise]=F[i0,fw].mean()/F[i0,bw].mean()
        rows.append(m)
    suffix='' if len(data)==len(SCHEMES) else f'_IN_PROGRESS_{len(data)}of{len(SCHEMES)}methods'
    pd.DataFrame(rows).to_csv(OUT/f'comparison_metrics_{runs}runs{suffix}.csv',index=False)
    pd.DataFrame(fitrows).to_csv(OUT/f'fit_quality_{runs}runs{suffix}.csv',index=False)
    status=[]
    for scheme,label in SCHEMES.items():
        count=sum((OUT/'models'/scheme/f'nmf_run_{i+1:02d}.npz').exists() for i in range(runs))
        status.append(dict(method=label,scheme=scheme,completed_runs=count,target_runs=runs,in_this_figure=scheme in data))
    pd.DataFrame(status).to_csv(OUT/f'figure_method_status_{runs}runs.csv',index=False)
    if not data:return
    fig,axes=plt.subplots(len(data),5,figsize=(24,4.1*len(data)),layout='constrained',squeeze=False)
    for row,(scheme,d) in enumerate(data.items()):
        a=axes[row];a[0].scatter(d['PD_az_plot_deg'],d['PD_el_plot_deg'],s=15,alpha=.45,edgecolors='none')
        a[0].set_ylabel(SCHEMES[scheme]+'\nPreferred elevation (deg)');a[0].set_ylim(-90,90)
        a[1].scatter(d['PD_az_plot_deg'],d['FWHM_width_deg'],s=15,alpha=.35,edgecolors='none')
        F=d['FI_const'];scale=F[[1,2,3]].max()
        for ee,ls in [(-45,'--'),(0,'-'),(45,':')]:a[2].plot(az,F[np.argmin(abs(el-ee))]/scale,ls=ls,label=f'{ee} deg')
        if row==0:a[2].legend(fontsize=11,loc='center')
        im=a[3].imshow(d['RDM0'],origin='lower',extent=[0,360,0,360],cmap='YlGnBu')
        colorbar=fig.colorbar(im,ax=a[3],shrink=.8);colorbar.set_label('Cosine distance',fontsize=12)
        r=d['centroid_distance_el0'];a[4].plot(az,r/r.mean(),label='Model')
        rr=ref['centroid_distance_el0'];a[4].plot(az,rr/rr.mean(),color='black',ls='--',label='MSTd')
        if row==0:a[4].legend(fontsize=11)
        for ax in a:ax.set_xlabel('Azimuth (deg)');ax.set_xticks([0,90,180,270,360]);ax.set_xlim(0,360)
    for ax,title in zip(axes[0],['Preferred headings','Tuning widths (deg)','FI (common elevation scale)','Cosine RDM at0deg','Relative centroid distance']):ax.set_title(title)
    fig.suptitle(f'{PRIOR_LABEL} calibrated MT: {runs} runs, {runs*64} units per scheme ({len(data)}/{len(SCHEMES)} schemes complete)',fontsize=23)
    save(fig,f'normalization_tuning_overview_{runs}runs{suffix}')
    fig,ax=plt.subplots(figsize=(13,7),layout='constrained')
    for scheme,d in data.items():
        R=d['dense_response'].reshape(len(el),len(az),-1);a=R[i0].mean(axis=1);ax.plot(az,a/a.mean(),label=SCHEMES[scheme])
    b=real[i0].mean(axis=1);ax.plot(az,b/b.mean(),color='black',lw=4,label='MSTd')
    ax.set(xlabel='Azimuth (deg)',ylabel='Mean activity / angular mean',title=f'Relative pooled activity: {runs} runs ({len(data)}/{len(SCHEMES)} methods complete)')
    ax.legend(loc='upper left',bbox_to_anchor=(1.02,1),frameon=False,fontsize=12);save(fig,f'normalization_activity_{runs}runs{suffix}')
    print('RENDERED',runs,'runs',flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--runs',type=int,default=14);parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--render-only',action='store_true');args=parser.parse_args()
    if not 1<=args.runs<=14:raise ValueError('runs must be1..14')
    with threadpool_limits(2):prepare()
    if args.prepare_only:return
    if args.render_only:
        with threadpool_limits(2):render(args.runs)
        return
    started=time.time();new=[k for k in SCHEMES if k not in ['none','features_l2']]
    # All schemes receive seed12first; progressive diagnostic figures precede full fits.
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        for stage,indices in [('pilot',[0]),('full',range(1,args.runs))]:
            jobs=[(scheme,i) for scheme in new for i in indices if not (OUT/'models'/scheme/f'nmf_run_{i+1:02d}.npz').exists()]
            for future in as_completed([pool.submit(fit,job) for job in jobs]):
                info=future.result();print('FIT',json.dumps(info),flush=True)
                done=sum((OUT/'models'/key/f'nmf_run_{i+1:02d}.npz').exists() for key in SCHEMES for i in range(args.runs))
                atomic_json(OUT/'STATUS.json',dict(state='training',completed=done,total=len(SCHEMES)*args.runs,last=info,elapsed_seconds=time.time()-started))
            if stage=='pilot':
                with threadpool_limits(2):render(1)
    with threadpool_limits(2):render(args.runs)
    atomic_json(OUT/'COMPLETE.json',dict(state='complete',schemes=len(SCHEMES),runs=args.runs,units_per_scheme=64*args.runs,
        new_fits=len(new)*args.runs,reused_fits=2*args.runs,elapsed_seconds=time.time()-started))
    atomic_json(OUT/'STATUS.json',dict(state='complete',completed=len(SCHEMES)*args.runs,total=len(SCHEMES)*args.runs))

if __name__=='__main__':main()
