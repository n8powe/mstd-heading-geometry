"""Matched0.5–8m/s training extension; old outputs unchanged; RAM-only MT matrices."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-broad-training-speeds')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json,time,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits
import combined_geometry_prior_diagnostics_20261126 as study

d=study.d;OLD=study.OUT;OUT=OLD/'07_training_speed_0p5_8_mps';CACHE={}
TRAINING_RANGE=[.5,8.]
TRAINING_DISTRIBUTION='uniform linear'

def configure(prior=None):
    study.OUT=OUT
    if prior is not None:
        d.OUT=study.prior_folder(prior);d.PRIOR_LABEL=study.PRIORS[prior]+f' (training {TRAINING_RANGE[0]:g}–{TRAINING_RANGE[1]:g} m/s)'

def batches(meta):
    camera=d.s.c.CalibratedCamera('pinhole90')
    for start in range(0,len(meta),100):
        F=np.array([camera(a,e,m,w) for a,e,m,*w in meta[start:start+100]])
        yield start,F,d.s.c.calibration.mt_batch(F).reshape(len(F),9000)

def profile(meta,check_original=None):
    total=np.zeros(9000);squared=np.zeros(9000);maximum=np.zeros(9000);rms=[];global_rms=[]
    edges=np.geomspace(1e-3,1e3,81);hist=np.zeros(80,dtype=np.int64);inrange=0;positions=0
    for start,F,X in batches(meta):
        if start==0 and check_original is not None:
            np.testing.assert_allclose(X,np.load(check_original,mmap_mode='r')[:len(X)],rtol=1e-12,atol=1e-10)
        total+=X.sum(axis=0);squared+=(X**2).sum(axis=0);maximum=np.maximum(maximum,X.max(axis=0))
        local=np.sqrt(np.mean(X.reshape(-1,225,40)**2,axis=2));rms.append(local)
        global_rms.extend(np.sqrt(np.mean(X**2,axis=1)))
        speed=np.linalg.norm(F,axis=-1).ravel();hist+=np.histogram(speed,edges)[0]
        inrange+=np.sum((speed>=2)&(speed<=32));positions+=len(speed)
    n=len(meta);variance=np.maximum(squared/n-(total/n)**2,0)
    stats=dict(column_l1=np.maximum(total,1e-12),column_l2=np.maximum(np.sqrt(squared),1e-12),
        sigma_global=np.array(np.median(global_rms)),sigma_local=np.maximum(np.median(np.vstack(rms),axis=0),1e-12))
    channel_power=squared.reshape(225,8,5).sum(axis=(0,1))
    result=dict(mean_response=total/n,mean_squared_response=squared/n,feature_variance=variance,
        feature_maximum=maximum,speed_histogram_edges=edges,speed_histogram_counts=hist,
        speed_channel_power_fraction=channel_power/channel_power.sum(),
        positions=np.array(positions),fraction_retinal_speeds_2_to_32=np.array(inrange/positions),
        effective_features_variance=np.array(variance.sum()**2/np.sum(variance**2)),
        fraction_features_ever_half_peak=np.array(np.mean(maximum>=.5*np.exp(3.5))))
    return stats,result

def prepare():
    configure()
    for p in [OUT,OUT/'04_matched_prior_normalization',OUT/'05_prior_normalization_depth_speed_interactions',OUT/'figures',OUT/'source_data']:
        p.mkdir(parents=True,exist_ok=True)
    utilization=[]
    with np.load(d.SOURCE/'models/UnnormUniformFlow/evaluation.npz') as z:
        evaluation={k:z[k] for k in ['native_headings','dense_headings','az_vals','el_vals']};N=z['native_mt'];D=z['dense_mt']
    for prior in study.PRIORS:
        oldfolder=OLD/'04_matched_prior_normalization'/prior
        oldmeta=np.load(oldfolder/'source_data/training_headings.npy')
        q=(oldmeta[:,2]-3)/3;assert np.all((q>=0)&(q<=1))
        meta=oldmeta.copy();meta[:,2]=.5+7.5*q
        np.testing.assert_array_equal(meta[:,:2],oldmeta[:,:2]);np.testing.assert_array_equal(meta[:,3:],oldmeta[:,3:])
        folder=study.prior_folder(prior)
        for p in [folder,folder/'models',folder/'figures',folder/'source_data',folder/'review']:p.mkdir(exist_ok=True)
        np.save(folder/'source_data/training_headings.npy',meta)
        statsfile=folder/'source_data/training_normalization_parameters.npz'
        if not statsfile.exists():
            stats,wide=profile(meta)
            _,narrow=profile(oldmeta,check_original=oldfolder/'source_data/raw_training_MT.npy')
            np.savez_compressed(statsfile,**stats)
            for name,values in [('wide',wide),('narrow',narrow)]:np.savez_compressed(folder/'source_data'/f'MT_utilization_{name}.npz',**values)
        with np.load(statsfile) as z:stats={k:z[k] for k in z.files}
        for name in ['wide','narrow']:
            with np.load(folder/'source_data'/f'MT_utilization_{name}.npz') as z:
                utilization.append(dict(prior=prior,training_range=name,
                    fraction_retinal_speeds_2_to_32=float(z['fraction_retinal_speeds_2_to_32']),
                    effective_features_variance=float(z['effective_features_variance']),
                    fraction_features_ever_half_peak=float(z['fraction_features_ever_half_peak'])))
        for scheme in d.SCHEMES:
            p=folder/'models'/scheme;p.mkdir(exist_ok=True)
            np.savez_compressed(p/'evaluation.npz',**evaluation,native_mt=d.transform(N,scheme,stats),dense_mt=d.transform(D,scheme,stats))
        study.link(folder/'figures',OUT/'figures'/f'{prior}_normalization')
        print('PREPARED',prior,flush=True)
    U=np.load(study.prior_folder('uniform')/'source_data/training_headings.npy')
    M=np.load(study.prior_folder('macaque')/'source_data/training_headings.npy')
    np.testing.assert_array_equal(U[:,1:],M[:,1:])
    pd.DataFrame(utilization).to_csv(OUT/'source_data/MT_utilization_narrow_vs_wide.csv',index=False)
    d.atomic_json(OUT/'CONFIGURATION.json',dict(training_translation_m_s=[.5,8],distribution='uniform in linear speed, via original matched speed quantiles',
        original_range_m_s=[3,6],n_train=6000,priors=study.PRIORS,schemes=d.SCHEMES,runs=14,units_per_run=64,new_fits=252,
        matched_heading_elevation_rotation_seeds=True,only_speed_column_changed=True,raw_training_storage='regenerated in RAM,not saved',
        MT='same calibrated9000dimensional frontend',training_normalizers='re-estimated from broad-speed training data only',
        objective='same nonnegative factorization and basis-projection readout',FI_sigma_deg=7.5))
    (OUT/'README.txt').write_text(
        'BROADER TRAINING SPEEDS:0.5–8m/s\n\nAll252fits are NEW (9normalizations x2matched priors x14seeds).\n'
        'Every saved heading/elevation/rotation draw and NMF seed is unchanged relative to the3–6m/s matched study.\n'
        'Only translation magnitude changes,using the same uniform quantile transformed to0.5–8m/s.\n'
        'The speed change affects translation; the existing small rotation draws are retained unchanged.\n'
        'MT parameters,camera and depths are unchanged. Training-fitted normalization parameters are recomputed.\n'
        'No training matrices are duplicated on disk; workers regenerate exact float64inputs in RAM.\n'
        'MT utilization diagnostics are available before fitting completes. Effective feature count is the participation\n'
        'ratio of marginal feature variances,NOT covariance rank or a claim about latent dimensionality.\n'
        'Model plots,neural comparisons,depth/speed tests and summary figures generate after full fits.\n'
        'RDMs remain cosine distances:light yellow=small distance,dark blue=large distance;diagonal=0.\n'
        'Existing3–6m/smodels and figures are preserved. STATUS.json records progress.\n')
    utilization_figure()

def utilization_figure():
    plt.rcParams.update({'font.family':'Helvetica','font.size':16,'axes.titleweight':'normal','axes.spines.top':False,
        'axes.spines.right':False,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,2,figsize=(18,12),layout='constrained')
    for row,prior in enumerate(study.PRIORS):
        for range_name,color,label,offset in [('narrow','#666666','Training3–6m/s',-.18),('wide','#d95f02','Training0.5–8m/s',.18)]:
            with np.load(study.prior_folder(prior)/'source_data'/f'MT_utilization_{range_name}.npz') as z:
                edges=z['speed_histogram_edges'];hist=z['speed_histogram_counts'];centers=np.sqrt(edges[1:]*edges[:-1])
                axes[row,0].plot(centers,hist/hist.sum(),color=color,lw=3,label=label)
                axes[row,1].bar(np.arange(5)+offset,z['speed_channel_power_fraction'],width=.34,color=color,label=label)
        axes[row,0].set(xscale='log',xlim=(.01,200),xlabel='Retinal speed (deg/s)',ylabel='Fraction per log-speed bin',title=study.PRIORS[prior])
        axes[row,1].set(xticks=np.arange(5),xticklabels=[2,4,8,16,32],xlabel='MT preferred speed (deg/s)',ylabel='Fraction of squared MT activity',title='Speed-channel recruitment')
    axes[0,0].legend(frameon=False,fontsize=13)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'figures'/('MT_training_speed_coverage_narrow_vs_wide.'+ext),dpi=160,bbox_inches='tight')
    plt.close(fig)

def fit(job):
    configure();prior,scheme,run=job;folder=study.prior_folder(prior)/'models'/scheme;target=folder/f'nmf_run_{run+1:02d}.npz'
    if target.exists():return dict(prior=prior,scheme=scheme,run=run+1,reused=True)
    with threadpool_limits(2):
        key=(prior,scheme)
        if CACHE.get('key')!=key:
            CACHE.clear();meta=np.load(study.prior_folder(prior)/'source_data/training_headings.npy')
            X=np.empty((6000,9000),dtype=np.float64)
            for start,F,batch in batches(meta):X[start:start+len(batch)]=batch
            with np.load(study.prior_folder(prior)/'source_data/training_normalization_parameters.npz') as z:stats={k:z[k] for k in z.files}
            transformed=d.transform(X,scheme,stats);del X;CACHE.update(key=key,X=transformed)
        X=CACHE['X'];start=time.monotonic()
        model=NMF(n_components=64,init='random',random_state=12+run,solver='mu',max_iter=1400,tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');H=model.fit_transform(X)
        W=model.components_;assert np.isfinite(W).all() and np.isfinite(H).all()
        with np.load(folder/'evaluation.npz') as z:
            nr=np.einsum('sd,ud->su',z['native_mt'],W,optimize=True);dr=np.einsum('sd,ud->su',z['dense_mt'],W,optimize=True)
        assert np.isfinite(nr).all() and np.isfinite(dr).all()
        warningcounts={}
        for w in caught:warningcounts[str(w.message)]=warningcounts.get(str(w.message),0)+1
        info=dict(prior=prior,scheme=scheme,run=run+1,seed=12+run,training_speed_range=TRAINING_RANGE,
            training_speed_distribution=TRAINING_DISTRIBUTION,iterations=int(model.n_iter_),
            iteration_limit=bool(model.n_iter_>=1400),seconds=time.monotonic()-start,
            relative_reconstruction_error=float(model.reconstruction_err_/np.linalg.norm(X)),warning_counts=warningcounts)
        temp=target.with_suffix('.temporary.npz');np.savez_compressed(temp,W=W,native_response=nr,dense_response=dr,metadata=np.array(json.dumps(info)));temp.replace(target)
        return info

def train(workers):
    start=time.time()
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for phase,indices in [('pilot',[0]),('full',range(1,14))]:
            jobs=[(p,s,i) for s in d.SCHEMES for p in study.PRIORS for i in indices
                  if not (study.prior_folder(p)/'models'/s/f'nmf_run_{i+1:02d}.npz').exists()]
            for future in as_completed([pool.submit(fit,job) for job in jobs]):
                info=future.result();print('FIT',json.dumps(info),flush=True)
                d.atomic_json(OUT/'STATUS.json',dict(state='training',fits_complete=study.count_fits(),fits_total=252,last=info,elapsed_seconds=time.time()-start))
            for prior in study.PRIORS:
                configure(prior)
                with threadpool_limits(2):d.render(1 if phase=='pilot' else 14)
    d.atomic_json(OUT/'TRAINING_COMPLETE.json',dict(fits=252,new_fits=252))

def compare_ranges():
    frames=[]
    for prior in study.PRIORS:
        for range_name,root in [('3–6m/s',OLD),('0.5–8m/s',OUT)]:
            q=pd.read_csv(root/'04_matched_prior_normalization'/prior/'comparison_metrics_14runs.csv')
            q['prior']=prior;q['training_speed_range']=range_name;frames.append(q)
    table=pd.concat(frames,ignore_index=True);table.to_csv(OUT/'training_speed_range_model_comparisons.csv',index=False)
    metrics=['width_curve_rho','RDM0_rho','activity_RMSE_raw','FI_0_over_45_const','FI_0_over_45_poisson','centroid_FB_lateral_ratio']
    fig,axes=plt.subplots(2,3,figsize=(25,15),layout='constrained')
    for ax,metric in zip(axes.ravel(),metrics):
        for prior,color in [('uniform','#2878a0'),('macaque','#d95f02')]:
            for range_name,ls in [('3–6m/s','--'),('0.5–8m/s','-')]:
                q=table[(table.prior==prior)&(table.training_speed_range==range_name)&(table.scheme!='MSTd_reference')].set_index('scheme').loc[list(d.SCHEMES)]
                ax.plot(range(9),q[metric],color=color,ls=ls,marker='o',label=study.PRIORS[prior]+', '+range_name)
        ax.set(title=metric.replace('_',' '),xticks=range(9),xticklabels=list(d.SCHEMES.values()));ax.tick_params(axis='x',rotation=65,labelsize=10)
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=2,frameon=False,fontsize=13)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'figures'/('training_speed_range_model_comparisons.'+ext),dpi=150,bbox_inches='tight')
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=3);parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    OUT.mkdir(exist_ok=True);configure()
    try:
        d.atomic_json(OUT/'STATUS.json',dict(state='preparing broader training-speed control',fits_total=252))
        with threadpool_limits(2):prepare()
        if args.prepare_only:return
        train(args.workers);configure();study.analyze()
        with threadpool_limits(1):
            compare_ranges()
            import curate_geometry_diagnostics_for_xuexin_20261126 as curated
            curated.setup();curated.camera_figure();curated.finish()
            import export_combined_diagnostic_model_results_20261126 as export
            export.main()
        d.atomic_json(OUT/'FULL_EXPORT_COMPLETE.json',dict(state='complete',training_translation_range=[.5,8],new_fits=252))
    except Exception as error:
        d.atomic_json(OUT/'ERROR.json',dict(error_type=type(error).__name__,message=str(error)))
        d.atomic_json(OUT/'STATUS.json',dict(state='error',message=str(error)));raise

if __name__=='__main__':main()
