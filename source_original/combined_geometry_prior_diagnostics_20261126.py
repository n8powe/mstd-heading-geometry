"""Consolidated diagnostics and matched heading-prior x normalization experiment.

New fits hold elevation, speed and rotation draws fixed; only azimuth prior differs.
Original diagnostic folders are linked, never moved or overwritten.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-combined-prior')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse,json,time,warnings
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits
import mt_normalization_schemes_diagnostic_20261126 as d

ROOT=d.ROOT;OUT=ROOT/'model_geometry_diagnostics_combined_20261126'
PRIORS={'uniform':'Uniform azimuth, matched elevation','macaque':'Macaque-statistics'}
CURRENT=None;CACHE={}

def prior_folder(prior):return OUT/'04_matched_prior_normalization'/prior

def link(source,target):
    if not target.exists():target.symlink_to(source.resolve(),target_is_directory=source.is_dir())

def consolidate():
    OUT.mkdir(exist_ok=True)
    for name,source in [('01_normalization_uniform_reference','calibrated_mt_normalization_schemes_diagnostic_20261126'),
                        ('02_depth_reference','depth_geometry_tuning_diagnostic_20261126'),
                        ('03_speed_reference','translation_speed_tuning_sensitivity_20261126')]:
        link(ROOT/source,OUT/name)
    for name in ['04_matched_prior_normalization','05_prior_normalization_depth_speed_interactions','figures']:
        (OUT/name).mkdir(exist_ok=True)
    for name,source in [('normalization_uniform_reference',ROOT/'calibrated_mt_normalization_schemes_diagnostic_20261126/figures'),
                        ('depth_reference',ROOT/'depth_geometry_tuning_diagnostic_20261126/figures'),
                        ('speed_reference',ROOT/'translation_speed_tuning_sensitivity_20261126/figures'),
                        ('speed_32mps_reference',ROOT/'translation_speed_tuning_sensitivity_20261126/extended_32mps/figures')]:
        link(source,OUT/'figures'/name)
    (OUT/'README.txt').write_text(
        'COMBINED MODEL GEOMETRY DIAGNOSTICS\n\n'
        '01_normalization_uniform_reference: completed9scheme comparison, original uniform-elevation-angle prior.\n'
        '02_depth_reference: completed fixed-weight depth tests, including the current macaque model.\n'
        '03_speed_reference: completed speed sweep through32m/s, including the current macaque model.\n'
        'These are directory links to preserve original paths and avoid duplicating large datasets.\n\n'
        '04_matched_prior_normalization: NEW controlled uniform versus macaque azimuth prior,9normalization schemes.\n'
        'Both use exactly the SAME6000elevation/speed/rotation samples; elevation is uniform solid angle.\n'
        'Original uniform references used uniform elevation angle; they are not the matched control.\n'
        'Macaque azimuths use the current bottom33%speed wrapped Gaussian KDE,10deg bandwidth.\n'
        '14seeds x64components=896units per cell. The14matching macaque L2feature fits are verified/reused.\n'
        'All other238fits are fresh. Full9000dim calibrated MT,6000training samples, MU NMF as before.\n'
        '05_prior_normalization_depth_speed_interactions: evaluates those18ensembles across17conditions.\n'
        'Nine speeds0.125..32m/s at baseline depth, plus8alternative depth layouts at4m/s.\n'
        'This is prior x normalization x speed AND prior x normalization x depth; speed/depth are not fully crossed.\n'
        'Weights and fitted normalization statistics stay fixed across evaluation conditions.\n'
        'Columns/divisive semisaturation are fitted separately on each prior training set (training-only statistics).\n'
        'Prior contrasts therefore include adaptation of the learned normalizer when applicable.\n'
        'Native26vector-sum preferences,7.5degreeFI tuning smoothing, constant and Poisson FI, matched246Gu2006reference.\n'
        'Source responses, metrics and paired14seed bootstrap contrasts are saved. No favorable seeds selected.\n'
        'Figures export asPDF/SVG/PNG; incomplete exports explicitly sayIN_PROGRESS.\n'
        'STATUS.json reports training/evaluation state; COMPLETE.json appears only after all analyses validate.\n'
        'Training Hcoefficients are not duplicated for new fits; W, evaluation responses and fit metadata are saved.\n'
        'Run: python3 common_run_scripts/combined_geometry_prior_diagnostics_20261126.py --workers3\n')

def prepare():
    consolidate()
    macaque=np.load(d.SOURCE/'models/MacaqueFlow/training_headings.npy')
    uniform=macaque.copy();uniform[:,0]=np.load(d.SOURCE/'models/NormUniformFlow/training_headings.npy')[:,0]
    np.testing.assert_array_equal(uniform[:,1:],macaque[:,1:])
    assert not np.array_equal(uniform[:,0],macaque[:,0])
    meta_by_prior={'uniform':uniform,'macaque':macaque}
    cam=d.s.c.CalibratedCamera('pinhole90')
    with np.load(d.SOURCE/'models/UnnormUniformFlow/evaluation.npz') as z:
        evaluation={k:z[k] for k in ['native_headings','dense_headings','az_vals','el_vals']}
        N=z['native_mt'];D=z['dense_mt']
    for prior,meta in meta_by_prior.items():
        folder=prior_folder(prior)
        for p in [folder,folder/'models',folder/'source_data',folder/'figures',folder/'review']:p.mkdir(exist_ok=True)
        np.save(folder/'source_data/training_headings.npy',meta)
        path=folder/'source_data/raw_training_MT.npy'
        if not path.exists():
            temporary=path.with_name('raw_training_MT.temporary.npy')
            X=np.lib.format.open_memmap(temporary,mode='w+',dtype=np.float64,shape=(6000,9000))
            for start in range(0,6000,100):
                F=np.array([cam(a,e,m,w) for a,e,m,*w in meta[start:start+100]])
                X[start:start+len(F)]=d.s.c.calibration.mt_batch(F).reshape(len(F),9000)
            X.flush();del X;temporary.replace(path)
        X=np.load(path,mmap_mode='r');assert np.isfinite(X).all()
        rms=np.sqrt(np.mean(X.reshape(-1,225,40)**2,axis=2))
        stats=dict(column_l1=np.maximum(X.sum(axis=0),1e-12),column_l2=np.maximum(np.linalg.norm(X,axis=0),1e-12),
            sigma_global=np.array(np.median(np.sqrt(np.mean(X**2,axis=1)))),sigma_local=np.maximum(np.median(rms,axis=0),1e-12))
        np.savez_compressed(folder/'source_data/training_normalization_parameters.npz',**stats)
        for scheme in d.SCHEMES:
            p=folder/'models'/scheme;p.mkdir(exist_ok=True)
            n=d.transform(N,scheme,stats);dd=d.transform(D,scheme,stats)
            np.savez_compressed(p/'evaluation.npz',**evaluation,native_mt=n,dense_mt=dd)
            if prior=='macaque' and scheme=='features_l2':
                with np.load(d.SOURCE/'models/MacaqueFlow/evaluation.npz') as z:
                    np.testing.assert_allclose(n,z['native_mt'],rtol=1e-10,atol=1e-10)
                    np.testing.assert_allclose(dd,z['dense_mt'],rtol=1e-10,atol=1e-10)
                for i in range(14):
                    source=d.SOURCE/'models/MacaqueFlow'/f'nmf_run_{i+1:02d}.npz'
                    link(source,p/source.name)
                    with np.load(source) as z:
                        np.testing.assert_allclose(np.einsum('sd,ud->su',dd,z['W'],optimize=True),z['dense_response'],rtol=1e-10,atol=1e-9)
        del X,rms
        link(folder/'figures',OUT/'figures'/f'matched_{prior}_normalization')
        print('PREPARED',prior,flush=True)
    d.atomic_json(OUT/'MATCHING_VALIDATION.json',dict(only_azimuth_differs=True,n_training=6000,
        identical_elevation_speed_rotation_draws=True,elevation='uniform solid angle in both groups',
        normalization_statistics='fit on each prior training set only',macaque_L2_all14_reprojections_verified=True))
    d.atomic_json(OUT/'CONFIGURATION.json',dict(priors=PRIORS,schemes=d.SCHEMES,runs=14,components=64,n_train=6000,
        n_features=9000,fresh_fits=238,reused_fits=14,eval_conditions=17,
        prior_bandwidth_deg=10,prior_speed_subset_percent=33,FI_sigma_deg=7.5,
        NMF=dict(solver='mu',init='random',max_iter=1400,tol=1e-4,seeds=list(range(12,26))),
        calibrated_MT=True,reference_uniform_elevation_differs=True))

def fit(job):
    prior,scheme,run=job;folder=prior_folder(prior)/'models'/scheme;target=folder/f'nmf_run_{run+1:02d}.npz'
    if target.exists():return dict(prior=prior,scheme=scheme,run=run+1,reused=True)
    with threadpool_limits(2):
        cachekey=(prior,scheme)
        if CACHE.get('key')!=cachekey:
            CACHE.clear()
            with np.load(prior_folder(prior)/'source_data/training_normalization_parameters.npz') as z:stats={k:z[k] for k in z.files}
            X=d.transform(np.load(prior_folder(prior)/'source_data/raw_training_MT.npy',mmap_mode='r'),scheme,stats)
            CACHE.update(key=cachekey,X=X)
        X=CACHE['X'];start=time.monotonic()
        model=NMF(n_components=64,init='random',random_state=12+run,solver='mu',max_iter=1400,tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');H=model.fit_transform(X)
        W=model.components_;assert np.isfinite(W).all() and np.isfinite(H).all()
        with np.load(folder/'evaluation.npz') as z:
            nr=np.einsum('sd,ud->su',z['native_mt'],W,optimize=True)
            dr=np.einsum('sd,ud->su',z['dense_mt'],W,optimize=True)
        assert np.isfinite(nr).all() and np.isfinite(dr).all()
        warningcounts={}
        for w in caught:warningcounts[str(w.message)]=warningcounts.get(str(w.message),0)+1
        info=dict(prior=prior,scheme=scheme,seed=12+run,run=run+1,iterations=int(model.n_iter_),
            iteration_limit=bool(model.n_iter_>=1400),seconds=time.monotonic()-start,
            relative_reconstruction_error=float(model.reconstruction_err_/np.linalg.norm(X)),warning_counts=warningcounts)
        temp=target.with_suffix('.temporary.npz')
        np.savez_compressed(temp,W=W,native_response=nr,dense_response=dr,metadata=np.array(json.dumps(info)));temp.replace(target)
        return info

def configure(prior):
    d.OUT=prior_folder(prior);d.PRIOR_LABEL=PRIORS[prior]

def count_fits():
    return sum((prior_folder(p)/'models'/s/f'nmf_run_{r+1:02d}.npz').exists() for p in PRIORS for s in d.SCHEMES for r in range(14))

def train(workers):
    start=time.time()
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for phase,runs in [('pilot',[0]),('full',range(1,14))]:
            jobs=[(p,s,r) for s in d.SCHEMES for p in PRIORS for r in runs
                  if not (prior_folder(p)/'models'/s/f'nmf_run_{r+1:02d}.npz').exists()]
            for future in as_completed([pool.submit(fit,job) for job in jobs]):
                info=future.result();print('FIT',json.dumps(info),flush=True)
                d.atomic_json(OUT/'STATUS.json',dict(state='training',fits_complete=count_fits(),fits_total=252,
                    fresh_total=238,last=info,elapsed_seconds=time.time()-start))
            for prior in PRIORS:
                configure(prior)
                with threadpool_limits(2):d.render(1 if phase=='pilot' else 14)
    d.atomic_json(OUT/'TRAINING_COMPLETE.json',dict(fits=count_fits(),fresh=238,reused=14))

def analyze():
    import combined_geometry_prior_interactions_20261126 as interactions
    for prior in PRIORS:
        configure(prior)
        import mt_normalization_schemes_uncertainty_20261126 as uncertainty
        with threadpool_limits(2):uncertainty.main()
    d.atomic_json(OUT/'STATUS.json',dict(state='evaluating depth and speed interactions',fits_complete=252,fits_total=252))
    with threadpool_limits(2):interactions.main()
    d.atomic_json(OUT/'COMPLETE.json',dict(state='complete',fits=252,prior_normalization_cells=18,conditions_per_cell=17))
    d.atomic_json(OUT/'STATUS.json',dict(state='complete',fits_complete=252,fits_total=252))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--analyze-only',action='store_true');args=parser.parse_args()
    consolidate()
    try:
        if not args.analyze_only:
            d.atomic_json(OUT/'STATUS.json',dict(state='preparing matched datasets',fits_total=252))
            with threadpool_limits(2):prepare()
            if args.prepare_only:return
            train(args.workers)
        analyze()
    except Exception as error:
        d.atomic_json(OUT/'ERROR.json',dict(error_type=type(error).__name__,message=str(error)))
        d.atomic_json(OUT/'STATUS.json',dict(state='error',message=str(error)));raise

if __name__=='__main__':main()
