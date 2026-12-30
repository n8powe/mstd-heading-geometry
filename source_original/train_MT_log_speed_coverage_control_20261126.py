"""Focused four-cell log-uniform speed control covering all five MT speed peaks."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-log-speed-training')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import argparse,json
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import broaden_MT_training_speeds_20261126 as b

d=b.d;study=b.study;OLD=b.OLD;OUT=OLD/'08_training_log_speed_0p125_8_mps'
SCHEMES={'none':'No normalization','features_l2':'L2 over features'}

def configure(prior=None):
    b.OUT=OUT;b.TRAINING_RANGE=[.125,8.];b.TRAINING_DISTRIBUTION='loguniform'
    b.configure(prior);d.SCHEMES=SCHEMES.copy()

def prepare():
    configure()
    for p in [OUT,OUT/'04_matched_prior_normalization',OUT/'figures',OUT/'source_data']:p.mkdir(parents=True,exist_ok=True)
    with np.load(d.SOURCE/'models/UnnormUniformFlow/evaluation.npz') as z:
        grids={k:z[k] for k in ['native_headings','dense_headings','az_vals','el_vals']};N=z['native_mt'];D=z['dense_mt']
    for prior in study.PRIORS:
        folder=study.prior_folder(prior)
        for p in [folder,folder/'models',folder/'figures',folder/'source_data',folder/'review']:p.mkdir(exist_ok=True)
        old=np.load(OLD/'04_matched_prior_normalization'/prior/'source_data/training_headings.npy')
        q=(old[:,2]-3)/3;meta=old.copy();meta[:,2]=.125*64**q
        np.testing.assert_array_equal(meta[:,:2],old[:,:2]);np.testing.assert_array_equal(meta[:,3:],old[:,3:])
        np.save(folder/'source_data/training_headings.npy',meta)
        path=folder/'source_data/training_normalization_parameters.npz'
        if not path.exists():
            stats,profile=b.profile(meta);np.savez_compressed(path,**stats)
            np.savez_compressed(folder/'source_data/MT_utilization_log_speed.npz',**profile)
        with np.load(path) as z:stats={k:z[k] for k in z.files}
        for scheme in SCHEMES:
            target=folder/'models'/scheme;target.mkdir(exist_ok=True)
            np.savez_compressed(target/'evaluation.npz',**grids,native_mt=d.transform(N,scheme,stats),dense_mt=d.transform(D,scheme,stats))
        study.link(folder/'figures',OUT/'figures'/prior)
    U=np.load(study.prior_folder('uniform')/'source_data/training_headings.npy')
    M=np.load(study.prior_folder('macaque')/'source_data/training_headings.npy')
    np.testing.assert_array_equal(U[:,1:],M[:,1:])
    d.atomic_json(OUT/'CONFIGURATION.json',dict(speed_range_m_s=[.125,8],speed_distribution='loguniform',n_train=6000,
        priors=study.PRIORS,normalizations=SCHEMES,runs=14,units_per_run=64,new_fits=56,
        headings_elevations_rotations_and_seed_pairs_unchanged=True,raw_training_matrices='regenerated in RAM',
        selection_reason='measured1.94–48.40deg/s5–95percentbands include2,4,8,16,32deg/spreferredspeeds',
        MT_kernel_parameters_unchanged=True))
    (OUT/'README.txt').write_text(
        'FOCUSED RETINAL-SPEED COVERAGE CONTROL\n\n'
        'Log-uniform translation speeds0.125–8m/s; retained camera/depths/heading/elevation/rotation draws.\n'
        'Measured training5–95%retinal-speed bands approximately2–48deg/s include all five preferred-speed peaks.\n'
        'Two priors x unnormalized/L2feature population normalization x14seeds=56fresh fits (896units per cell).\n'
        'This is a focused control,not a replacement for or completion of the9method linear-speed sweep.\n'
        'The original calibration figure band is a fixed4m/s evaluation; training bands are separately measured.\n'
        'No numerical rescaling is applied to force percentile coverage; the stimulus-speed sampling policy changes.\n'
        'Original small rotations remain unchanged. Slower translation changes translation/rotation balance.\n'
        'All figures/analyses are new outputs; existing linear-speed fits continue independently.\n'
        'RDMs are cosine distances,zero=identical;dark blue=larger distance.\n')

def fit(job):
    configure();return b.fit(job)

def count():
    return sum((study.prior_folder(p)/'models'/s/f'nmf_run_{i+1:02d}.npz').exists() for p in study.PRIORS for s in SCHEMES for i in range(14))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    try:
        d.atomic_json(OUT/'STATUS.json',dict(state='preparing',fits_total=56))
        with threadpool_limits(1):prepare()
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
            for phase,indices in [('pilot',[0]),('full',range(1,14))]:
                jobs=[(p,s,i) for s in SCHEMES for p in study.PRIORS for i in indices
                      if not (study.prior_folder(p)/'models'/s/f'nmf_run_{i+1:02d}.npz').exists()]
                for future in as_completed([pool.submit(fit,job) for job in jobs]):
                    info=future.result();print('FIT',json.dumps(info),flush=True)
                    d.atomic_json(OUT/'STATUS.json',dict(state='training',fits_complete=count(),fits_total=56,last=info))
                for prior in study.PRIORS:
                    configure(prior)
                    with threadpool_limits(1):d.render(1 if phase=='pilot' else 14)
        for prior in study.PRIORS:
            configure(prior)
            import mt_normalization_schemes_uncertainty_20261126 as uncertainty
            with threadpool_limits(1):uncertainty.main()
        frames=[]
        for prior in study.PRIORS:
            q=pd.read_csv(study.prior_folder(prior)/'comparison_metrics_14runs.csv');q['prior']=prior;q['training_policy']='log_uniform_0p125_8';frames.append(q)
            q=pd.read_csv(OLD/'04_matched_prior_normalization'/prior/'comparison_metrics_14runs.csv')
            q=q[q.scheme.isin(list(SCHEMES)+['MSTd_reference'])].copy();q['prior']=prior;q['training_policy']='linear_3_6';frames.append(q)
        pd.concat(frames,ignore_index=True).to_csv(OUT/'model_comparison_log_speed_vs_original.csv',index=False)
        d.atomic_json(OUT/'COMPLETE.json',dict(fits=56,ensembles=4,units_per_ensemble=896))
        d.atomic_json(OUT/'STATUS.json',dict(state='complete',fits_complete=56,fits_total=56))
    except Exception as error:
        d.atomic_json(OUT/'ERROR.json',dict(error_type=type(error).__name__,message=str(error)));raise

if __name__=='__main__':main()
