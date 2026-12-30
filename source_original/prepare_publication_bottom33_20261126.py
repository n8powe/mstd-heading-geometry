"""Prepare and train missing bottom33/pinhole manuscript dependencies."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-pub33')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse,json,sys,time
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import train_calibrated_camera90_models_20261125 as c

ROOT=c.ROOT;OUT=ROOT/'publication_pinhole90_bottom33_20261126';MODELS=OUT/'models'
PRIOR=ROOT/'macaque_speed_elevation_prior_controls_20261125/bottom33_joint/pinhole90/MacaqueFlow'
MOVIE_SOURCE=ROOT/'final_figures_common_run_20260818/publication_quality_recent/reworked_manuscript_figures/image_sequence_v1_mt_20261021/motion_tuned_centered_retrained'
MOVIE=OUT/'image_sequence_models'

def link(source,target):
    if not target.exists():target.symlink_to(source.resolve(),target_is_directory=source.is_dir())

def prepare():
    OUT.mkdir(exist_ok=True);MODELS.mkdir(exist_ok=True)
    for key in ['NormUniformFlow','UnnormUniformFlow','NoiseFlow']:
        link(c.MASTER/'pinhole90'/key,MODELS/key)
    target=MODELS/'MacaqueFlow';target.mkdir(exist_ok=True)
    for path in PRIOR.glob('nmf_run_[0-9][0-9].npz'):link(path,target/path.name)
    for name in ['training_headings.npy','evaluation.npz']:link(PRIOR/name,target/name)
    assert len(list(target.glob('nmf_run_[0-9][0-9].npz')))==14
    (OUT/'CONFIGURATION.json').write_text(json.dumps(dict(camera='calibrated pinhole90',focal_pixels=7.5,principal_point=[7,7],
        MT_units='local retinal tangent degrees/s',macaque_prior='bottom33_joint',
        prior_source=str(PRIOR),observed_samples=2096,speed_cutoff_m_s=.5167102206132265,
        simulated_speeds='unchanged; behavioral speed only selects heading prior',
        algorithms=['NMF','ICA signed mixing projections','ICA positive-part mixing projections'],
        samples=6000,runs=14,components=64,FI_tuning_smooth_sigma_deg=10,
        FI_smoothing='circular Gaussian on tuning responses before derivatives',
        old_outputs_preserved=True),indent=2))

def setup_ica():c.OUT=MODELS;c.CAMERA='pinhole90'

def ica(job):
    setup_ica();return c.ica_job(('MacaqueFlow',job,2,2))

def train_ica():
    setup_ica()
    c.whiten_job(('MacaqueFlow',2))
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
        jobs=[pool.submit(ica,r) for r in range(14) if not (MODELS/'MacaqueFlow'/f'ica_run_{r+1:02d}.npz').exists()]
        for f in as_completed(jobs):print('ICA COMPLETE',f.result(),flush=True)
    (OUT/'ICA_COMPLETE.json').write_text(json.dumps(dict(fits=14,readouts=['signed','positive_mixing'])))

def train_movie(prior_label='bottom33_joint'):
    import run_speed_matched_movie_v1_mt as matched
    import run_image_sequence_v1_mt as base
    import simoncelli_heeger_movie_frontend as sh
    import speed_matched_movie_frontend as frontend
    from argparse import Namespace
    MOVIE.mkdir(exist_ok=True)
    config=json.loads((MOVIE_SOURCE/'configuration.json').read_text())
    config['macaque_prior']=prior_label;config['prior_source']=str(PRIOR)
    (MOVIE/'configuration.json').write_text(json.dumps(config,indent=2))
    for name in ['evaluation_means.npz','example_forward_stages.npz','frontend_protocol_source.npz','Uniform-L2']:
        link(MOVIE_SOURCE/name,MOVIE/name)
    target=MOVIE/'Macaque';target.mkdir(exist_ok=True)
    stimuli=pd.read_csv(MOVIE_SOURCE/'Uniform-L2/training_stimuli.csv').copy()
    meta=np.load(PRIOR/'training_headings.npy')
    assert len(stimuli)==len(meta)==6000
    stimuli['azimuth_deg']=meta[:,0];stimuli['elevation_deg']=meta[:,1]
    stimuli.to_csv(target/'training_stimuli.csv',index=False)
    args=Namespace(**config['training']);movie_config=sh.MovieConfig();model=matched.make_model()
    assert movie_config.fov_deg==90
    shape=(6000,matched.N_FEATURES);path=target/'training_mt.npy';progress=target/'training_progress.json'
    complete=target/'training_complete.json'
    if not complete.exists():
        X=np.load(path,mmap_mode='r+') if path.exists() else np.lib.format.open_memmap(path,mode='w+',dtype=float,shape=shape)
        start=json.loads(progress.read_text())['next_row'] if progress.exists() else 0
        for i in range(start,len(stimuli)):
            row=stimuli.iloc[i]
            movie=frontend.centered_movie(row.azimuth_deg,row.elevation_deg,row.speed,
                [row.rotation_x,row.rotation_y,row.rotation_z],seed=int(row.texture_seed),config=movie_config)
            X[i]=sh.mt_feature_vector(model,movie)
            if (i+1)%100==0:
                X.flush();progress.write_text(json.dumps(dict(next_row=i+1)))
                print('MOVIE FEATURES',i+1,'/6000',flush=True)
        assert np.isfinite(X).all() and np.min(X)>=0
        np.testing.assert_allclose(np.linalg.norm(X,axis=1),1,atol=1e-10)
        complete.write_text(json.dumps(dict(shape=shape,time_centered=True,prior='bottom33_joint')))
    with np.load(MOVIE/'evaluation_means.npz') as z:evaluation=z['mt_l2']
    response,logs=base.train(model,movie_config,'Macaque',MOVIE,evaluation,args,stimuli=stimuli)
    base.summaries(response,target)
    (OUT/'MOVIE_COMPLETE.json').write_text(json.dumps(dict(fits=len(logs),movies=6000,features=matched.N_FEATURES)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',choices=['prepare','ica','movie'],default='prepare');a=p.parse_args()
    with threadpool_limits(2):
        prepare()
        if a.task=='ica':train_ica()
        elif a.task=='movie':train_movie()
