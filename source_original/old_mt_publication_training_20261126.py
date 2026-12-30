"""Fresh manuscript ensembles with the pre-angular-calibration Beyeler MT path."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-old-mt')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse,json,time,subprocess,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
from threadpoolctl import threadpool_limits
import train_uniform_l2_spherical_nmf_20261125 as base
import train_calibrated_camera90_models_20261125 as calibrated
import retrain_manuscript_spherical90_20261125 as fitting
import retrain_manuscript_camera90_20261125 as ica_fitting

ROOT=base.ROOT;OUT=ROOT/'publication_old_mt_pinhole90_bottom33_20261126';MODELS=OUT/'models'
KEYS=['NormUniformFlow','UnnormUniformFlow','MacaqueFlow','NoiseFlow'];CACHE={}
REFERENCE=ROOT/'corrected_camera90_manuscript_20261125'
PRIOR=ROOT/'macaque_speed_elevation_prior_controls_20261125/bottom33_joint/pinhole90/MacaqueFlow'


class OldCamera:
    def __init__(self,key='pinhole90',*a,**kw):
        assert key=='pinhole90';self.camera=base.Camera('pinhole90',base.load_pipeline())
    def __call__(self,a,e,m=4.,w=(0.,0.,0.)):
        return self.camera(a,e,m,w)


def prepare():
    OUT.mkdir(exist_ok=True);MODELS.mkdir(exist_ok=True)
    camera=OldCamera();pipe=base.load_pipeline()
    # The same paired nuisance draws and heading samples as the calibrated set.
    for key in KEYS:
        folder=MODELS/key;folder.mkdir(exist_ok=True)
        source=(PRIOR if key=='MacaqueFlow' else calibrated.MASTER/'pinhole90'/key)/'training_headings.npy'
        metadata=np.load(source)
        if (folder/'training_headings.npy').exists():np.testing.assert_array_equal(np.load(folder/'training_headings.npy'),metadata)
        else:np.save(folder/'training_headings.npy',metadata)
        with np.load(REFERENCE/key/'evaluation.npz') as z:
            grid=z['native_headings'];dense=z['dense_headings'];az=z['az_vals'];el=z['el_vals']
            fn=np.array([camera(a,e) for a,e in grid]);fd=np.array([camera(a,e) for a,e in dense])
            np.testing.assert_allclose(fn,z['native_flow'],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(fd,z['dense_flow'],rtol=1e-12,atol=1e-12)
            Xn=calibrated.calibration.mt_batch(fn).reshape(26,9000)
            Xd=calibrated.calibration.mt_batch(fd).reshape(120,9000)
            if key!='UnnormUniformFlow':
                Xn/=np.linalg.norm(Xn,axis=1,keepdims=True)+1e-12
                Xd/=np.linalg.norm(Xd,axis=1,keepdims=True)+1e-12
            np.testing.assert_allclose(Xn,z['native_mt'],rtol=1e-12,atol=1e-12)
            np.testing.assert_allclose(Xd,z['dense_mt'],rtol=1e-12,atol=1e-12)
        target=folder/'evaluation.npz'
        if not target.exists():np.savez_compressed(target,native_headings=grid,dense_headings=dense,az_vals=az,el_vals=el,
            native_flow=fn,dense_flow=fd,native_mt=Xn,dense_mt=Xd,
            flow_units=np.array('normalized-image coordinate velocity; no angular-speed conversion'))
    # Independently verify the vectorized implementation equals the old class.
    mt=pipe['BeyelerMTModel'](num_dirs=8,speeds=[2,4,8,16,32],norm_mode='none')
    fields=np.random.default_rng(123).normal(size=(4,15,15,2))
    np.testing.assert_allclose(calibrated.calibration.mt_batch(fields),np.array([mt(f) for f in fields]).reshape(4,15,15,40),rtol=1e-12)
    q=fn[np.flatnonzero((grid[:,0]==90)&(grid[:,1]==0))[0]]
    yy,xx=np.mgrid[:15,:15];assert np.sum(q[...,0]*(xx-7)+q[...,1]*(yy-7))>0
    cfg=dict(camera='centered90degree pinhole',focal_pixels=7.5,principal_point=[7,7],
        rollback='old direct normalized-image velocities into unchanged BeyelerMTModel',
        angular_conversion=False,MT_speed_preferences_numeric=[2,4,8,16,32],speed_offset_numeric=.33,
        direction_gain=4.5,direction_expression='exp(4.5*cos(delta)-1)',sigma_log2=1.16,
        MT_shape=[15,15,8,5],macaque_prior='bottom33_joint',macaque_observations=2096,
        n_training=6000,runs=14,components=64,NMF='fresh MU random seeds12..25 max1400 tol1e-4',
        ICA='fresh exact SVD64 / FastICA max800 tol1e-4; signed and positive-mixing readouts',
        Noise='independent standard Gaussian image-velocity components, sd1, matching old implementation',
        FI_tuning_smooth_sigma_deg=10,native26_vector_sum=True,neural_datasets_unchanged=True,
        old_outputs_preserved=True,reused_learned_weights=False)
    (OUT/'CONFIGURATION.json').write_text(json.dumps(cfg,indent=2))
    (OUT/'INPUT_VALIDATION.json').write_text(json.dumps(dict(old_class_and_vectorized_MT_agree=True,
        old_corrected90_evaluation_reproduced=True,az90_expansion=True,
        no_angular_conversion=True,no_reused_weights=True),indent=2))


def training_matrix(key):
    if key in CACHE:return CACHE[key]
    CACHE.clear();meta=np.load(MODELS/key/'training_headings.npy');camera=OldCamera()
    X=np.empty((6000,9000));rng=np.random.default_rng(20261128)
    for start in range(0,6000,100):
        batch=meta[start:start+100]
        F=rng.standard_normal((len(batch),15,15,2)) if key=='NoiseFlow' else np.array([camera(a,e,m,w) for a,e,m,*w in batch])
        M=calibrated.calibration.mt_batch(F).reshape(len(batch),9000)
        if key!='UnnormUniformFlow':M/=np.linalg.norm(M,axis=1,keepdims=True)+1e-12
        X[start:start+len(batch)]=M
    assert np.isfinite(X).all() and X.min()>=0
    CACHE[key]=X;return X


def fit_nmf(job):
    fitting.OUT=MODELS;fitting.training_matrix=training_matrix
    return fitting.nmf_job(job)


def whiten(job):
    fitting.OUT=MODELS;fitting.training_matrix=training_matrix
    return fitting.whiten_job(job)


def fit_ica(job):
    ica_fitting.OUT=MODELS;return ica_fitting.ica_job(job)


def pool(fn,jobs,workers):
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as p:
        for f in as_completed([p.submit(fn,j) for j in jobs]):
            result=f.result();print(fn.__name__,result,flush=True)
            (OUT/'STATUS.json').write_text(json.dumps(dict(stage=fn.__name__,last_completed=result,time=time.time())))


def render(stage):
    subprocess.run([sys.executable,str(ROOT/'common_run_scripts/old_mt_publication_render_20261126.py'),'--stage',stage],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');p.add_argument('--workers',type=int,default=3)
    p.add_argument('--ica-only',action='store_true')
    a=p.parse_args()
    with threadpool_limits(2):
        prepare()
        if a.prepare_only:raise SystemExit
        if a.ica_only:
            pool(whiten,[(k,2) for k in KEYS],min(2,a.workers))
            jobs=[(k,r,i,2) for i,k in enumerate(KEYS) for r in range(14) if not (MODELS/k/f'ica_run_{r+1:02d}.npz').exists()]
            pool(fit_ica,jobs,a.workers)
            (OUT/'ICA_COMPLETE.json').write_text(json.dumps(dict(fresh_fits=56,paired_readouts=True)))
            raise SystemExit
        jobs=[(k,r,2) for k in KEYS for r in range(14) if not (MODELS/k/f'nmf_run_{r+1:02d}.npz').exists()]
        pool(fit_nmf,jobs,a.workers)
        (OUT/'NMF_COMPLETE.json').write_text(json.dumps(dict(fresh_fits=56)))
        render('main')
        pool(whiten,[(k,2) for k in KEYS],min(2,a.workers))
        jobs=[(k,r,i,2) for i,k in enumerate(KEYS) for r in range(14) if not (MODELS/k/f'ica_run_{r+1:02d}.npz').exists()]
        pool(fit_ica,jobs,a.workers)
        (OUT/'ICA_COMPLETE.json').write_text(json.dumps(dict(fresh_fits=56,paired_readouts=True)))
        render('ica')
        render('movie')
        render('validate')
        print('OLD MT MANUSCRIPT SET COMPLETE',flush=True)
