#!/usr/bin/env python3
"""Corrected-camera four-model training: NMF plus paired signed/rectified ICA.

All existing files remain untouched. Cached ICA whitening is exactly sklearn's
full SVD whitening, shared only between initializations of identical data.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/camera90-manuscript-20261125')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse,contextlib,json,time,shutil,warnings,subprocess,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import fcntl
import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.decomposition import FastICA
from threadpoolctl import threadpool_limits
import train_uniform_l2_spherical_nmf_20261125 as base

ROOT=base.ROOT
OUT=ROOT/'corrected_camera90_manuscript_20261125'
PRIOR=ROOT/'final_figures_common_run_20260818/publication_quality_recent/head_movement_distributions.npz'
SPECS=[('NormUniformFlow','Uniform-L2','l2_global',0),('UnnormUniformFlow','Uniform','none',1),
       ('MacaqueFlow','Macaque','l2_global',2),('NoiseFlow','Noise','l2_global',3)]

def sample_macaque(seed,n,uniform):
    rng=np.random.default_rng(seed)
    with np.load(PRIOR) as z:
        p=z['joint_probability_mass'];az=z['joint_az_bin_centers'];el=z['joint_el_bin_centers']
        assert p.shape==(len(az),len(el))
        flat=rng.choice(p.size,size=n,p=p.ravel()/p.sum());a,e=np.unravel_index(flat,p.shape)
        data=uniform.copy();data[:,0]=(az[a]+rng.uniform(-2.5,2.5,n))%360
        data[:,1]=np.clip(el[e]+rng.uniform(-2.5,2.5,n),-89,89)
        np.savez_compressed(OUT/'macaque_training_prior.npz',mass=p,azimuth=az,elevation=el)
    return data

def prepare():
    pipe=base.load_pipeline();base.OUT=OUT;base.camera_checks(pipe)
    source=ROOT/'uniform_l2_spherical_nmf_20261125/pinhole90'
    assert (source.parent/'COMPLETE.json').exists()
    uniform=np.load(source.parent/'paired_training_headings.npy')
    assert uniform.shape==(6000,6)
    np.save(OUT/'uniform_training_headings.npy',uniform)
    macaque=sample_macaque(20261125,6000,uniform)
    camera=base.Camera('pinhole90',pipe)
    prior_rows=[]
    for key,label,norm,index in SPECS:
        directory=OUT/key;directory.mkdir(exist_ok=True)
        meta=macaque if key=='MacaqueFlow' else uniform
        np.save(directory/'training_headings.npy',meta)
        rng=np.random.default_rng(20261128)
        mt=pipe['BeyelerMTModel'](num_dirs=8,speeds=[2,4,8,16,32],norm_mode=norm)
        path=directory/'training_mt.npy'
        if key=='NormUniformFlow':
            if not path.exists():shutil.copy2(source/'training_mt.npy',path)
            for f in source.glob('nmf_run_*.npz'):
                if not (directory/f.name).exists():shutil.copy2(f,directory/f.name)
            (directory/'REUSED_MATCHED_ENSEMBLE.txt').write_text(
                'Fourteen existing completed fits reused from uniform_l2_spherical_nmf_20261125/pinhole90. '
                'Same calibrated camera, same paired 6000 samples, same MT, same NMF seeds/settings; no weights applied to a different camera.\n')
        elif not (directory/'training_ready.json').exists():
            X=np.lib.format.open_memmap(path,mode='w+',shape=(6000,9000),dtype=np.float64)
            for i,(a,e,mag,*w) in enumerate(meta):
                flow=rng.standard_normal((15,15,2)) if key=='NoiseFlow' else camera(a,e,mag,w)
                X[i]=mt(flow).ravel()
                if (i+1)%1000==0:print(key,'generated',i+1,'/6000',flush=True)
            assert np.isfinite(X).all() and X.min()>=0
            if norm=='l2_global':np.testing.assert_allclose(np.linalg.norm(X,axis=1),1,atol=1e-10)
            X.flush();del X
        (directory/'training_ready.json').write_text(json.dumps(dict(samples=6000,features=9000,norm=norm)))
        if not (directory/'evaluation.npz').exists():
            with np.load(source/'evaluation.npz') as z:
                grid=z['native_headings'];dense=z['dense_headings'];az=z['az_vals'];el=z['el_vals']
            nf=np.array([camera(a,e) for a,e in grid]);df=np.array([camera(a,e) for a,e in dense])
            Xn=np.array([mt(f).ravel() for f in nf]);Xd=np.array([mt(f).ravel() for f in df])
            np.savez_compressed(directory/'evaluation.npz',native_headings=grid,dense_headings=dense,
                az_vals=az,el_vals=el,native_flow=nf,dense_flow=df,native_mt=Xn,dense_mt=Xd)
        prior_rows.append(dict(model=label,heading_sampling='empirical joint macaque azimuth/elevation' if key=='MacaqueFlow' else
            'random Gaussian u/v fields, heading labels unused for training' if key=='NoiseFlow' else 'uniform azimuth and uniform elevation, legacy prior retained',
            n_train=6000,MT_norm=norm,readout='basis projection',corrected_focal_pixels=7.5,principal_point_pixels=7.))
    pd.DataFrame(prior_rows).to_csv(OUT/'model_training_provenance.csv',index=False)
    # Validate the imported Uniform-L2 run on the newly generated evaluation MT.
    with np.load(OUT/'NormUniformFlow/evaluation.npz') as e,np.load(OUT/'NormUniformFlow/nmf_run_01.npz') as z:
        np.testing.assert_allclose(np.einsum('sd,ud->su',e['native_mt'],z['W']),z['native_response'],rtol=1e-12,atol=1e-12)

def nmf_job(job):
    base.OUT=OUT
    return base.fit_run(job)

def whiten_job(job):
    key,threads=job;folder=OUT/key;target=folder/'ica_whitening.npz'
    if target.exists():return key
    with (folder/'ica_whitening.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(limits=threads):
        start=time.monotonic();print('Full SVD whitening',key,flush=True)
        X=np.load(folder/'training_mt.npy',mmap_mode='r')
        mean=X.mean(axis=0);XT=np.array((X-mean).T,order='F',copy=True)
        u,d,vt=linalg.svd(XT,full_matrices=False,check_finite=False)
        u*=np.sign(u[0]);K=(u/d).T[:64].copy();del u,d,vt
        X1=np.einsum('kd,dn->kn',K,XT,optimize=True)*np.sqrt(len(X))
        np.testing.assert_allclose(X1@X1.T/len(X),np.eye(64),atol=1e-7)
        temporary=folder/'ica_whitening.temporary.npz'
        np.savez_compressed(temporary,K=K,mean=mean,X1=X1,n_samples=len(X),seconds=time.monotonic()-start)
        temporary.replace(target)
        print('WHITENED',key,time.monotonic()-start,flush=True)
    return key

def _fit_ica_unlocked(job):
    key,run,index,threads=job;folder=OUT/key;target=folder/f'ica_run_{run+1:02d}.npz'
    if target.exists():return key,run
    seed=1729+1000*index+10000*run+37
    with (folder/f'ica_run_{run+1:02d}.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(limits=threads):
        start=time.monotonic()
        with np.load(folder/'ica_whitening.npz') as z:K=z['K'];mean=z['mean'];X1=z['X1'];n=int(z['n_samples'])
        model=FastICA(n_components=None,whiten=False,random_state=seed,max_iter=800,tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');model.fit(X1.T)
        rotation=model.components_
        S=np.einsum('ij,jn->ni',rotation,X1,optimize=True)/np.sqrt(n)
        std=S.std(axis=0)
        components=np.einsum('ij,jd->id',rotation/std[:,None],K,optimize=True)
        mixing=linalg.pinv(components,check_finite=False).T
        with np.load(folder/'evaluation.npz') as z:
            Xn=z['native_mt'];Xd=z['dense_mt']
        signed_n=np.einsum('sd,ud->su',Xn,mixing,optimize=True)
        signed_d=np.einsum('sd,ud->su',Xd,mixing,optimize=True)
        relu_basis=np.maximum(mixing,0)
        relu_n=np.einsum('sd,ud->su',Xn,relu_basis,optimize=True)
        relu_d=np.einsum('sd,ud->su',Xd,relu_basis,optimize=True)
        assert all(np.isfinite(a).all() for a in [components,mixing,signed_n,signed_d,relu_n,relu_d])
        info=dict(run=run+1,seed=seed,iterations=int(model.n_iter_),seconds=time.monotonic()-start,
            warnings=[str(w.message) for w in caught],whitening='cached exact full-SVD sklearn whitening; no randomized PCA')
        temporary=folder/f'ica_run_{run+1:02d}.temporary.npz'
        np.savez_compressed(temporary,signed_basis=mixing,components=components,mean=mean,
            signed_native_response=signed_n,signed_dense_response=signed_d,
            relu_native_response=relu_n,relu_dense_response=relu_d,metadata=np.array(json.dumps(info)))
        temporary.replace(target)
    return key,run

def ica_job(job):
    key,run,index,threads=job
    with (OUT/key/f'ica_run_{run+1:02d}.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return _fit_ica_unlocked(job)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--skip-ica',action='store_true');p.add_argument('--whitening-only',action='store_true')
    p.add_argument('--ica-only',action='store_true');a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    context=mp.get_context('spawn')
    if a.ica_only:
        assert all((OUT/k/'ica_whitening.npz').exists() for k,_,_,_ in SPECS)
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=context) as pool:
            jobs=[(k,r,i,a.threads) for r in range(14) for k,_,_,i in SPECS]
            for f in as_completed([pool.submit(ica_job,j) for j in jobs]):print('ICA COMPLETE',f.result(),flush=True)
        return
    if a.whitening_only:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=context) as pool:
            for f in as_completed([pool.submit(whiten_job,(k,a.threads)) for k,_,_,_ in SPECS]):
                print('WHITENING COMPLETE',f.result(),flush=True)
        return
    (OUT/'configuration.json').write_text(json.dumps(dict(n_train=6000,runs=14,components=64,
        camera='centered pinhole; FOV=90 degrees at pixel-cell boundaries',focal_pixels=7.5,principal_point=7,
        depth_planes=base.DEPTH.tolist(),MT_shape=[15,15,8,5],nmf='random MU max_iter1400 tol1e-4; seeds12..25',
        ICA='FastICA unit-variance whitening, full SVD, parallel/logcosh max_iter800 tol1e-4',
        ICA_readouts='signed mixing basis and positive-part mixing basis from identical learned ICA fits',
        workers=a.workers,threads=a.threads),indent=2))
    prepare()
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=context) as pool:
        jobs=[(k,r,a.threads) for r in range(14) for k,_,_,_ in SPECS if not (OUT/k/f'nmf_run_{r+1:02d}.npz').exists()]
        print('NMF FITS REMAINING',len(jobs),flush=True)
        for f in as_completed([pool.submit(nmf_job,j) for j in jobs]):print('NMF COMPLETE',f.result(),flush=True)
    (OUT/'NMF_COMPLETE.json').write_text(json.dumps(dict(fits=56,completed=time.time())))
    builder=ROOT/'common_run_scripts/rebuild_camera90_manuscript_outputs_20261125.py'
    if builder.exists():
        initial_render=subprocess.run([sys.executable,str(builder),'--nmf-only'],check=False)
        if initial_render.returncode:
            print('NMF rendering needs retry; continuing independent ICA training.',flush=True)
    if not a.skip_ica:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=context) as pool:
            for f in as_completed([pool.submit(whiten_job,(k,a.threads)) for k,_,_,_ in SPECS]):print('WHITENING COMPLETE',f.result(),flush=True)
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=context) as pool:
            jobs=[(k,r,i,a.threads) for r in range(14) for k,_,_,i in SPECS]
            for f in as_completed([pool.submit(ica_job,j) for j in jobs]):print('ICA COMPLETE',f.result(),flush=True)
        (OUT/'ICA_COMPLETE.json').write_text(json.dumps(dict(fits=56,readouts=['signed','positive_mixing_basis'],completed=time.time())))
        if builder.exists():subprocess.run([sys.executable,str(builder)],check=True)
    print('ALL CORRECTED-CAMERA MODELS COMPLETE',OUT,flush=True)

if __name__=='__main__':main()
