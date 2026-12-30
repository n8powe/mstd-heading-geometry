#!/usr/bin/env python3
"""Matched spherical-90 manuscript rebuild; original outputs stay untouched.

New training matrices are regenerated in RAM from saved headings to conserve
disk space; neither precision nor the training samples are changed. Existing
exact spherical Uniform-L2 fits and camera-independent Noise fits are reused.
Noise evaluation responses are recomputed on spherical inputs, not transplanted.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse, contextlib, json, time, shutil, warnings, sys, subprocess
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from scipy import linalg
from threadpoolctl import threadpool_limits
import retrain_manuscript_camera90_20261125 as previous
import train_uniform_l2_spherical_nmf_20261125 as base

ROOT=base.ROOT
OUT=ROOT/'spherical90_manuscript_20261125'
OLD=previous.OUT
PRIOR=previous.PRIOR
SPECS=previous.SPECS
DATA_CACHE={}

def link(source,target):
    if not target.exists(): target.symlink_to(source.resolve())

def training_matrix(key):
    """Exact float64 regeneration; retain at most one condition per worker."""
    if key in DATA_CACHE:return DATA_CACHE[key]
    DATA_CACHE.clear()
    if key=='NormUniformFlow':
        X=np.load(ROOT/'uniform_l2_spherical_nmf_20261125/spherical90/training_mt.npy',mmap_mode='r')
    elif key=='NoiseFlow':
        X=np.load(OLD/key/'training_mt.npy',mmap_mode='r')
    else:
        pipe=base.load_pipeline();camera=base.Camera('spherical90',pipe)
        norm='none' if key=='UnnormUniformFlow' else 'l2_global'
        mt=pipe['BeyelerMTModel'](num_dirs=8,speeds=[2,4,8,16,32],norm_mode=norm)
        meta=np.load(OUT/key/'training_headings.npy')
        X=np.empty((len(meta),9000),dtype=np.float64)
        for i,(a,e,m,*w) in enumerate(meta):X[i]=mt(camera(a,e,m,w)).ravel()
        assert np.isfinite(X).all() and X.min()>=0
        if norm!='none':np.testing.assert_allclose(np.linalg.norm(X,axis=1),1,atol=1e-10)
    DATA_CACHE[key]=X
    return X

def camera_validation():
    pipe=base.load_pipeline();c=base.Camera('spherical90',pipe);grid=base.native_grid()
    T=base.headings(grid[:,0],grid[:,1]);F=np.array([c(a,e) for a,e in grid]).reshape(26,-1)
    B=np.linalg.lstsq(T,F,rcond=None)[0];G=np.einsum('if,jf->ij',B,B)
    residual=np.linalg.norm(np.einsum('si,if->sf',T,B)-F)/np.linalg.norm(F)
    forward=c(90,0);back=c(270,0)
    np.testing.assert_allclose(forward,-back,atol=1e-14)
    expansion=float(np.mean(forward[...,0]*c.lam-forward[...,1]*c.phi))
    assert expansion>0 and residual<1e-12
    values,vectors=np.linalg.eigh(G)
    np.savez_compressed(OUT/'spherical90_camera_geometry.npz',G=G,B=B,
        eigenvalues=values,eigenvectors=vectors,native_headings=grid,native_flow=F.reshape(26,15,15,2))
    (OUT/'camera_validation.json').write_text(json.dumps(dict(
        camera='spherical90',frame='manuscript [right,forward,up]; image [u,down-v]',
        az90_expansion_dot=expansion,relative_linear_fit_residual=residual,
        G=G.tolist(),eigenvalues=values.tolist(),eigenvectors_columns=vectors.tolist(),
        lateral_foreaft_radius_ratio=float(np.sqrt(G[0,0]/G[1,1])),
        horizontal_vertical_fov_boundary_deg=90,pixel_center_spacing_deg=6,
        weighting='unweighted local orthonormal tangent components, matching the MT input; no implicit cos(latitude) reweighting',
        depth='constant radial distance on each depth shell; pinhole uses constant axial depth',
        motion_units='tangent angular velocities; no extra speed rescaling into pinhole pixel coordinates'),indent=2))

def prepare():
    OUT.mkdir(exist_ok=True);camera_validation()
    source=ROOT/'uniform_l2_spherical_nmf_20261125/spherical90'
    assert len(list(source.glob('nmf_run_*.npz')))==14
    pipe=base.load_pipeline();camera=base.Camera('spherical90',pipe)
    rows=[]
    for key,label,norm,index in SPECS:
        folder=OUT/key;folder.mkdir(exist_ok=True)
        link(OLD/key/'training_headings.npy',folder/'training_headings.npy')
        mt=pipe['BeyelerMTModel'](num_dirs=8,speeds=[2,4,8,16,32],norm_mode=norm)
        with np.load(source/'evaluation.npz') as z:
            grid=z['native_headings'];dense=z['dense_headings'];az=z['az_vals'];el=z['el_vals']
        nf=np.array([camera(a,e) for a,e in grid]);df=np.array([camera(a,e) for a,e in dense])
        Xn=np.array([mt(f).ravel() for f in nf]);Xd=np.array([mt(f).ravel() for f in df])
        target=folder/'evaluation.npz'
        if not target.exists():np.savez_compressed(target,native_headings=grid,dense_headings=dense,
            az_vals=az,el_vals=el,native_flow=nf,dense_flow=df,native_mt=Xn,dense_mt=Xd)
        if key=='NormUniformFlow':
            with np.load(source/'evaluation.npz') as z:
                np.testing.assert_array_equal(Xn,z['native_mt']);np.testing.assert_array_equal(Xd,z['dense_mt'])
            link(source/'training_mt.npy',folder/'training_mt.npy')
            for f in source.glob('nmf_run_*.npz'):link(f,folder/f.name)
            (folder/'REUSED_MATCHED_ENSEMBLE.txt').write_text('Exact previously completed spherical90 Uniform-L2 ensemble; freshly generated native/dense MT arrays match bit-for-bit.\n')
        if key=='NoiseFlow':
            link(OLD/key/'training_mt.npy',folder/'training_mt.npy')
            link(OLD/key/'ica_whitening.npz',folder/'ica_whitening.npz')
            for method in ['nmf','ica']:
                for file in sorted((OLD/key).glob(method+'_run_*.npz')):
                    target=folder/file.name
                    if target.exists():continue
                    with np.load(file) as z:
                        metadata=json.loads(str(z['metadata']));metadata.update(reused_training_fit=str(file),evaluation_camera='spherical90')
                        data=dict(metadata=np.array(json.dumps(metadata)),basis_source_file=np.array(str(file)))
                        variants=[('W','',False)] if method=='nmf' else [('signed_basis','signed_',False),('signed_basis','relu_',True)]
                        for field,prefix,rectify in variants:
                            basis=z[field];basis=np.maximum(basis,0) if rectify else basis
                            data[prefix+'native_response']=np.einsum('sd,ud->su',Xn,basis,optimize=True)
                            data[prefix+'dense_response']=np.einsum('sd,ud->su',Xd,basis,optimize=True)
                        np.savez_compressed(target,**data)
            (folder/'REUSED_NOISE_FITS.txt').write_text('Gaussian u/v training has no camera. Exact same training matrix, NMF and ICA fits reused; every response recomputed on spherical90 evaluation inputs. Basis references point to original fit files.\n')
        rows.append(dict(model=label,camera='spherical90',n_train=6000,runs=14,MT_normalization=norm,
            training_storage='existing exact array' if key in ['NormUniformFlow','NoiseFlow'] else 'deterministically regenerated float64 in RAM',
            heading_source=str((OLD/key/'training_headings.npy').resolve())))
    pd.DataFrame(rows).to_csv(OUT/'model_training_provenance.csv',index=False)
    config=json.loads((OLD/'configuration.json').read_text())
    config.update(camera='spherical/equirectangular90; 15x15 local tangent-vector components',
        depth_convention='radial shells',MT_feature_speed_units='same numerical MT speed channels; no extra rescaling',
        training_storage='new matrices regenerated in RAM; existing exact arrays referenced',
        focal_pixels=None,principal_point=None)
    (OUT/'configuration.json').write_text(json.dumps(config,indent=2))
    print('PREPARED ALL SPHERICAL CONDITIONS',flush=True)

def nmf_job(job):
    key,run,threads=job;folder=OUT/key;target=folder/f'nmf_run_{run+1:02d}.npz'
    if target.exists():return key,run
    with (folder/f'nmf_run_{run+1:02d}.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(threads):
        start=time.monotonic();X=training_matrix(key)
        model=NMF(n_components=64,init='random',random_state=12+run,solver='mu',max_iter=1400,tol=1e-4,verbose=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always');H=model.fit_transform(X)
        W=model.components_
        with np.load(folder/'evaluation.npz') as e:
            native=np.einsum('sd,ud->su',e['native_mt'],W,optimize=True)
            dense=np.einsum('sd,ud->su',e['dense_mt'],W,optimize=True)
        assert np.isfinite(W).all() and np.isfinite(native).all() and np.isfinite(dense).all()
        meta=dict(run=run+1,seed=12+run,iterations=int(model.n_iter_),seconds=time.monotonic()-start,
            reconstruction_error=float(model.reconstruction_err_),relative_reconstruction_error=float(model.reconstruction_err_/np.linalg.norm(X)),
            warnings=[str(w.message) for w in caught])
        temporary=folder/f'nmf_run_{run+1:02d}.temporary.npz'
        np.savez_compressed(temporary,W=W,training_coefficients=H,native_response=native,dense_response=dense,metadata=np.array(json.dumps(meta)))
        temporary.replace(target)
    return key,run

def whiten_job(job):
    key,threads=job;folder=OUT/key;target=folder/'ica_whitening.npz'
    if target.exists():return key
    with (folder/'ica_whitening.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(threads):
        start=time.monotonic();X=training_matrix(key);mean=X.mean(0)
        XT=np.array((X-mean).T,order='F',copy=True)
        u,d,vt=linalg.svd(XT,full_matrices=False,check_finite=False);u*=np.sign(u[0])
        K=(u/d).T[:64].copy();del u,d,vt
        X1=np.einsum('kd,dn->kn',K,XT,optimize=True)*np.sqrt(len(X))
        np.testing.assert_allclose(np.einsum('kn,jn->kj',X1,X1)/len(X),np.eye(64),atol=1e-7)
        np.savez_compressed(target,K=K,mean=mean,X1=X1,n_samples=len(X),seconds=time.monotonic()-start)
    return key

def ica_job(job):
    previous.OUT=OUT
    return previous.ica_job(job)

def run_pool(function,jobs,workers):
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(function,j) for j in jobs]):print(function.__name__,'COMPLETE',future.result(),flush=True)

def render(nmf_only=False):
    script=ROOT/'common_run_scripts/rebuild_spherical90_manuscript_outputs_20261125.py'
    subprocess.run([sys.executable,str(script)]+(['--nmf-only'] if nmf_only else []),check=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--skip-ica',action='store_true');p.add_argument('--render-only',action='store_true');a=p.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.render_only:render(a.skip_ica);return
    prepare()
    if a.prepare_only:return
    jobs=[(key,r,a.threads) for key,_,_,_ in SPECS for r in range(14) if not (OUT/key/f'nmf_run_{r+1:02d}.npz').exists()]
    print('NMF FITS REMAINING',len(jobs),flush=True);run_pool(nmf_job,jobs,a.workers)
    (OUT/'NMF_COMPLETE.json').write_text(json.dumps(dict(fits=56,completed=time.time())))
    render(True)
    if not a.skip_ica:
        run_pool(whiten_job,[(key,a.threads) for key,_,_,_ in SPECS if not (OUT/key/'ica_whitening.npz').exists()],1)
        jobs=[(key,r,index,a.threads) for key,_,_,index in SPECS for r in range(14) if not (OUT/key/f'ica_run_{r+1:02d}.npz').exists()]
        run_pool(ica_job,jobs,a.workers)
        (OUT/'ICA_COMPLETE.json').write_text(json.dumps(dict(fits=56,completed=time.time())))
        render()
    print('ALL SPHERICAL90 OUTPUTS COMPLETE',OUT,flush=True)

if __name__=='__main__':main()
