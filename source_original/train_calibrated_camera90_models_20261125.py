#!/usr/bin/env python3
"""Matched pinhole/spherical90 training with physical retinal speed calibration.

All new fits; no legacy weights applied to altered inputs. Training arrays are
regenerated in RAM. Full runs require adequate disk; pilot seeds are resumable.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse,json,shutil,time,subprocess,sys
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
import train_uniform_l2_spherical_nmf_20261125 as base
import retrain_manuscript_camera90_20261125 as old
import retrain_manuscript_spherical90_20261125 as reuse
import audit_mt_velocity_units_20261125 as calibration

ROOT=base.ROOT;MASTER=ROOT/'calibrated_mt_camera90_models_20261125'
CAMERA=os.environ.get('MSTD_CALIBRATED_CAMERA','pinhole90')
OUT=MASTER/CAMERA;PRIOR=old.PRIOR;SPECS=old.SPECS;DATA_CACHE={}
GB=1024**3

class CalibratedCamera:
    """90deg rays; axial-depth scene; local tangent velocity in degrees/sec."""
    def __init__(self,key,depth_mode='axial'):
        self.key=key;self.depth_mode=depth_mode
        if key=='pinhole90':
            y,x=np.meshgrid((7-np.arange(15))/7.5,(np.arange(15)-7)/7.5,indexing='ij')
            q=np.stack([np.ones_like(x),x,y],axis=-1);self.r=q/np.linalg.norm(q,axis=-1,keepdims=True)
            self.lam=np.arctan(x);self.phi=np.arcsin(self.r[...,2])
        else:
            c=base.Camera('spherical90',base.load_pipeline())
            self.lam=c.lam[::-1];self.phi=c.phi[::-1];self.r=c.r[::-1]
        self.elam,self.ephi=base.spherical.tangent_basis(self.lam,self.phi)

    def on_rays(self,a,e,m,w,r=None,elam=None,ephi=None):
        r=self.r if r is None else r
        elam=self.elam if elam is None else elam;ephi=self.ephi if ephi is None else ephi
        h=base.headings(a,e)*m;t=np.array([h[1],h[0],h[2]])
        inv=np.mean(1/base.DEPTH)
        if self.depth_mode=='axial':inv=inv*r[...,0]
        dr=-(t-np.sum(r*t,axis=-1)[...,None]*r)*np.asarray(inv)[...,None]
        omega=np.array([w[2],-w[0],-w[1]])
        dr-=np.cross(omega,r)
        return (180/np.pi)*np.stack([np.sum(dr*elam,axis=-1),-np.sum(dr*ephi,axis=-1)],axis=-1)

    def __call__(self,a,e,m=4.,w=(0.,0.,0.)):return self.on_rays(a,e,m,w)

def camera_checks():
    c=CalibratedCamera(CAMERA);other=CalibratedCamera('spherical90');pipe=base.load_pipeline();grid=base.native_grid()
    rows=[]
    for a,e in grid:
        for w in [[0,0,0],[.07,-.03,.09]]:
            field=c(a,e,4.,w)
            # Same rays, scene and tangent basis must produce the same velocity,
            # independent of which chart is used to specify those rays.
            common=other.on_rays(a,e,4.,w,r=c.r,elam=c.elam,ephi=c.ephi)
            np.testing.assert_allclose(field,common,atol=1e-12,rtol=1e-12)
            if CAMERA=='pinhole90':
                ref=calibration.convert(base.Camera('pinhole90',pipe)(a,e,4.,w),'pinhole90')
                np.testing.assert_allclose(field,ref,atol=1e-11,rtol=1e-11)
            # Independent camera translation/rotation of static world points.
            h=base.headings(a,e)*4.;t=np.array([h[1],h[0],h[2]])
            omega=np.array([w[2],-w[0],-w[1]]);dt=1e-5;vectors=[]
            for Z in base.DEPTH:
                P=c.r*(Z/c.r[...,0])[...,None]
                plus=np.einsum('ij,hwj->hwi',Rotation.from_rotvec(-omega*dt).as_matrix(),P-t*dt)
                minus=np.einsum('ij,hwj->hwi',Rotation.from_rotvec(omega*dt).as_matrix(),P+t*dt)
                dr=(plus/np.linalg.norm(plus,axis=-1,keepdims=True)-minus/np.linalg.norm(minus,axis=-1,keepdims=True))/(2*dt)
                vectors.append((180/np.pi)*np.stack([np.sum(dr*c.elam,axis=-1),-np.sum(dr*c.ephi,axis=-1)],axis=-1))
            expected=np.mean(vectors,axis=0);err=np.linalg.norm(field-expected)/np.linalg.norm(field)
            assert err<1e-8
            rows.append(dict(azimuth=a,elevation=e,rotation=w,max_relative_point_projection_error=err))
    forward=c(90,0);assert np.mean(forward[...,0]*c.lam)>0
    assert np.mean(-forward[...,1]*c.phi)>0
    np.testing.assert_allclose(c(90,0),-c(270,0),atol=1e-12)
    pd.DataFrame(rows).to_csv(OUT/'camera_validation.csv',index=False)
    np.savez_compressed(OUT/'ray_geometry.npz',rays=c.r,longitude_rad=c.lam,latitude_rad=c.phi,
        tangent_horizontal=c.elam,tangent_up=c.ephi)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True);camera_checks();camera=CalibratedCamera(CAMERA)
    grid=base.native_grid();az=np.arange(0,360,15.);el=np.array([-90.,-45.,0.,45.,90.])
    dense=np.array([(a,e) for e in el for a in az])
    nf=np.array([camera(a,e) for a,e in grid]);df=np.array([camera(a,e) for a,e in dense])
    for key,label,norm,index in SPECS:
        folder=OUT/key;folder.mkdir(exist_ok=True)
        path=folder/'training_headings.npy'
        if not path.exists():shutil.copy2(old.OUT/key/'training_headings.npy',path)
        target=folder/'evaluation.npz'
        if not target.exists():
            Xn=calibration.mt_batch(nf).reshape(26,9000);Xd=calibration.mt_batch(df).reshape(120,9000)
            if norm=='l2_global':
                Xn/=np.linalg.norm(Xn,axis=1,keepdims=True)+1e-12
                Xd/=np.linalg.norm(Xd,axis=1,keepdims=True)+1e-12
            np.savez_compressed(target,native_headings=grid,dense_headings=dense,az_vals=az,el_vals=el,
                native_flow=nf,dense_flow=df,native_mt=Xn,dense_mt=Xd,flow_units=np.array('retinal tangent degrees/second'))
    config=dict(camera=CAMERA,FOV_boundary_deg=90,grid=[15,15],flow_units='retinal tangent degrees/second',
        depth_mode='same axial planes for both cameras',depth_m=base.DEPTH.tolist(),
        camera_difference='sampling rays: uniform image-plane versus uniform longitude/latitude',
        source_prior=str(PRIOR),n_train=6000,runs=14,components=64,MT_shape=[15,15,8,5],
        preferred_speeds_deg_s=[2,4,8,16,32],s0_deg_s=.33,sigma_log2=1.16,
        direction_gain=4.5,direction_expression='exp(4.5 cos(delta)-1), unchanged for speed-isolation control',
        translation_m_s='same saved values3–6',rotation_rad_s='same saved components+/-0.1',
        gaussian_noise_sd_deg_s=180/np.pi,
        noise_definition='independent local tangent Gaussian components; same angular distribution across cameras',
        NMF='MU random seeds12..25 max_iter1400 tol1e-4',ICA='exact full SVD64; FastICA parallel/logcosh max_iter800 tol1e-4; paired mixing and positive-mixing projections',
        training_storage='exact float64 matrices regenerated in RAM; all new learned fits')
    (OUT/'configuration.json').write_text(json.dumps(config,indent=2))
    (OUT/'START_HERE.txt').write_text('CALIBRATED RETINAL-VELOCITY TRAINING\nAll fits are new. Same physical axial-depth scene, velocities and priors across pinhole90 and spherical90. Flow units are degrees/second. Spherical rows run north-to-south for image storage. Other MT parameters are retained. Seed12 pilots are not the final14run population. See master STATUS.json and run logs for progress.\n')
    print('PREPARED',CAMERA,flush=True)

def training_matrix(key):
    if key in DATA_CACHE:return DATA_CACHE[key]
    DATA_CACHE.clear();meta=np.load(OUT/key/'training_headings.npy');cam=CalibratedCamera(CAMERA)
    X=np.empty((6000,9000),dtype=np.float64);rng=np.random.default_rng(20261128)
    for start in range(0,6000,100):
        batch=meta[start:start+100]
        if key=='NoiseFlow':F=rng.standard_normal((len(batch),15,15,2))*(180/np.pi)
        else:F=np.array([cam(a,e,m,w) for a,e,m,*w in batch])
        R=calibration.mt_batch(F).reshape(len(batch),9000)
        if key!='UnnormUniformFlow':R/=np.linalg.norm(R,axis=1,keepdims=True)+1e-12
        X[start:start+len(batch)]=R
    assert np.isfinite(X).all() and X.min()>=0
    if key!='UnnormUniformFlow':np.testing.assert_allclose(np.linalg.norm(X,axis=1),1,atol=1e-10)
    DATA_CACHE[key]=X;return X

def nmf_job(job):
    reuse.OUT=OUT;reuse.training_matrix=training_matrix
    return reuse.nmf_job(job)

def whiten_job(job):
    reuse.OUT=OUT;reuse.training_matrix=training_matrix
    return reuse.whiten_job(job)

def ica_job(job):old.OUT=OUT;return old.ica_job(job)

def pool(fn,jobs,workers):
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as p:
        for f in as_completed([p.submit(fn,j) for j in jobs]):print(fn.__name__,'COMPLETE',CAMERA,f.result(),flush=True)

def render(nmf_only=False):
    script=ROOT/'common_run_scripts/render_calibrated_camera90_models_20261125.py'
    subprocess.run([sys.executable,str(script)]+(['--nmf-only'] if nmf_only else []),check=True)

def train_camera(args):
    prepare()
    if args.prepare_only:return
    if args.pilot_only:
        pool(nmf_job,[('NormUniformFlow',0,args.threads)],1)
        (OUT/'PILOT_COMPLETE.json').write_text(json.dumps(dict(runs=1,units=64,final_population=False)))
        return
    if shutil.disk_usage(MASTER).free<1.2*GB:raise RuntimeError('Need at least1.2GB free before fitting a full camera ensemble; no data were deleted.')
    jobs=[(key,r,args.threads) for key,_,_,_ in SPECS for r in range(14) if not (OUT/key/f'nmf_run_{r+1:02d}.npz').exists()]
    pool(nmf_job,jobs,args.workers);(OUT/'NMF_COMPLETE.json').write_text(json.dumps(dict(fits=56)))
    render(True)
    pool(whiten_job,[(k,args.threads) for k,_,_,_ in SPECS if not (OUT/k/'ica_whitening.npz').exists()],1)
    jobs=[(k,r,i,args.threads) for k,_,_,i in SPECS for r in range(14) if not (OUT/k/f'ica_run_{r+1:02d}.npz').exists()]
    pool(ica_job,jobs,args.workers);(OUT/'ICA_COMPLETE.json').write_text(json.dumps(dict(fits=56)))
    render();print('CAMERA COMPLETE',CAMERA,flush=True)

def main():
    global CAMERA,OUT
    p=argparse.ArgumentParser();p.add_argument('--camera',choices=['pinhole90','spherical90'])
    p.add_argument('--workers',type=int,default=2);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--pilot-only',action='store_true')
    p.add_argument('--wait-for-space',action='store_true');args=p.parse_args();MASTER.mkdir(exist_ok=True)
    if args.camera:
        CAMERA=args.camera;OUT=MASTER/CAMERA;os.environ['MSTD_CALIBRATED_CAMERA']=CAMERA;train_camera(args);return
    if not(args.prepare_only or args.pilot_only):
        while shutil.disk_usage(MASTER).free<3*GB:
            free=shutil.disk_usage(MASTER).free
            (MASTER/'STATUS.json').write_text(json.dumps(dict(state='waiting_for_disk_space',free_bytes=free,required_bytes=3*GB),indent=2))
            if not args.wait_for_space:raise RuntimeError('Full retraining needs3GB free. Use --wait-for-space to resume automatically when space is available.')
            time.sleep(30)
    for camera in ['pinhole90','spherical90']:
        env=os.environ.copy();env['MSTD_CALIBRATED_CAMERA']=camera
        cmd=[sys.executable,str(Path(__file__).resolve()),'--camera',camera,'--workers',str(args.workers),'--threads',str(args.threads)]
        if args.prepare_only:cmd+=['--prepare-only']
        if args.pilot_only:cmd+=['--pilot-only']
        (MASTER/'STATUS.json').write_text(json.dumps(dict(state='pilot' if args.pilot_only else 'preparing' if args.prepare_only else 'training',camera=camera)))
        subprocess.run(cmd,env=env,check=True)
    if not(args.prepare_only or args.pilot_only):
        pin=pd.read_csv(MASTER/'pinhole90/model_data_unit_bootstrap_comparisons.csv')
        sphere=pd.read_csv(MASTER/'spherical90/model_data_unit_bootstrap_comparisons.csv')
        table=pin.merge(sphere,on=['model','metric','noise_model'],suffixes=('_pinhole90','_spherical90'))
        table['spherical_minus_pinhole_estimate']=table.estimate_spherical90-table.estimate_pinhole90
        table.to_csv(MASTER/'paired_camera_model_statistics.csv',index=False)
    (MASTER/('PILOTS_COMPLETE.json' if args.pilot_only else 'PREPARATION_COMPLETE.json' if args.prepare_only else 'COMPLETE.json')).write_text(json.dumps(dict(cameras=['pinhole90','spherical90'],full_training=not(args.prepare_only or args.pilot_only))))
    (MASTER/'STATUS.json').write_text(json.dumps(dict(state='pilots_complete' if args.pilot_only else 'prepared' if args.prepare_only else 'complete')))

if __name__=='__main__':main()
