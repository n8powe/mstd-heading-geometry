"""Reproduce Figure8 latent circle/ellipse/ellipsoid NMF projection models.

The main-figure 1D population contains 14 archived retained runs. Their original
indices are supplied, rather than silently resampling until a favorable result.
Use --all-runs to inspect all realizations. Outputs never replace supplied fits.
"""
import argparse,json,warnings
import numpy as np
from threadpoolctl import threadpool_limits
from .analysis import DATA,ROOT,load,rdm
from . import circle_warped_conic_methods_compare_pubfig as base

def input_space(Z,seed,dimension=512):
    rng=np.random.default_rng(seed);Q,_=np.linalg.qr(rng.normal(size=(dimension,Z.shape[1])))
    X=np.einsum('sd,fd->sf',Z,Q[:,:Z.shape[1]],optimize=False)
    X=np.maximum(X,0)
    X,_=base.normalize_rows(X,'row_l2',eps=1e-6,alpha=1)
    return X

def sanitize(R):
    lo,hi=np.percentile(R,[.1,99.9]);R=np.clip(R,lo,hi);return R-R.min(0)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--condition',choices=['all','circle_ordered','ellipse_uniform_angle','ellipse_high_aspect','ellipsoid_2d'],default='all');p.add_argument('--runs',type=int,default=0,help='0 uses the exact archived retained run indices');p.add_argument('--all-runs',action='store_true');p.add_argument('--components',type=int,default=64);p.add_argument('--dimension',type=int,default=512);p.add_argument('--max-iter',type=int,default=800);args=p.parse_args()
    out=ROOT/'results/retrained_toy';out.mkdir(parents=True,exist_ok=True)
    theta=np.deg2rad(np.arange(360.));z=np.column_stack([np.cos(theta),np.sin(theta)])
    with threadpool_limits(1):
        for name in ['circle_ordered','ellipse_uniform_angle','ellipse_high_aspect','ellipsoid_2d']:
            if args.condition not in ['all',name]:continue
            if name=='ellipsoid_2d':
                az,el=np.meshgrid(np.arange(0,360,15.),[-90,-45,0,45,90]);ar,er=np.deg2rad(az),np.deg2rad(el)
                Z=np.stack([11.5*np.cos(er)*np.cos(ar),4.5*np.cos(er)*np.sin(ar),11.56*np.sin(er)],axis=-1).reshape(-1,3)
                indices=np.arange(1,(args.runs or 16)+1);seed0=1876
            else:
                scales={'circle_ordered':[10,10],'ellipse_uniform_angle':[4,2],'ellipse_high_aspect':[5.2,1.55]}[name];Z=z*np.asarray(scales)
                reference=load(DATA/f'toy/{name}.npz');seed0=int(reference['seed'])
                indices=np.arange(1,(args.runs or (100 if name=='ellipse_high_aspect' else 26))+1) if args.all_runs else reference['selected_run_indices_1based'][:args.runs or 14]
            responses=[];records=[]
            for index in indices:
                seed=seed0+int(index)-1;X=input_space(Z,seed,args.dimension)
                with np.errstate(over='ignore',invalid='ignore',divide='ignore'),warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always');fit=base.method_nmf(X,args.components,seed,args.max_iter)
                R=fit['proj'];R=sanitize(R) if name=='ellipsoid_2d' else R
                np.savez_compressed(out/f'{name}_run_{index:03d}.npz',basis=fit['rays'],coefficients=fit['coef'],response=R,input=X,latent=Z,seed=seed,source_run_index=index)
                responses.append(R);records.append(dict(run=int(index),seed=seed,iterations=fit['model'].n_iter_,relative_reconstruction_error=float(fit['model'].reconstruction_err_/np.linalg.norm(X)),warnings=[str(w.message) for w in caught]))
                print(name,int(index),flush=True)
            R=np.hstack(responses);np.savez_compressed(out/f'{name}_population.npz',R_pool=R,RDM=rdm(R),source_run_indices=indices)
            (out/f'{name}_training_log.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
