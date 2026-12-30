"""Corrected 90-degree pinhole, retinal tangent velocities, MT16, NMF/ICA.

Training is optional and separate from figure regeneration. Frozen training
heading/speed/rotation draws are supplied; no tracking recordings are required.
"""
import argparse,json,time,warnings
from pathlib import Path
import numpy as np
from scipy import linalg
from sklearn.decomposition import NMF,FastICA
from threadpoolctl import threadpool_limits
from .analysis import DATA,ROOT,headings,SPECS,load
DEPTHS=np.array([2.,4.,8.,16.,32.])

class Camera:
    def __init__(self):
        y,x=np.meshgrid((7-np.arange(15))/7.5,(np.arange(15)-7)/7.5,indexing='ij')
        q=np.stack([np.ones_like(x),x,y],axis=-1);self.r=q/np.linalg.norm(q,axis=-1,keepdims=True)
        self.lam=np.arctan(x);self.phi=np.arcsin(self.r[...,2])
        self.elam=np.stack([-np.sin(self.lam),np.cos(self.lam),np.zeros_like(x)],axis=-1)
        self.ephi=np.stack([-np.sin(self.phi)*np.cos(self.lam),-np.sin(self.phi)*np.sin(self.lam),np.cos(self.phi)],axis=-1)
    def __call__(self,az,el,speed=4.,rotation=(0.,0.,0.)):
        h=headings(np.array([[az,el]]))[0]*speed;t=h[[1,0,2]];r=self.r
        dr=-(t-(r*t).sum(-1)[...,None]*r)*(np.mean(1/DEPTHS)*r[...,0])[...,None]
        w=np.asarray(rotation);omega=np.array([w[2],-w[0],-w[1]])
        dr-=np.cross(omega,r)
        return (180/np.pi)*np.stack([(dr*self.elam).sum(-1),-(dr*self.ephi).sum(-1)],axis=-1)

def mt_batch(flow):
    mag=np.linalg.norm(flow,axis=-1);angle=np.arctan2(flow[...,1],flow[...,0]);pref=np.linspace(-np.pi,np.pi,16,endpoint=False)
    D=np.exp(4.5*np.cos(angle[...,None]-pref)-1)
    S=np.exp(-np.log2((mag[...,None]+.33)/(np.array([2.,4.,8.,16.,32.])+.33))**2/(2*1.16**2))
    return (D[...,None]*S[...,None,:]).reshape(len(flow),18000)

def normalized(X,key):
    return X if key=='UnnormUniformFlow' else X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)

def training_matrix(key,n=6000):
    meta=np.load(DATA/f'models/fits/{key}/training_headings.npy')[:n];cam=Camera();rng=np.random.default_rng(20261128);X=np.empty((len(meta),18000))
    for start in range(0,len(meta),100):
        b=meta[start:start+100]
        F=rng.standard_normal((len(b),15,15,2))*(180/np.pi) if key=='NoiseFlow' else np.array([cam(a,e,m,w) for a,e,m,*w in b])
        X[start:start+len(b)]=normalized(mt_batch(F),key)
    assert np.isfinite(X).all() and np.min(X)>=0
    return X

def resample_headings(key,n=6000,seed=12):
    """Optional new prior draws, not substituted for frozen manuscript samples.

    Bottom33% speed azimuth PDF (Gaussian sigma10deg) and uniform-solid-angle
    elevation. The exact manuscript sampling draw is saved training_headings.npy.
    """
    rng=np.random.default_rng(seed)
    if key=='MacaqueFlow':
        z=load(DATA/'behavior/azimuth_prior_source.npz');p=z['pdf_per_degree'];p=p/p.sum()
        az=rng.choice(z['pdf_azimuth_deg'],size=n,p=p)
    else:az=rng.uniform(0,360,n)
    el=np.rad2deg(np.arcsin(rng.uniform(-1,1,n)));m=np.exp(rng.uniform(np.log(.125),np.log(8),n));w=rng.uniform(-.1,.1,(n,3))
    return np.column_stack([az,el,m,w])

def projection(X,W):
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):R=X@W.T
    assert np.isfinite(R).all()
    np.testing.assert_allclose(R[:2,:2],np.einsum('sd,ud->su',X[:2],W[:2],optimize=False),rtol=1e-10,atol=1e-8)
    return R

def verify_saved_fits():
    """Regenerate camera/MT responses and project every supplied fitted basis."""
    from .analysis import preferred,delta
    cam=Camera();ev=load(DATA/'models/evaluation_raw_MT16.npz')
    F=np.array([cam(a,e) for a,e in ev['native_headings']]);np.testing.assert_allclose(F,ev['native_flow'],atol=1e-11)
    X=mt_batch(F);rows=[]
    for name,key,_ in SPECS:
        E=normalized(X,key)
        for algorithm in ['nmf','ica_signed','ica_relu']:
            basis=[]
            for run in range(1,15):
                z=load(DATA/f'models/fits/{key}/{"nmf" if algorithm=="nmf" else "ica"}_run_{run:02d}.npz')
                basis.append(z['W' if algorithm=='nmf' else 'signed_basis'].astype(float))
            W=np.vstack(basis)
            if algorithm=='ica_relu':W=np.maximum(W,0)
            R=projection(E,W);reference=load(DATA/f'models/{algorithm}/{key}_population.npz')['native_response']
            np.testing.assert_allclose(R,reference,rtol=3e-5,atol=3e-6*max(1,abs(reference).max()))
            pa,_,_=preferred(R,ev['native_headings']);pr,_,_=preferred(reference,ev['native_headings'])
            err=float(delta(pa-pr,0).max())
            rows.append(dict(model=name,algorithm=algorithm,n_runs=14,n_units=896,relative_response_error=float(np.linalg.norm(R-reference)/np.linalg.norm(reference)),max_preferred_azimuth_error_deg=err))
    import pandas as pd
    pd.DataFrame(rows).to_csv(ROOT/'results/saved_model_projection_validation.csv',index=False)
    print('Verified all supplied NMF and ICA bases against regenerated camera/MT inputs.',flush=True)

def train(args):
    folder=ROOT/args.output;folder.mkdir(parents=True,exist_ok=True)
    for _,key,_ in SPECS:
        if args.model!='all' and args.model!=key:continue
        target=folder/key;target.mkdir(exist_ok=True);X=training_matrix(key,args.samples);mean=X.mean(0);white=None
        ev=load(DATA/'models/evaluation_raw_MT16.npz');N=normalized(ev['native_mt'],key);D=normalized(ev['dense_mt'],key)
        for algorithm in ['nmf','ica']:
            if args.algorithm not in ['both',algorithm]:continue
            if algorithm=='ica':
                XT=np.array((X-mean).T,order='F');U,S,_=linalg.svd(XT,full_matrices=False,check_finite=False);U*=np.sign(U[0]);K=(U[:,:args.components]/S[:args.components]).T.copy()
                white=projection(X-mean,K)*np.sqrt(len(X));del U,XT
            for run in range(args.runs):
                path=target/f'{algorithm}_run_{run+1:02d}.npz'
                if path.exists():continue
                started=time.monotonic()
                with np.errstate(over='ignore',invalid='ignore',divide='ignore'),warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    if algorithm=='nmf':
                        estimator=NMF(n_components=args.components,init='random',random_state=12+run,solver='mu',max_iter=args.max_iter or 1400,tol=1e-4)
                        coefficients=estimator.fit_transform(X);W=estimator.components_;arrays=dict(W=W.astype('float32'),coefficients=coefficients,native_response=projection(N,W),dense_response=projection(D,W))
                    else:
                        index={'UnnormUniformFlow':1,'MacaqueFlow':2,'NoiseFlow':3}[key];seed=1729+1000*index+10000*run+37
                        estimator=FastICA(n_components=None,whiten=False,random_state=seed,max_iter=args.max_iter or 800,tol=1e-4);estimator.fit(white)
                        rotation=estimator.components_;sources=projection(white,rotation)/np.sqrt(len(X));std=sources.std(0)
                        components=(rotation/std[:,None])@K;W=linalg.pinv(components,check_finite=False).T
                        arrays=dict(signed_basis=W.astype('float32'),ica_rotation=rotation,source_std=std,whitening=K,mean=mean)
                        for prefix,B in [('signed',W),('relu',np.maximum(W,0))]:arrays.update({prefix+'_native_response':projection(N,B),prefix+'_dense_response':projection(D,B)})
                meta=dict(algorithm=algorithm,model=key,run=run+1,n_samples=len(X),n_components=args.components,iterations=estimator.n_iter_,warnings=[str(w.message) for w in caught],seconds=time.monotonic()-started)
                np.savez_compressed(path,**arrays,metadata=json.dumps(meta));print(meta,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=['all']+[s[1] for s in SPECS],default='all');p.add_argument('--algorithm',choices=['nmf','ica','both'],default='both');p.add_argument('--runs',type=int,default=14);p.add_argument('--samples',type=int,default=6000);p.add_argument('--components',type=int,default=64);p.add_argument('--max-iter',type=int,default=0);p.add_argument('--verify',action='store_true');p.add_argument('--output',default='results/retrained_models');args=p.parse_args()
    if args.samples>6000 or args.samples<args.components or args.runs<1:raise ValueError('Use components <= samples <= 6000, runs >=1.')
    (ROOT/'results').mkdir(exist_ok=True)
    with threadpool_limits(1):verify_saved_fits() if args.verify else train(args)
if __name__=='__main__':main()
