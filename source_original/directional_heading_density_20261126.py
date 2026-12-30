"""Directional spherical KDE; antipodal directions are never identified."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata

KAPPA=4.

def evaluate(targets,preferences,kappa=KAPPA):
    """Density relative to uniform on S2; exact uniform integral normalizer."""
    return np.exp(kappa*np.einsum('...d,nd->...n',targets,preferences)).mean(axis=-1)/(np.sinh(kappa)/kappa)

def correlations(x,ys):
    # Round geometric symmetry ties consistently with the existing analysis.
    a=rankdata(np.round(x,10));a-=a.mean();a/=np.linalg.norm(a)
    b=rankdata(np.round(ys,10),axis=1);b-=b.mean(axis=1,keepdims=True)
    return np.einsum('bi,i->b',b,a)/np.linalg.norm(b,axis=1)

def statistics(preferences,targets,radii,elevations,seed=20261126,nboot=2000,nrot=20000):
    norm=np.sinh(KAPPA)/KAPPA
    kernels=np.exp(KAPPA*np.einsum('sd,nd->sn',targets,preferences))/norm
    density=kernels.mean(axis=1)
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(preferences),np.full(len(preferences),1/len(preferences)),size=nboot)
    boot=np.einsum('bn,sn->bs',counts,kernels,optimize=False)/len(preferences)
    rotations=Rotation.random(nrot,random_state=seed).as_matrix()
    null=np.empty((nrot,len(targets)))
    for start in range(0,nrot,50):
        T=np.einsum('sd,rkd->rsk',targets,rotations[start:start+50],optimize=False)
        dots=np.einsum('rsd,nd->rsn',T,preferences,optimize=False)
        null[start:start+50]=np.exp(KAPPA*dots).mean(axis=2)/norm
    rows=[];inference={}
    for scope,mask in [('all26',np.ones(len(targets),bool)),('nonpolar24',abs(elevations)<90)]:
        rho=float(correlations(radii[mask],density[None,mask])[0])
        bs=correlations(radii[mask],boot[:,mask]);ns=correlations(radii[mask],null[:,mask])
        lo,hi=np.percentile(bs,[2.5,97.5])
        rows.append(dict(scope=scope,n_bins=int(mask.sum()),n_units=len(preferences),rho=rho,
            ci_low=lo,ci_high=hi,rotation_p_two_sided=(1+np.sum(abs(ns)>=abs(rho)-1e-12))/(nrot+1),
            rotation_p_one_sided=(1+np.sum(ns>=rho-1e-12))/(nrot+1),bootstrap_units=nboot,
            rotations=nrot,kappa=KAPPA,density_estimator='directional vonMisesFisher KDE,relative to uniform'))
        inference[scope+'_bootstrap_rho']=bs;inference[scope+'_rotation_null_rho']=ns
    return density,rows,inference
