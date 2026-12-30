"""Shared numerical definitions used by the portable manuscript scripts.

Angles are degrees: right=0, forward=90, left=180, backward=270, up=+90el.
Geometry uses unstandardized responses; cosine RDMs are never z-scored.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr, binomtest, rankdata
from .widths_only_from_csv_preferredel_or_fixedel_with_inputG import fwhm_beyeler_style
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
SPECS=[('Macaque-statistics','MacaqueFlow','#d95f02'),('Uniform-statistics','UnnormUniformFlow','#7570b3'),('Noise flow','NoiseFlow','#555555')]

def load(path):
    with np.load(path,allow_pickle=False) as z:return dict(z)

def headings(grid):
    a,e=np.deg2rad(np.asarray(grid,float)).T
    return np.column_stack([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])

def preferred(response,grid,ring_only=False):
    """Methods Eq7, native26. Signed ICA retains its saved baseline convention."""
    R=np.asarray(response,float);G=np.asarray(grid,float)
    if ring_only:R=R[G[:,1]==0];G=G[G[:,1]==0]
    V=np.einsum('su,sd->ud',R,headings(G),optimize=False)
    az=np.rad2deg(np.arctan2(V[:,1],V[:,0]))%360
    el=np.rad2deg(np.arctan2(V[:,2],np.hypot(V[:,0],V[:,1])))
    return az,el,V/(np.linalg.norm(V,axis=1,keepdims=True)+1e-12)

def fisher_units(X,az,el,noise='const',sigma=7.5):
    cube=np.asarray(X,float).reshape(len(el),len(az),-1)
    cube=np.where(np.isfinite(cube),cube,np.nanmean(cube,axis=(0,1),keepdims=True))
    step=float(np.median(np.diff(az)))
    cube=gaussian_filter1d(cube,sigma/step,axis=1,mode='wrap') if sigma>0 else cube
    derivative=(np.roll(cube,-1,1)-np.roll(cube,1,1))/(2*step)
    variance=np.ones_like(cube) if noise=='const' else np.maximum(cube,0)+1e-9+.02*np.maximum(cube,0).max((0,1),keepdims=True)
    return derivative**2/np.maximum(variance,1e-12)

def rdm(X):return squareform(pdist(np.asarray(X,float),'cosine'))

def centroid(X):
    X=np.asarray(X,float);return np.linalg.norm(X-X.mean(0),axis=1)

def periodic(x,y,new):
    """Display interpolation only; inference uses the native/dense15 samples."""
    return PchipInterpolator(np.r_[x-360,x,x+360],np.tile(y,3))(np.asarray(new)%360)

def delta(a,c):return abs((np.asarray(a)-c+180)%360-180)

def signflip(d,seed=20261126,nsplits=20000,nboot=2000):
    d=np.asarray(d,float);d=d[np.isfinite(d)];rng=np.random.default_rng(seed)
    obs=d.sum();ge=0
    for start in range(0,nsplits,256):
        signs=rng.choice([-1.,1.],size=(min(256,nsplits-start),len(d)))
        v=np.einsum('bn,n->b',signs,d,optimize=False);ge+=np.sum(v>=obs-1e-12)
    boot=np.array([rng.choice(d,len(d),replace=True).sum() for _ in range(nboot)])
    lo,hi=np.percentile(boot,[2.5,97.5])
    return dict(n=len(d),sum_difference=obs,ci_low=lo,ci_high=hi,p_one_sided=(ge+1)/(nsplits+1),n_splits=nsplits,n_boot=nboot)

def preference_statistics(az,seed=20261126):
    az=np.asarray(az,float);f=int((delta(az,90)<=45).sum());b=int((delta(az,270)<=45).sum())
    s=signflip(np.sin(np.deg2rad(az)),seed)
    return dict(n=len(az),forward=f,backward=b,binomial_p=binomtest(f,f+b,.5,alternative='greater').pvalue,
                projection_signflip_p=s['p_one_sided'],projection_mean=np.sin(np.deg2rad(az)).mean(),projection_ci_low=s['ci_low']/len(az),projection_ci_high=s['ci_high']/len(az))

def fi_statistics(U,az,seed=20261126):
    forward=U[delta(az,90)<=45].mean(0);backward=U[delta(az,270)<=45].mean(0)
    s=signflip(forward-backward,seed)
    rng=np.random.default_rng(seed);rat=[]
    for i in range(2000):
        p=rng.integers(len(forward),size=len(forward));rat.append(forward[p].sum()/backward[p].sum())
    lo,hi=np.percentile(rat,[2.5,97.5])
    return dict(**s,forward_backward_ratio=forward.sum()/backward.sum(),ratio_ci_low=lo,ratio_ci_high=hi,half_window_deg=45)

def model(algorithm,key,check_widths=True):
    z=load(DATA/f'models/{algorithm}/{key}_population.npz')
    frame=pd.read_csv(DATA/f'models/{algorithm}/{key}_preference_width_units.csv')
    offset=np.asarray(z['dense_response'],float).min(0) if algorithm=='ica_signed' else np.zeros(z['native_response'].shape[1])
    # This matches the archived model summary and does not rectify signed ICA weights.
    az,el,_=preferred(np.maximum(np.asarray(z['native_response'],float)-offset,0),z['native_headings'])
    err=np.max(delta(az-frame.PD_az_plot_deg.to_numpy(),0))
    assert err<.001,(algorithm,key,err)
    frame['PD_az_plot_deg']=az;frame['PD_el_plot_deg']=el
    if check_widths:
        widths=fwhm_beyeler_style(z['dense_headings'],z['summary_response'],width_method='preferred_el',fine_deg=.5,rectify=True,use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
        np.testing.assert_allclose(widths,frame.FWHM_width_deg,rtol=1e-9,atol=1e-8,equal_nan=True)
        frame['FWHM_width_deg']=widths
    z['unit_fi']=fisher_units(z['summary_response'],z['az_vals'],z['el_vals'])
    np.testing.assert_allclose(z['unit_fi'].sum(2),z['F_azimuth'],rtol=1e-9,atol=1e-9)
    return z,frame

def density(T,P,kappa=4.):
    """Directional vMF KDE relative to uniform spherical density; poles once."""
    return np.exp(kappa*np.einsum('...d,nd->...n',T,P,optimize=False)).mean(-1)/(np.sinh(kappa)/kappa)

def density_inference(P,T,radii,el,seed,nboot=2000,nrot=20000):
    from scipy.spatial.transform import Rotation
    def correlations(x,y):
        a=rankdata(np.round(x,10));a-=a.mean();a/=np.linalg.norm(a)
        b=rankdata(np.round(y,10),axis=1);b-=b.mean(1,keepdims=True)
        return np.einsum('bi,i->b',b,a,optimize=False)/np.linalg.norm(b,axis=1)
    kernels=np.exp(4*np.einsum('sd,nd->sn',T,P,optimize=False))/(np.sinh(4)/4)
    D=kernels.mean(1);rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(P),np.full(len(P),1/len(P)),size=nboot)
    boot=np.einsum('bn,sn->bs',counts,kernels,optimize=False)/len(P)
    rotations=Rotation.random(nrot,random_state=seed).as_matrix();null=np.empty((nrot,len(T)))
    for i in range(0,nrot,50):
        targets=np.einsum('sd,rkd->rsk',T,rotations[i:i+50],optimize=False)
        null[i:i+50]=density(targets,P)
    rows=[]
    for name,mask in [('all26',np.ones(len(T),bool)),('nonpolar24',abs(el)<90)]:
        r=correlations(radii[mask],D[None,mask])[0];bs=correlations(radii[mask],boot[:,mask]);ns=correlations(radii[mask],null[:,mask]);lo,hi=np.percentile(bs,[2.5,97.5])
        rows.append(dict(scope=name,n_headings=int(mask.sum()),n_units=len(P),rho=r,ci_low=lo,ci_high=hi,rotation_p=(1+np.sum(abs(ns)>=abs(r)-1e-12))/(nrot+1),n_boot=nboot,n_rot=nrot))
    return D,rows

def dump(name,arrays,rows=None):
    out=ROOT/'results';out.mkdir(exist_ok=True)
    np.savez_compressed(out/(name+'.npz'),**arrays)
    if rows is not None:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
