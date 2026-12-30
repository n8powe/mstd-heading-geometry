"""Direct dense-grid PD evaluation; fixed fits; sphere quadrature and pole controls."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-pd-grid-resolution')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import json,warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import train_calibrated_camera90_models_20261125 as c

ROOT=c.ROOT;PAPER=ROOT/'paper_figures_logspeed_bottom33_pinhole90_20261126'
OUT=PAPER/'diagnostics/preferred_direction_grid_resolution_20261126'
SPECS=[('MacaqueFlow','Macaque-statistics'),('NormUniformFlow','Uniform-normalized'),
       ('UnnormUniformFlow','Uniform-unnormalized'),('NoiseFlow','Noise')]

def dense_grid(step):
    return np.array([(0.,-90.)]+[(a,e) for e in np.arange(-90+step,90,step) for a in np.arange(0,360,step)]+[(0.,90.)])

def area_weights(grid):
    # Latitude bands bounded by midpoints; each pole owns ONE spherical cap.
    elevations=np.unique(grid[:,1]);bounds=np.r_[-90,(elevations[:-1]+elevations[1:])/2,90]
    weights=np.empty(len(grid))
    for i,e in enumerate(elevations):
        mask=grid[:,1]==e
        weights[mask]=2*np.pi*(np.sin(np.deg2rad(bounds[i+1]))-np.sin(np.deg2rad(bounds[i])))/mask.sum()
    np.testing.assert_allclose(weights.sum(),4*np.pi,atol=1e-12)
    return weights/(4*np.pi)

def estimate(R,grid,weights):
    T=c.base.headings(grid[:,0],grid[:,1])
    np.testing.assert_allclose(np.sum(weights[:,None]*T,axis=0),0,atol=1e-12)
    # Same baseline convention as signed-ICA summary; constant subtraction does
    # not change the vector direction on any of these balanced spherical grids.
    positive=R-np.minimum(R.min(axis=0,keepdims=True),0)
    V=np.einsum('s,su,sd->ud',weights,positive,T,optimize=True)
    raw=np.einsum('s,su,sd->ud',weights,R,T,optimize=True)
    np.testing.assert_allclose(V,raw,rtol=1e-9,atol=1e-8)
    length=np.linalg.norm(V,axis=1);mass=weights@positive
    result=np.divide(length,mass,out=np.full_like(length,np.nan),where=mass>1e-12)
    directions=np.divide(V,length[:,None],out=np.full_like(V,np.nan),where=length[:,None]>1e-12)
    az=np.degrees(np.arctan2(directions[:,1],directions[:,0]))%360
    el=np.degrees(np.arctan2(directions[:,2],np.hypot(directions[:,0],directions[:,1])))
    return dict(azimuth=az,elevation=el,directions=directions,resultant=result)

def angle(P,Q):
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(P,Q),axis=1),np.sum(P*Q,axis=1)))

def save(fig,stem):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'figures'/(stem+'.'+ext),dpi=145,bbox_inches='tight',pad_inches=.15)
    fig.savefig(OUT/'review'/(stem+'.png'),dpi=45,bbox_inches='tight');plt.close(fig)

def main():
    for p in [OUT,OUT/'figures',OUT/'source_data',OUT/'review']:p.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Helvetica','font.size':15,'axes.titlesize':17,'axes.titleweight':'normal',
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.5,'svg.fonttype':'none','pdf.fonttype':42})
    with np.load(PAPER/'models/UnnormUniformFlow/evaluation.npz') as z:native=z['native_headings'];legacy=z['dense_headings']
    grids={'native26':native,'legacy120':legacy,'dense15':dense_grid(15.),'dense7p5':dense_grid(7.5)}
    camera=c.CalibratedCamera('pinhole90');MT={}
    for name,grid in grids.items():
        F=np.array([camera(a,e,4.,(0,0,0)) for a,e in grid])
        X=c.calibration.mt_batch(F).reshape(len(grid),9000);MT[name]=X
        np.savez_compressed(OUT/'source_data'/(name+'_grid.npz'),headings_deg=grid,flow=F,solid_angle_weights=area_weights(grid))
        if name=='native26':
            with np.load(PAPER/'models/UnnormUniformFlow/evaluation.npz') as z:np.testing.assert_allclose(X,z['native_mt'],rtol=1e-11,atol=1e-9)
        print('INPUT',name,len(grid),flush=True)
    methods={'native26_equal':('native26',False),'native26_area':('native26',True),
        'legacy120_equal':('legacy120',False),'dense15_equal':('dense15',False),
        'dense15_area':('dense15',True),'dense7p5_area':('dense7p5',True)}
    shown=['native26_equal','dense15_equal','dense15_area','dense7p5_area']
    labels=['Current:26directions','15°grid,equal weights','15°grid,solid-angle weights','7.5°grid,solid-angle weights']
    allsummary=[];units=[];allresults={};validations=[]
    rng=np.random.default_rng(20261126)
    indices=(rng.integers(0,14,(2000,14))[:,:,None]*64+np.arange(64)).reshape(2000,-1)
    for algorithm in ['nmf','ica_relu','ica_signed']:
        data={}
        for key,label in SPECS:
            files=sorted((PAPER/'models'/key).glob(('nmf' if algorithm=='nmf' else 'ica')+'_run_[0-9][0-9].npz'))
            W=[];reference=[]
            for file in files:
                with np.load(file) as z:
                    basis=z['W'] if algorithm=='nmf' else z['signed_basis']
                    if algorithm=='ica_relu':basis=np.maximum(basis,0)
                    W.append(basis)
                    field='native_response' if algorithm=='nmf' else 'relu_native_response' if algorithm=='ica_relu' else 'signed_native_response'
                    reference.append(z[field])
            W=np.vstack(W);assert W.shape==(896,9000);responses={};estimates={}
            for gridname,X in MT.items():
                X=X if key=='UnnormUniformFlow' else X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
                R=np.einsum('sd,ud->su',X,W,optimize=True);assert np.isfinite(R).all();responses[gridname]=R
            np.testing.assert_allclose(responses['native26'],np.hstack(reference),rtol=1e-10,atol=1e-8)
            for method,(gridname,weighted) in methods.items():
                grid=grids[gridname];weights=area_weights(grid) if weighted else np.full(len(grid),1/len(grid))
                estimates[method]=estimate(responses[gridname],grid,weights)
            old=pd.read_csv(PAPER/'source_data'/algorithm/(key+'_preference_width_units.csv'))
            recorded=c.base.headings(old.native26_PD_azimuth.to_numpy(),old.native26_PD_elevation.to_numpy())
            reproduction=angle(recorded,estimates['native26_equal']['directions']);assert np.nanmax(reproduction)<.001
            base=estimates['native26_equal'];fine=estimates['dense7p5_area']
            for method,e in estimates.items():
                closest=np.min(abs(e['elevation'][:,None]-np.array([-45.,0.,45.])),axis=1)
                clump=closest<=3.;shift=angle(base['directions'],e['directions']);convergence=angle(fine['directions'],e['directions'])
                boot=clump[indices].mean(axis=1);lo,hi=np.percentile(boot,[2.5,97.5])
                allsummary.append(dict(algorithm=algorithm,model=label,key=key,estimator=method,n_units=896,
                    fraction_within_3deg_of_minus45_0_plus45=clump.mean(),ci_low=lo,ci_high=hi,
                    median_angle_from_native26=np.nanmedian(shift),p90_angle_from_native26=np.nanpercentile(shift,90),
                    median_angle_from_fine_area=np.nanmedian(convergence),p90_angle_from_fine_area=np.nanpercentile(convergence,90),
                    median_resultant=np.nanmedian(e['resultant']),n_resultant_below_0p01=np.sum(e['resultant']<.01),
                    n_undefined=np.sum(~np.isfinite(e['azimuth']))))
                units.extend(dict(algorithm=algorithm,model=label,estimator=method,unit=i,run=i//64+1,
                    preferred_azimuth_deg=a,preferred_elevation_deg=b,resultant=r,angular_change_from_native26=d)
                    for i,(a,b,r,d) in enumerate(zip(e['azimuth'],e['elevation'],e['resultant'],shift)))
            data[key]=estimates;allresults[algorithm,key]=estimates
            np.savez_compressed(OUT/'source_data'/(algorithm+'_'+key+'_responses.npz'),**responses)
            validations.append(dict(algorithm=algorithm,model=label,saved_native_response_reproduced=True,
                maximum_native_PD_angle_error_deg=float(np.nanmax(reproduction))))
            print('DONE',algorithm,key,flush=True)
        fig,axes=plt.subplots(4,4,figsize=(24,19),layout='constrained')
        for row,(key,label) in enumerate(SPECS):
            for col,method in enumerate(shown):
                ax=axes[row,col];e=data[key][method]
                ax.scatter(e['azimuth'],e['elevation'],s=19,alpha=.4,color='#2878a0',edgecolors='none')
                ax.set(xlim=(0,360),ylim=(-90,90),xticks=[0,90,180,270,360],yticks=[-90,-45,0,45,90])
                if col==0:ax.set_ylabel(label+'\nPreferred elevation (deg)')
                if row==0:ax.set_title(labels[col])
                if row==3:ax.set_xlabel('Preferred azimuth (deg)')
        fig.suptitle(algorithm.replace('_',' ').upper()+' | Same weights, directly evaluated heading grids',fontsize=23)
        save(fig,algorithm+'_preferred_heading_grid_comparison')
        fig,axes=plt.subplots(2,2,figsize=(19,12),layout='constrained')
        for ax,(key,label) in zip(axes.ravel(),SPECS):
            for method,color,ls in [('native26_equal','#666666','-'),('dense15_equal','#d95f02','--'),
                                     ('dense15_area','#1b9e77','-'),('dense7p5_area','#8055a2',':')]:
                hist,edges=np.histogram(data[key][method]['elevation'],np.arange(-90,93,3))
                ax.stairs(hist/896,edges,color=color,ls=ls,lw=2.5,label=method.replace('_',' '))
            ax.set(title=label,xlabel='Preferred elevation (deg)',ylabel='Fraction per3°bin',xticks=[-90,-45,0,45,90])
        h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=2,frameon=False,fontsize=13)
        save(fig,algorithm+'_preferred_elevation_histograms')
    pd.DataFrame(allsummary).to_csv(OUT/'grid_resolution_summary.csv',index=False)
    pd.DataFrame(units).to_csv(OUT/'source_data/unit_preferred_directions.csv',index=False)
    (OUT/'VALIDATION.json').write_text(json.dumps(dict(conditions=validations,training_changed=False,
        true15_grid_points=266,true7p5_grid_points=1106,poles='one unique sample per pole in dense grids',
        area_weight_sums_verified=True,old_figures_unchanged=True),indent=2))
    (OUT/'METHODS.txt').write_text(
        'Fixed4m/s,zero-rotation calibrated90pinhole flow is DIRECTLY evaluated at each heading; no response interpolation.\n'
        'All original14x64weights are unchanged. Vector-sum direction is atan2 of activity-weighted Cartesian heading vectors.\n'
        'Native26equal weights reproduces the paper exactly. Compare native26area weights to isolate weighting changes.\n'
        'The earlier120point grid densifies AZIMUTH only and repeats each pole24times; it is a diagnostic control,not the paper PD grid.\n'
        'True15degreegrid has11rings x24azimuths plus2unique poles=266. True7.5has23rings x48azimuths plus2poles=1106.\n'
        'Solid-angle weights integrate each latitude band between midpoint boundaries and divide its area among that rings azimuths.\n'
        'The poles each receive one cap,never24or48duplicates. Weights sum4pi and weighted heading vectors sum zero.\n'
        'Signed-ICA baseline offsets therefore cancel from the vector direction; no output rectification is added.\n'
        'Clumping measure is fraction of units within3degrees of-45,0,+45elevation;2000seed-block bootstrap intervals.\n'
        'This is an estimator sensitivity diagnostic,not a neural significance test. Low resultants and convergence angles are exported.\n'
        'Recorded MSTd data are not synthesized at unmeasured elevations,so original matched26grid neural comparisons remain unchanged.\n')
    print(pd.DataFrame(allsummary).query('algorithm=="nmf" and estimator in ["native26_equal","dense15_equal","dense15_area","dense7p5_area"]')[
        ['model','estimator','fraction_within_3deg_of_minus45_0_plus45','median_angle_from_native26','median_angle_from_fine_area']].to_string(index=False))

if __name__=='__main__':
    with threadpool_limits(2):main()
