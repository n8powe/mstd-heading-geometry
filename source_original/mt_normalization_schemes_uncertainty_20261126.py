"""Unit/run bootstrap of the finished normalization diagnostic (no refitting)."""
import argparse,json,time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import mt_normalization_schemes_diagnostic_20261126 as d
from manuscript_revision_statistics_20261121 import width_curve,rho,weighted_rdm_vectors
from real_mstd_fi_forward_backward_stats import fisher_unit_contributions

def counts(rng,B,n,models=False):
    if models:return np.repeat(rng.multinomial(14,np.full(14,1/14),size=B),64,axis=1)
    return rng.multinomial(n,np.full(n,1/n),size=B)

def calculate(z,C,az,el,headings,neural=False):
    X=z['dense_response'];cube=X.reshape(len(el),len(az),-1);i0=np.argmin(abs(el));i45=np.argmin(abs(el-45))
    C=np.vstack([np.ones(X.shape[1]),C]);result={}
    frame=pd.DataFrame({k:z[k] for k in ['PD_az_plot_deg','PD_el_plot_deg','FWHM_width_deg']})
    result['width_curve']=width_curve(frame,C)
    for ee in [0,45]:
        result[f'RDM{ee}']=weighted_rdm_vectors(cube[np.argmin(abs(el-ee)),::3],C)
    for mode in ['raw','equal_unit_mean']+([] if neural else ['basis_row_L2']):
        ring=cube[i0]
        if mode=='equal_unit_mean':ring=ring/np.maximum(X.mean(axis=0,keepdims=True),1e-12)
        if mode=='basis_row_L2':ring=z['basis_row_L2_dense_response'].reshape(cube.shape)[i0]
        curve=np.einsum('bu,au->ba',C,ring,optimize=False);curve/=curve.mean(axis=1,keepdims=True)
        result['activity_'+mode]=curve
    diff=cube[i0]-z['native_response'].mean(axis=0)
    r=np.sqrt(np.maximum(np.einsum('bu,au->ba',C,diff**2,optimize=False),0))
    result['centroid_FB_lateral_ratio']=r[:,[6,18]].mean(axis=1)/r[:,[0,12]].mean(axis=1)
    fw=abs((az-90+180)%360-180)<=45;bw=abs((az-270+180)%360-180)<=45
    for noise in ['const','poisson']:
        kw=dict(d.s.KW);kw['noise_model']=noise
        unit=fisher_unit_contributions(X,az,el,**kw)['F_azimuth']
        F=np.einsum('bu,eau->bea',C,unit,optimize=False)
        result['FI_0_over_45_'+noise]=F[:,i0].max(axis=1)/F[:,i45].max(axis=1)
        result['FI_forward_backward_'+noise]=F[:,i0,fw].mean(axis=1)/F[:,i0,bw].mean(axis=1)
    return result

def main(wait=False):
    if wait:
        while not (d.OUT/'COMPLETE.json').exists():time.sleep(10)
    with np.load(d.OUT/'models/none/evaluation.npz') as z:
        az=z['az_vals'];el=z['el_vals'];headings=z['native_headings']
    with np.load(d.SOURCE/'source_data/model_real_combined__Real_MSTd_fisher.npz') as z:
        real=z['X'].reshape(len(el),len(az),-1)
    rn=np.array([real[np.argmin(abs(el-ee)),np.argmin(abs(az-a))] for a,ee in headings])
    rz=d.metrics(real,rn,headings,az,el)
    B=1000;rng=np.random.default_rng(20261127)
    ref=calculate(rz,counts(rng,B,real.shape[-1]),az,el,headings,True)
    modelcounts=counts(rng,B,896,True);rows=[]
    for scheme in d.SCHEMES:
        with np.load(d.OUT/'source_data'/f'{scheme}_population_14runs.npz') as z:zz={k:z[k] for k in z.files}
        result=calculate(zz,modelcounts,az,el,headings)
        flat={}
        for name in ['width_curve','RDM0','RDM45']:
            flat[name+'_rho']=np.array([rho(a,b) for a,b in zip(result[name],ref[name])])
        for mode in ['raw','equal_unit_mean','basis_row_L2']:
            target=ref['activity_'+('equal_unit_mean' if mode=='equal_unit_mean' else 'raw')]
            flat['activity_RMSE_'+mode]=np.sqrt(np.mean((result['activity_'+mode]-target)**2,axis=1))
        for name in ['centroid_FB_lateral_ratio','FI_0_over_45_const','FI_0_over_45_poisson','FI_forward_backward_const','FI_forward_backward_poisson']:
            flat[name]=result[name]
        for metric,values in flat.items():
            lo,hi=np.nanpercentile(values[1:],[2.5,97.5]);reference=ref[metric] if metric in ref else None
            row=dict(scheme=scheme,metric=metric,estimate=values[0],ci_low=lo,ci_high=hi,n_model=896,n_data=246,n_boot=B,
                RDM_sampling='native8azimuths' if metric.startswith('RDM') else '',
                model_bootstrap='paired14seed blocks of64',neural_bootstrap='246neurons',
                neural_reference=np.nan if reference is None else reference[0])
            if reference is not None:
                delta=values-reference;dl,dh=np.nanpercentile(delta[1:],[2.5,97.5])
                row.update(model_minus_neural=delta[0],difference_ci_low=dl,difference_ci_high=dh)
            rows.append(row)
        print('BOOTSTRAPPED',scheme,flush=True)
    table=pd.DataFrame(rows);table.to_csv(d.OUT/'comparison_metrics_14runs_bootstrap.csv',index=False)
    plt.rcParams.update({'font.family':'Helvetica','font.size':13,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titleweight':'normal','svg.fonttype':'none'})
    fig,axes=plt.subplots(2,3,figsize=(23,12),layout='constrained')
    metrics=['width_curve_rho','RDM0_rho','RDM45_rho','activity_RMSE_raw','FI_0_over_45_const','FI_0_over_45_poisson']
    titles=['Tuning-width curve agreement','Native0deg cosine-RDM agreement','Native45deg cosine-RDM agreement',
        'Relative activity error (lower is better)','Peak FI0deg /45deg: constant variance','Peak FI0deg /45deg: Poisson']
    for ax,metric,title in zip(axes.ravel(),metrics,titles):
        sub=table[table.metric==metric].set_index('scheme').loc[list(d.SCHEMES)]
        for i,(_,row) in enumerate(sub.iterrows()):
            ax.plot([row.ci_low,row.ci_high],[i,i],color='#31799c',lw=2.5);ax.scatter(row.estimate,i,s=48,color='#31799c')
        ax.set_yticks(range(len(d.SCHEMES)),list(d.SCHEMES.values()));ax.invert_yaxis();ax.set_title(title)
        if np.isfinite(sub.neural_reference.iloc[0]):ax.axvline(sub.neural_reference.iloc[0],color='black',ls='--')
    fig.suptitle(d.PRIOR_LABEL+' normalization diagnostic:14runs per scheme;95%bootstrap intervals',fontsize=20)
    d.save(fig,'normalization_comparison_bootstrap_14runs')
    iteration=pd.read_csv(d.OUT/'fit_quality_14runs.csv')
    validation=dict(bootstrap_complete=True,bootstrap_draws=B,model_units=896,neural_units=246,
        RDM_grid='native8azimuths at each elevation; no zscoring',
        uncertainty='run-cluster models and unit neural bootstrap conditional on one training set',
        iteration_limit_fits=int(iteration.iteration_limit.sum()),no_runs_excluded=True)
    d.atomic_json(d.OUT/'UNCERTAINTY_COMPLETE.json',validation)
    (d.OUT/'READOUT_AND_UNCERTAINTY_NOTES.txt').write_text(
        'All fits use the same '+d.PRIOR_LABEL+' stimuli within this table; this diagnostic isolates normalization.\n'
        'The overview point-estimate CSV uses24azimuth RDMs; the uncertainty table and summary use8nativeazimuths.\n'
        'Correlations are descriptive pattern measures; CIs resample units/runs, not correlated RDM entries or angles.\n'
        'No significance is inferred from smoothed curves. CIs are conditional on the single matched training dataset.\n'
        'Raw pooled activity depends on learned factor scale; equal-unit-mean and basis-row-L2 controls are exported.\n'
        'Divisive pool/semisaturation choices are declared sensitivity tests, not biologically estimated parameters.\n'
        'No model is automatically selected as the manuscript model. All fits, warnings, convergence limits are retained.\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');args=p.parse_args()
    with threadpool_limits(2):main(args.wait)
