"""Fixed-readout prior x normalization interactions with depth and speed.

Run after matched fits, or --smoke for two seed12baseline cells. No retraining here.
"""
import argparse,json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import combined_geometry_prior_diagnostics_20261126 as study
import mt_normalization_schemes_uncertainty_20261126 as uncertainty
from manuscript_revision_statistics_20261121 import rho

d=study.d;OUT=study.OUT/'05_prior_normalization_depth_speed_interactions'
SPEEDS=[.125,.25,.5,1.,2.,4.,8.,16.,32.]

def input_conditions():
    root=study.ROOT;items=[]
    for speed in [4.]+[v for v in SPEEDS if v!=4]:
        parent=root/'translation_speed_tuning_sensitivity_20261126'
        if speed==32:parent=parent/'extended_32mps'
        path=parent/'source_data/calibrated_MT'/f'speed_{speed:g}'/'flow_and_MT.npz'
        items.append(dict(name='baseline' if speed==4 else f'speed_{speed:g}',kind='speed',speed=speed,path=path))
    for condition in ['plane_2m','plane_8m','plane_32m','mixed_2_32m','left_near','right_near','center_near','rim_near']:
        path=root/'depth_geometry_tuning_diagnostic_20261126/source_data'/condition/'flow_MT.npz'
        items.append(dict(name=condition,kind='depth',speed=4.,path=path))
    assert len(items)==17
    return items

def load_input(condition):
    with np.load(condition['path']) as z:
        if condition['kind']=='speed':return z['unnormalized_native_MT'],z['unnormalized_dense_MT']
        return z['native_MT'],z['dense_MT']

def flatten(result,ref,model,masks,counts):
    flat={}
    for name in ['width_curve','RDM0','RDM45']:
        flat[name+'_rho']=np.array([rho(a,b) for a,b in zip(result[name],ref[name])])
    for mode in ['raw','equal_unit_mean','basis_row_L2']:
        reference=ref['activity_'+('equal_unit_mean' if mode=='equal_unit_mean' else 'raw')]
        flat['activity_RMSE_'+mode]=np.sqrt(np.mean((result['activity_'+mode]-reference)**2,axis=1))
    for name in ['centroid_FB_lateral_ratio','FI_0_over_45_const','FI_0_over_45_poisson','FI_forward_backward_const','FI_forward_backward_poisson']:
        flat[name]=result[name]
    for group,mask in masks.items():
        for name in ['FWHM_width_deg','fixed0_width_deg']:
            # Exact run-cluster bootstrap medians; undefined widths stay missing.
            w=np.where(mask,model[name],np.nan)
            # Counts already encode seed multiplicities. Weighted sample median is
            # equivalent to repeating each unit according to its bootstrap count.
            valid=np.isfinite(w);order=np.argsort(np.where(valid,w,np.inf));ww=w[order]
            cc=counts[:,order]*valid[order][None,:];cum=np.cumsum(cc,axis=1);n=cc.sum(axis=1)
            left=np.argmax(cum>np.maximum((n-1)//2,0)[:,None],axis=1)
            right=np.argmax(cum>np.maximum(n//2,0)[:,None],axis=1)
            v=(ww[left]+ww[right])/2;v[n==0]=np.nan
            flat[('width_preferred_el_' if name=='FWHM_width_deg' else 'width_fixed0_')+group]=v
    az=model['PD_az_plot_deg']
    fw=abs((az-90+180)%360-180)<=45;bw=abs((az-270+180)%360-180)<=45
    lat=np.minimum(abs((az+180)%360-180),abs((az-180+180)%360-180))<=45
    denominator=counts@bw
    flat['PD_forward_backward_ratio']=np.divide(counts@fw,denominator,out=np.full(len(counts),np.nan),where=denominator>0)
    denominator=counts@(~lat)
    flat['PD_lateral_FB_ratio']=np.divide(counts@lat,denominator,out=np.full(len(counts),np.nan),where=denominator>0)
    return flat

def main(smoke=False):
    out=OUT/'smoke_validation' if smoke else OUT
    for p in [out,out/'source_data',out/'figures',out/'review']:p.mkdir(parents=True,exist_ok=True)
    with np.load(study.prior_folder('macaque')/'models/features_l2/evaluation.npz') as z:
        az=z['az_vals'];el=z['el_vals'];headings=z['native_headings'];dense=z['dense_headings']
    with np.load(d.SOURCE/'source_data/model_real_combined__Real_MSTd_fisher.npz') as z:real=z['X'].reshape(len(el),len(az),-1)
    native=np.array([real[np.argmin(abs(el-ee)),np.argmin(abs(az-a))] for a,ee in headings])
    rz=d.metrics(real,native,headings,az,el)
    B=30 if smoke else 1000;runs=1 if smoke else 14;n=64*runs
    rng=np.random.default_rng(20261128)
    modelcounts=np.repeat(rng.multinomial(runs,np.full(runs,1/runs),size=B),64,axis=1)
    neuralcounts=rng.multinomial(246,np.full(246,1/246),size=B)
    ref=uncertainty.calculate(rz,neuralcounts,az,el,headings,neural=True)
    allcounts=np.vstack([np.ones(n),modelcounts]);rows=[];allboot={};validations=[]
    conditions=input_conditions()[:1] if smoke else input_conditions()
    schemes=['features_l2'] if smoke else list(d.SCHEMES)
    for prior in study.PRIORS:
        folder=study.prior_folder(prior)
        with np.load(folder/'source_data/training_normalization_parameters.npz') as z:stats={k:z[k] for k in z.files}
        for scheme in schemes:
            weights=[]
            for run in range(runs):
                with np.load(folder/'models'/scheme/f'nmf_run_{run+1:02d}.npz') as z:weights.append(z['W'])
            W=np.vstack(weights);masks=None
            for condition in conditions:
                path=out/'source_data'/prior/scheme;path.mkdir(parents=True,exist_ok=True)
                target=path/(condition['name']+'.npz')
                if target.exists():
                    with np.load(target) as z:model={k:z[k] for k in z.files}
                else:
                    xn,xd=load_input(condition);N=d.transform(xn,scheme,stats);D=d.transform(xd,scheme,stats)
                    nr=np.einsum('sd,ud->su',N,W,optimize=True);R=np.einsum('sd,ud->su',D,W,optimize=True)
                    assert np.isfinite(R).all() and np.isfinite(nr).all()
                    np.testing.assert_allclose(np.einsum('sd,ud->su',N[:4],W[:7],optimize=False),nr[:4,:7],rtol=1e-10,atol=1e-9)
                    model=d.metrics(R.reshape(len(el),len(az),n),nr,headings,az,el)
                    model['fixed0_width_deg']=d.s.fwhm_beyeler_style(dense,R,width_method='fixed_el',fixed_elevation=0.,fine_deg=.5,
                        rectify=True,use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
                    np.savez_compressed(target,**model)
                model['basis_row_L2_dense_response']=model['dense_response']/np.maximum(np.linalg.norm(W,axis=1),1e-12)[None,:]
                if condition['name']=='baseline':
                    masks=d.s.groups(model['PD_az_plot_deg'])
                    expected=np.hstack([np.load(folder/'models'/scheme/f'nmf_run_{i+1:02d}.npz')['dense_response'] for i in range(runs)])
                    np.testing.assert_allclose(model['dense_response'],expected,rtol=1e-10,atol=1e-9)
                assert masks is not None
                for key in ['native_response','dense_response','FI_const','FI_poisson','RDM0','RDM45']:
                    assert np.isfinite(model[key]).all(),(prior,scheme,condition['name'],key)
                boot=uncertainty.calculate(model,modelcounts,az,el,headings)
                flat=flatten(boot,ref,model,masks,allcounts)
                for metric,v in flat.items():
                    lo,hi=np.nanpercentile(v[1:],[2.5,97.5]);allboot[prior,scheme,condition['name'],metric]=v
                    valid_widths=np.nan
                    for prefix,column in [('width_preferred_el_','FWHM_width_deg'),('width_fixed0_','fixed0_width_deg')]:
                        if metric.startswith(prefix):valid_widths=int(np.sum(masks[metric[len(prefix):]]&np.isfinite(model[column])))
                    rows.append(dict(prior=prior,scheme=scheme,condition=condition['name'],kind=condition['kind'],speed=condition['speed'],
                        metric=metric,estimate=v[0],ci_low=lo,ci_high=hi,runs=runs,n_units=n,n_boot=B,n_valid_bootstrap=int(np.isfinite(v[1:]).sum()),
                        n_valid_widths=valid_widths,
                        width_groups='frozen baseline native26vector-sum azimuth, +/-30degree sectors',
                        RDM_sampling='native8azimuths' if metric.startswith('RDM') else ''))
                validations.append(dict(prior=prior,scheme=scheme,condition=condition['name'],finite=True))
                print('EVALUATED',prior,scheme,condition['name'],flush=True)
                if not smoke:d.atomic_json(study.OUT/'STATUS.json',dict(state='evaluating interactions',cells_complete=len(validations),cells_total=306,fits_complete=252))
    table=pd.DataFrame(rows);table.to_csv(out/'population_metrics_cluster_bootstrap.csv',index=False)
    differences=[]
    for scheme in schemes:
        for condition in conditions:
            for metric in table.metric.unique():
                key=(scheme,condition['name'],metric)
                delta=allboot[('macaque',)+key]-allboot[('uniform',)+key]
                contrasts={'macaque_minus_uniform':delta}
                if condition['name']!='baseline':
                    base=allboot['macaque',scheme,'baseline',metric]-allboot['uniform',scheme,'baseline',metric]
                    contrasts['prior_by_environment_interaction']=delta-base
                if 'none' in schemes:
                    none=allboot['macaque','none',condition['name'],metric]-allboot['uniform','none',condition['name'],metric]
                    contrasts['prior_by_normalization_interaction_vs_none']=delta-none
                for contrast,v in contrasts.items():
                    lo,hi=np.nanpercentile(v[1:],[2.5,97.5]);differences.append(dict(scheme=scheme,condition=condition['name'],metric=metric,
                        contrast=contrast,estimate=v[0],ci_low=lo,ci_high=hi,n_boot=B))
    pd.DataFrame(differences).to_csv(out/'paired_prior_interaction_contrasts.csv',index=False)
    d.atomic_json(out/'VALIDATION.json',dict(cells=len(validations),baseline_reprojections_verified=True,
        independent_dot_products_verified=True,finite_responses_FI_RDMs=True,runs=runs,bootstrap_draws=B,
        bootstrap='paired training-run blocks across priors; neural units independently resampled',
        conditional_on_single_matched_training_dataset=True,smoke_only=smoke))
    if smoke:return
    d.atomic_json(out/'INPUT_PROVENANCE.json',[{**c,'path':str(c['path'])} for c in conditions])
    plots(table,pd.DataFrame(differences),out,ref)
    (out/'INTERPRETATION_GUIDE.txt').write_text(
        'Use paired_prior_interaction_contrasts.csv for direct matched prior effects and difference-of-differences.\n'
        'All neurons remain in their baseline heading group as depth/speed changes; valid widths are counted indirectly by saved unit arrays.\n'
        'CI values resample14training seed blocks, not directions/RDM entries; no pvalues derived from smoothed curves.\n'
        'RDM inference uses8nativeazimuths; saved RDMs use24denseazimuths for visualization.\n'
        'Depth/speed are TEST interventions on fixed weights and training-fitted normalizers, not training-domain experiments.\n'
        'Uniform changes of inverse depth are equivalent to translation-speed changes at zero rotation; spatial depth maps also change shape.\n'
        'Absolute model FI/activity scales are arbitrary; prefer shape agreement, ratios and gain-control columns.\n'
        'The2priors share every elevation/speed/rotation draw; the contrast isolates azimuth sampling plus training-normalizer adaptation.\n'
        'Exploratory multi-metric comparisons; no automatic best-model selection or significant-star thresholding.\n')

def plots(table,differences,out,ref):
    d.OUT=out;plt.rcParams.update({'font.family':'Helvetica','font.size':14,'axes.titleweight':'normal',
        'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':2.6,'svg.fonttype':'none'})
    colors={'uniform':'#2878a0','macaque':'#d95f02'}
    metrics=['PD_forward_backward_ratio','width_fixed0_forward_backward','FI_forward_backward_poisson',
             'FI_0_over_45_poisson','centroid_FB_lateral_ratio','activity_RMSE_raw']
    titles=['Preferred-heading count:forward/backward','Forward/backward tuning width at0deg',
        'FI:forward/backward (Poisson)','Peak FI:0deg /45deg (Poisson)','Centroid distance:forward/backward /lateral','Relative mean-activity error']
    fig,axes=plt.subplots(2,3,figsize=(25,16),layout='constrained')
    for ax,metric,title in zip(axes.ravel(),metrics,titles):
        for prior,offset in [('uniform',-.13),('macaque',.13)]:
            q=table[(table.prior==prior)&(table.condition=='baseline')&(table.metric==metric)].set_index('scheme').loc[list(d.SCHEMES)]
            x=np.arange(9)+offset
            ax.vlines(x,q.ci_low,q.ci_high,color=colors[prior],lw=2);ax.scatter(x,q.estimate,s=44,color=colors[prior],label=study.PRIORS[prior])
        ax.set_title(title);ax.set_xticks(range(9),list(d.SCHEMES.values()),rotation=60,ha='right',fontsize=11)
        if metric in ref:ax.axhline(ref[metric][0],color='black',ls='--')
    axes[0,0].legend(fontsize=12,frameon=False);d.save(fig,'matched_prior_normalization_baseline_comparison_14runs')
    for group,names in [('speed',['speed_'+f'{v:g}' if v!=4 else 'baseline' for v in SPEEDS]),
                        ('spatial_depth',['baseline','center_near','rim_near','left_near','right_near']),
                        ('uniform_depth',['plane_32m','plane_8m','baseline','mixed_2_32m','plane_2m'])]:
        for kind in ['width','FI']:
            fig,axes=plt.subplots(3,3,figsize=(22,16),layout='constrained')
            for ax,(scheme,label) in zip(axes.ravel(),d.SCHEMES.items()):
                for prior in study.PRIORS:
                    selected=[('width_fixed0_forward_backward','-'),('width_fixed0_lateral','--')] if kind=='width' else [('FI_forward_backward_poisson','-')]
                    for metric,ls in selected:
                        q=table[(table.prior==prior)&(table.scheme==scheme)&(table.metric==metric)].set_index('condition').loc[names]
                        x=np.array(SPEEDS) if group=='speed' else np.arange(len(names))
                        text=study.PRIORS[prior]+(' lateral' if metric.endswith('lateral') else (' forward/backward' if kind=='width' else ''))
                        ax.plot(x,q.estimate,color=colors[prior],ls=ls,marker='o',markersize=5,label=text)
                        ax.fill_between(x,q.ci_low,q.ci_high,color=colors[prior],alpha=.1)
                if group=='speed':ax.set_xscale('log',base=2);ax.set_xticks([.125,.5,2,4,16,32],[.125,.5,2,4,16,32]);ax.set_xlabel('Translation speed (m/s)')
                else:ax.set_xticks(range(len(names)),[v.replace('_','\n') for v in names],fontsize=11,rotation=20)
                ax.set_title(label);ax.set_ylabel('Median tuning width (deg)' if kind=='width' else 'FI forward/backward ratio')
            handles,labels=axes.ravel()[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='outside lower center',ncol=2,frameon=False,fontsize=13)
            d.save(fig,f'matched_prior_{group}_{kind}_by_normalization_14runs')
    linktarget=study.OUT/'figures'/'matched_prior_depth_speed_interactions'
    study.link(out/'figures',linktarget)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    with threadpool_limits(2):main(args.smoke)
