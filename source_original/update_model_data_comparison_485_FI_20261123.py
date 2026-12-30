#!/usr/bin/env python3
"""Replace only the forward/backward FI reference with Gu 2010 N=485."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-revision-20261123')
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
import reworked_manuscript_figures as rw
from real_mstd_fi_forward_backward_stats import fisher_unit_contributions
import export_large_text_mstd_figures_20261105 as export

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'manuscript_figure_updates_20261121'
OUT=ROOT/'manuscript_figure_updates_20261123'
SEED=20261123

def update_statistics():
    original=pd.read_csv(OLD/'tables/model_data_unit_bootstrap_comparisons.csv')
    original_boots=np.load(OLD/'source_data/model_data_bootstrap_distributions.npz')
    boots={k:original_boots[k].copy() for k in original_boots.files}
    datafile=rw.PUB/'mstd_1d_azimuth_vision_only_pd_width_fi_interpolated_poisson_cardinal_only_geometry.npz'
    z=np.load(datafile);X=z['interpolated_rates'];az=z['dense_az']
    assert X.shape==(24,485)
    assert np.array_equal(az,np.arange(0,360,15))
    fw=abs((az-90+180)%360-180)<=45;bw=abs((az-270+180)%360-180)<=45
    n_boot=int(original.n_boot.iloc[0]);rng=np.random.default_rng(SEED)
    counts=rng.multinomial(485,np.full(485,1/485),size=n_boot)
    new=original.copy();curves={};unit_data=[]
    for noise in ['const','poisson']:
        unit=fisher_unit_contributions(X,az,np.array([0.]),noise_model=noise,fano=1.,
            rate_floor_abs=1e-9,rate_floor_frac=.02,rectify_for_fi=False,tuning_smooth_sigma_deg=7.5)['F_azimuth'][0]
        f=unit[fw].mean(0);b=unit[bw].mean(0)
        for metric,forward,backward in [('forward_backward_FI_window45',f,b),
            ('forward_backward_FI_exact',unit[az==90][0],unit[az==270][0])]:
            point=forward.sum()/backward.sum()
            draws=(counts@forward)/(counts@backward)
            for i,r in new[(new.metric==metric)&(new.noise_model==noise)].iterrows():
                if r.model=='MSTd 2006':
                    new.loc[i,['model','estimate','ci_low','ci_high','data_reference','n_model','n_data']]=[
                        'MSTd 2010',point,*np.percentile(draws,[2.5,97.5]),point,485,485]
                    oldkey='MSTd 2006__'+metric+'__'+noise
                    boots.pop(oldkey,None);boots['MSTd 2010__'+metric+'__'+noise]=draws
                else:
                    model_draws=boots[r.model.replace('-','_')+'__'+metric+'__'+noise]
                    delta=model_draws-draws
                    new.loc[i,['data_reference','n_data','model_minus_data','difference_ci_low','difference_ci_high']]=[
                        point,485,r.estimate-point,*np.percentile(delta,[2.5,97.5])]
            print(noise,metric,point,np.percentile(draws,[2.5,97.5]),flush=True)
        curves[noise]=unit.sum(1)
        unit_data.append(pd.DataFrame(dict(unit_index=np.arange(485),noise_model=noise,
                          forward_window_FI=f,backward_window_FI=b)))
    # The two pre-existing intermediate headings have already been removed before
    # interpolation. Verify the Poisson result reproduces the existing FI curve.
    cached=pd.read_csv(rw.PUB/'mstd_1d_azimuth_vision_only_pd_width_fi_interpolated_poisson_cardinal_only_fi_curve.csv')
    np.testing.assert_allclose(curves['poisson'],cached.raw_FI,rtol=1e-12,atol=1e-12)
    unchanged=~new.metric.str.startswith('forward_backward_FI_')
    pd.testing.assert_frame_equal(new.loc[unchanged],original.loc[unchanged])
    new.to_csv(OUT/'model_data_unit_bootstrap_comparisons.csv',index=False)
    np.savez_compressed(OUT/'source_data/model_data_bootstrap_distributions.npz',**boots)
    np.savez_compressed(OUT/'source_data/gu2010_485_FI_inputs_and_curves.npz',
                        azimuth_deg=az,interpolated_rates=X,FI_const=curves['const'],FI_poisson=curves['poisson'])
    pd.concat(unit_data).to_csv(OUT/'source_data/gu2010_485_per_unit_FI.csv',index=False)
    metadata=dict(seed=SEED,n_bootstraps=n_boot,unit_bootstrap='independent neuron resampling; original model draws retained',
        forward_sector_deg=[45,135],backward_sector_deg=[225,315],smoothing_sigma_deg=7.5,
        native_headings='0:45:315; 67.5 and 112.5 excluded before interpolation',evaluation_step_deg=15,
        n_forward_backward_reference=485,n_other_neural_reference=246,
        source=str(datafile),source_sha256=hashlib.sha256(datafile.read_bytes()).hexdigest(),
        original_table=str(OLD/'tables/model_data_unit_bootstrap_comparisons.csv'),
        caveat='Larger available sample improves precision but does not establish less selection bias; no matched neuron IDs with Gu2006 assumed.')
    (OUT/'analysis_settings.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return new

def plot(data,fw_noise='const'):
    rw.setup_style()
    metrics=['width_curve_spearman','cosine_RDM_spearman_el0','cosine_RDM_spearman_el45','peak_FI_0_over_45','forward_backward_FI_window45']
    titles=['Tuning-width pattern','RDM at 0°','RDM at 45°','Peak FI: 0° / 45°','FI: forward / backward']
    models=['Macaque','Uniform-L2','Uniform','Noise'];colors=['#8f4d9c','#237f91','#cc8333','#797979']
    fig,axes=plt.subplots(1,5,figsize=(29,6.8));fig.subplots_adjust(left=.07,right=.99,bottom=.28,top=.80,wspace=.65)
    for j,(metric,title,ax) in enumerate(zip(metrics,titles,axes)):
        noise=fw_noise if j==4 else 'const'
        s=data[(data.metric==metric)&data.model.isin(models)]
        if j>=3:s=s[s.noise_model==noise]
        for i,(name,color) in enumerate(zip(models,colors)):
            r=s[s.model==name].iloc[0]
            ax.errorbar(r.estimate,3-i,xerr=[[max(0,r.estimate-r.ci_low)],[max(0,r.ci_high-r.estimate)]],
                        fmt='o',color=color,ms=10,lw=2.5,capsize=5)
        if j>=3:
            reference='MSTd 2010' if j==4 else 'MSTd 2006'
            r=data[(data.model==reference)&(data.metric==metric)&(data.noise_model==noise)].iloc[0]
            ax.axvspan(r.ci_low,r.ci_high,color='black',alpha=.10)
            ax.axvline(r.estimate,color='black',ls='--',lw=2,label='MSTd: estimate + 95% CI')
            ax.text(.5,-.37,'MSTd n = '+str(int(r.n_data)),transform=ax.transAxes,ha='center',fontsize=18)
        elif j==0:ax.axvline(0,color='#999999',ls=':',lw=1.2)
        else:ax.set_xlim(.85,1.005);ax.set_xticks([.85,.90,.95,1.])
        ax.set(yticks=range(4),yticklabels=list(reversed(models)) if j==0 else ['']*4,
               ylim=(-.6,3.6),xlabel='Spearman correlation' if j<3 else ('Ratio (Poisson)' if noise=='poisson' else 'Ratio (constant variance)'))
        ax.set_title(title,fontsize=24,pad=20);ax.tick_params(labelsize=19);ax.xaxis.label.set_size(19)
        rw.style_axis(ax);ax.text(-.13,1.15,chr(97+j),transform=ax.transAxes,fontsize=28)
    axes[-1].legend(loc='lower left',bbox_to_anchor=(-.22,-.78),frameon=False,fontsize=17)
    export.OUT=OUT/'figures';export.STAGE=OUT/'review'
    stem='model_data_quantitative_comparisons_unit_bootstrap'+('' if fw_noise=='const' else '_Poisson_forward_backward')
    export.export(fig,stem);plt.close(fig)

def main():
    for name in ['figures','source_data','review']:(OUT/name).mkdir(parents=True,exist_ok=True)
    with threadpool_limits(1):
        data=update_statistics();plot(data);plot(data,'poisson')

if __name__=='__main__':main()
