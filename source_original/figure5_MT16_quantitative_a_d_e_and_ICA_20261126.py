"""Current Figure5 models:width agreement,elevation FI ratio,forward/backward FI.

Primary bootstrap is over units as in the requested previous panels a,d,e.
Model-run bootstrap and horizontal-ring width sensitivities are also saved.
Signed and ICA-ReLU panels use the current18000-feature MT16 fits.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-mt16-paper')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import json,pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import export_MT16_native26_main_figures_20261126 as ex
import manuscript_revision_statistics_20261121 as legacy
import update_centroid_density_all26_figures_20261125 as neural
from real_mstd_fi_forward_backward_stats import fisher_unit_contributions
from widths_only_from_csv_preferredel_or_fixedel_with_inputG import fwhm_beyeler_style

OUT=ex.OUT;FIG=OUT/'figures';CACHE=OUT/'source_data/figure5_current_models';TABLE=OUT/'tables/figure5_current_models'
B=2000;RNG=np.random.default_rng(20261126)
SPECS=[('Macaque-statistics','MacaqueFlow','#d95f02'),('uniform-normalized','NormUniformFlow','#1b9e77')]
ALGORITHMS=['nmf','ica_relu','ica_signed']
TITLES={'nmf':'NMF','ica_relu':'ICA-ReLU (positive mixing weights)','ica_signed':'ICA (signed mixing weights)'}
KW=dict(fano=1.,rate_floor_abs=1e-9,rate_floor_frac=.02,rectify_for_fi=False,tuning_smooth_sigma_deg=7.5)

def counts(n):return RNG.multinomial(n,np.full(n,1/n),size=B).astype(float)
def ci(v):return np.nanpercentile(v,[2.5,97.5])
def ring_pd(R,grid):
    m=grid[:,1]==0;a=np.deg2rad(grid[m,0]);r=R[m]
    V=np.einsum('su,sd->ud',r,np.column_stack([np.cos(a),np.sin(a)]),optimize=False)
    return np.degrees(np.arctan2(V[:,1],V[:,0]))%360

def save(fig,stem):
    for ext in ['pdf','svg','png']:
        path=FIG/(stem+'.'+ext);temp=path.with_name(path.stem+'.temporary.'+ext)
        fig.savefig(temp,format=ext,dpi=150,bbox_inches='tight',pad_inches=.18);temp.replace(path)
    fig.savefig(OUT/'review'/(stem+'.png'),dpi=45,bbox_inches='tight');plt.close(fig)

def load_model(algorithm,key):
    folder=OUT/'source_data'/algorithm
    with np.load(folder/(key+'_population.npz')) as z:data={k:z[k] for k in z.files}
    data['X']=data['summary_response'];data['az_vals']=np.arange(0,360,15.)
    data['el_vals']=np.array([-90.,-45.,0.,45.,90.])
    frame=pd.read_csv(folder/(key+'_preference_width_units.csv'))
    assert len(frame)==896 and data['native_response'].shape==(26,896)
    assert data['X'].shape==(120,896)
    assert np.allclose(frame.PD_az_plot_deg,frame.native26_PD_azimuth)
    return data,frame

def contributions(z,noise):
    return fisher_unit_contributions(z['X'],z['az_vals'],z['el_vals'],noise_model=noise,**KW)['F_azimuth']

def ratios(z,U,C):
    return legacy.fi_ratios(z,U,C)

def refs():
    z=ex.b.ORIGINAL_FI(ex.b.PUB,'RealMSTd')
    G,P,ids,frame=neural.neural_population()
    frame=frame.loc[ids].copy()
    frame['PD_az_plot_deg']=np.degrees(np.arctan2(P[:,1],P[:,0]))%360
    C=np.vstack([np.ones(246),counts(246)])
    W=legacy.width_curve(frame,C)
    with np.load(ex.b.PUB/'centroid_source_data_exports/neural_responses/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz',allow_pickle=True) as raw:
        R=raw['response_hz']
    local=frame.copy();local['PD_az_plot_deg']=ring_pd(R,G)
    local['FWHM_width_deg']=fwhm_beyeler_style(G,R,width_method='fixed_el',fixed_elevation=0.,fine_deg=.5,
        rectify=True,use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
    localW=legacy.width_curve(local,C)
    source=OUT/'source_data/MSTd485_FI_source.npz'
    with np.load(source) as raw:rates=raw['rates'];az=raw['azimuth_deg']
    assert rates.shape==(24,485)
    z485=dict(X=rates,az_vals=az,el_vals=np.array([0.]))
    C485=np.vstack([np.ones(485),counts(485)])
    reference={};unit485={};rows=[]
    for noise in ['const','poisson']:
        reference['peak_'+noise]=ratios(z,contributions(z,noise),C)['peak_FI_0_over_45']
        U=contributions(z485,noise)[0];unit485[noise]=U
        fw=abs((az-90+180)%360-180)<=45;bw=abs((az-270+180)%360-180)<=45
        reference['fb_'+noise]=(C485@U[fw].mean(0))/(C485@U[bw].mean(0))
        for metric,k,n in [('peak_FI_0_over_45','peak_',246),('forward_backward_FI_window45','fb_',485)]:
            v=reference[k+noise];lo,hi=ci(v[1:])
            rows.append(dict(metric=metric,noise_model=noise,estimate=v[0],ci_low=lo,ci_high=hi,n_neurons=n))
    np.testing.assert_allclose(unit485['poisson'],np.load(source)['per_neuron_FI'],rtol=1e-10,atol=1e-10)
    pd.DataFrame(rows).to_csv(TABLE/'neural_FI_reference_ratios.csv',index=False)
    np.savez_compressed(CACHE/'neural_FI_reference_bootstraps.npz',**reference)
    return dict(z=z,width=W,width_ring=localW,reference=reference,unit485=unit485,z485=z485)

def quantify(algorithm,reference):
    rows=[];distributions={};modelcache={}
    blockpicks=RNG.integers(0,14,(B,14))
    blockcounts=np.repeat(np.stack([np.bincount(x,minlength=14) for x in blockpicks]),64,axis=1).astype(float)
    for label,key,color in SPECS:
        z,frame=load_model(algorithm,key);modelcache[key]=(z,frame)
        C=np.vstack([np.ones(896),counts(896)])
        Crun=np.vstack([np.ones(896),blockcounts])
        for uncertainty,Cmodel in [('unit_bootstrap',C),('run_bootstrap',Crun)]:
            widths=legacy.width_curve(frame,Cmodel)
            values=np.array([legacy.rho(a,b) for a,b in zip(widths,reference['width'])])
            point=values[0];lo,hi=ci(values[1:])
            rows.append(dict(algorithm=algorithm,model=label,key=key,metric='width_curve_spearman',
                noise_model='not applicable',uncertainty=uncertainty,estimate=point,ci_low=lo,ci_high=hi,
                n_model=896,n_data=246,n_boot=B,n_valid_width_locations=int(np.sum(np.isfinite(widths[0])&np.isfinite(reference['width'][0])))))
            distributions[key+'_'+uncertainty+'_width_rho']=values[1:]
            for noise in ['const','poisson']:
                result=ratios(z,contributions(z,noise),Cmodel)
                for metric,refkey in [('peak_FI_0_over_45','peak_'),('forward_backward_FI_window45','fb_')]:
                    v=result[metric];lo,hi=ci(v[1:]);matched=reference['reference'][refkey+noise]
                    reference_noise='poisson' if refkey=='fb_' else noise
                    rf=reference['reference'][refkey+reference_noise]
                    delta=v[1:]-rf[1:];dlo,dhi=ci(delta)
                    matched_lo,matched_hi=ci(v[1:]-matched[1:])
                    rows.append(dict(algorithm=algorithm,model=label,key=key,metric=metric,noise_model=noise,
                        uncertainty=uncertainty,estimate=v[0],ci_low=lo,ci_high=hi,n_model=896,
                        n_data=246 if refkey=='peak_' else 485,n_boot=B,data_reference=rf[0],
                        neural_reference_noise=reference_noise,model_minus_data=v[0]-rf[0],
                        difference_ci_low=dlo,difference_ci_high=dhi,
                        matched_noise_data_reference=matched[0],matched_noise_model_minus_data=v[0]-matched[0],
                        matched_noise_difference_ci_low=matched_lo,matched_noise_difference_ci_high=matched_hi))
                    distributions[key+'_'+uncertainty+'_'+noise+'_'+metric]=v[1:]
        # Horizontal-only width sensitivity is kept distinct from the original
        # preferred-elevation width metric requested for panel a.
        local=frame.copy();local['PD_az_plot_deg']=ring_pd(z['native_response'],z['native_headings'])
        local['FWHM_width_deg']=fwhm_beyeler_style(z['dense_headings'],z['summary_response'],width_method='fixed_el',
            fixed_elevation=0.,fine_deg=.5,rectify=True,use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
        wc=legacy.width_curve(local,C)
        v=np.array([legacy.rho(a,b) for a,b in zip(wc,reference['width_ring'])]);lo,hi=ci(v[1:])
        rows.append(dict(algorithm=algorithm,model=label,key=key,metric='width_curve_spearman_horizontal_ring',
            noise_model='not applicable',uncertainty='unit_bootstrap',estimate=v[0],ci_low=lo,ci_high=hi,
            n_model=896,n_data=246,n_boot=B))
    table=pd.DataFrame(rows);table.to_csv(TABLE/(algorithm+'_quantitative_comparisons.csv'),index=False)
    np.savez_compressed(CACHE/(algorithm+'_unit_and_run_bootstraps.npz'),**distributions)
    return table,modelcache

def plot_quantitative(algorithm,table,reference):
    fig,axes=plt.subplots(1,3,figsize=(23,7))
    fig.subplots_adjust(left=.16,right=.985,bottom=.2,top=.77,wspace=.48)
    for j,(ax,metric,title) in enumerate(zip(axes,['width_curve_spearman','peak_FI_0_over_45','forward_backward_FI_window45'],
        ['Tuning-width pattern','Peak FI: 0° / 45°','FI: forward / backward'])):
        q=table[(table.metric==metric)&(table.uncertainty=='unit_bootstrap')]
        if j>0:q=q[q.noise_model=='const']
        for i,(label,key,color) in enumerate(SPECS):
            t=q[q.model==label].iloc[0]
            ax.errorbar(t.estimate,1-i,xerr=[[max(0,t.estimate-t.ci_low)],[max(0,t.ci_high-t.estimate)]],
                fmt='o',ms=11,lw=3,capsize=6,color=color)
        if j:
            ref=reference['reference']['peak_const' if j==1 else 'fb_poisson'];lo,hi=ci(ref[1:])
            ax.axvspan(lo,hi,color='black',alpha=.1,lw=0)
            ax.axvline(ref[0],color='black',lw=2.5,ls='--')
            maximum=max(q.ci_high.max(),hi)*1.18;ax.set_xlim(0,maximum)
            ax.text(.5,-.29,'MSTd n = '+str(246 if j==1 else 485),transform=ax.transAxes,ha='center',fontsize=18)
        else:ax.set_xlim(min(0,float(q.ci_low.min()))-.05,1)
        ax.set(title=title,yticks=[0,1],yticklabels=['uniform-normalized','Macaque-statistics'] if j==0 else ['', ''],
            ylim=(-.6,1.6),xlabel='Spearman correlation' if j==0 else 'Ratio')
        ax.text(-.15,1.2,chr(97+j),transform=ax.transAxes,fontsize=30)
        ax.tick_params(labelsize=20,width=1.8,length=6);ax.title.set_size(25)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend([Line2D([0],[0],color='black',lw=2.5,ls='--'),Patch(facecolor='black',alpha=.1)],
        ['MSTd ratio estimate','95% neural bootstrap CI'],loc='lower center',
        bbox_to_anchor=(.58,-.08),ncol=2,frameon=False,fontsize=16)
    fig.suptitle(TITLES[algorithm]+' | Current MT16 models',fontsize=25,y=.98)
    save(fig,'figure5_model_data_quantitative_comparisons_a_d_e_MT16_'+algorithm)

def ptext(p):return 'p < 0.0001' if p<1e-4 else f'p = {p:.2f}'

def plot_ica_figure5(algorithm,modelcache,reference):
    assert algorithm in ['nmf','ica_relu','ica_signed']
    realprefs=pd.read_csv(ex.ROOT/'manuscript_figure_updates_20261121/source_data/gu2010_fig4D_verified_882_neurons.csv').preferred_azimuth_deg.to_numpy()
    az=reference['z485']['az_vals'];U=reference['unit485']['poisson']
    curve=U.sum(axis=1);fw=abs((az-90+180)%360-180)<=45;bw=abs((az-270+180)%360-180)<=45
    test=ex.b.signflip_and_bootstrap_batched(U[fw].mean(0)-U[bw].mean(0),100000,20260924)
    panels=[dict(label='MSTd population',n_fi=485,n_pref=882,az=az,curve=curve/curve.max(),prefs=realprefs,fi_stats=test)]
    for i,(label,key,color) in enumerate(SPECS):
        z,frame=modelcache[key];el0=np.argmin(abs(z['el_vals']))
        U=contributions(z,'const')[el0];az=z['az_vals'];f=abs((az-90+180)%360-180)<=45;b=abs((az-270+180)%360-180)<=45
        test=ex.b.signflip_and_bootstrap_batched(U[f].mean(0)-U[b].mean(0),100000,20261125+i)
        F=U.sum(axis=1)
        panels.append(dict(label=label+' model',n_fi=896,n_pref=896,az=az,curve=F/F.max(),
            prefs=ring_pd(z['native_response'],z['native_headings']),fi_stats=test))
    fig,axes=plt.subplots(2,3,figsize=(28,15))
    fig.subplots_adjust(left=.08,right=.98,bottom=.1,top=.88,wspace=.35,hspace=.6)
    statsrows=[];unitrows=[];curverows=[]
    for i,(panel,ax,below) in enumerate(zip(panels,axes[0],axes[1])):
        az=panel['az'];curve=panel['curve'];dense=np.arange(360.)
        y=PchipInterpolator(np.r_[az-360,az,az+360],np.tile(curve,3))(dense)
        ax.plot(np.r_[dense,360],np.r_[y,y[0]],color='#254e70',lw=4)
        ax.set(ylim=(0,1.25),title=panel['label']+f'\nN = {panel["n_fi"]}',ylabel='Normalized FI' if i==0 else '')
        ax.text(.5,.97,'Sign-flip '+ptext(panel['fi_stats']['signflip_p_one_sided_forward_gt_backward']),
            transform=ax.transAxes,ha='center',va='top',fontsize=21)
        prefs=panel['prefs'];pst=ex.b.preference_stats(prefs,20261125+i)
        below.hist(prefs,bins=np.arange(0,361,15),color='#527c9c',edgecolor='white',lw=.6)
        below.set_ylim(0,below.get_ylim()[1]*2.05)
        below.set(title=panel['label']+f'\nN = {len(prefs)}',ylabel='Neurons / model units' if i==0 else '')
        below.text(.5,.97,f'Forward: {pst["n_forward"]}; backward: {pst["n_backward"]}\n'+
            'Binomial '+ptext(pst['binomial_p'])+'\nSign-flip '+ptext(pst['signflip_p_one_sided_forward_gt_backward']),
            transform=below.transAxes,ha='center',va='top',fontsize=21,linespacing=1.3)
        for axis,xlabel in [(ax,'Azimuth (deg)'),(below,'Preferred azimuth (deg)')]:
            axis.axvspan(45,135,color='#1b9e77',alpha=.1,lw=0);axis.axvspan(225,315,color='#d95f02',alpha=.1,lw=0)
            axis.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel=xlabel)
        statsrows.extend([dict(population=panel['label'],analysis='FI',**panel['fi_stats']),
                          dict(population=panel['label'],analysis='preferred_direction',**pst)])
        unitrows.extend(dict(population=panel['label'],unit=j,preferred_azimuth_deg=a) for j,a in enumerate(prefs))
        curverows.extend(dict(population=panel['label'],azimuth_deg=a,normalized_FI=f) for a,f in zip(az,curve))
    for ax,letter in zip(axes.ravel(),'abcdef'):
        ax.text(-.17,1.15,letter,transform=ax.transAxes,fontsize=34);ax.title.set_size(29);ax.tick_params(labelsize=24,width=1.8,length=7)
    fig.suptitle(TITLES[algorithm]+' | Horizontal-ring preferred azimuths',fontsize=26,y=.99)
    stem='figure5_forward_backward_FI_and_preference_horizontal_ring_preferences_'+algorithm
    save(fig,stem)
    pd.DataFrame(statsrows).to_csv(TABLE/(stem+'_statistics.csv'),index=False)
    pd.DataFrame(unitrows).to_csv(CACHE/(stem+'_unit_preferences.csv'),index=False)
    pd.DataFrame(curverows).to_csv(CACHE/(stem+'_FI_curves.csv'),index=False)

def main():
    for p in [CACHE,TABLE]:p.mkdir(parents=True,exist_ok=True)
    assert (ex.bank.OUT/'COMPLETE.json').exists(),'Finish current MT16 ICA fits first'
    plt.rcParams.update({'font.family':'Helvetica','font.size':23,'axes.titleweight':'normal',
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.8,'svg.fonttype':'none','pdf.fonttype':42})
    reference=refs();tables=[]
    for algorithm in ALGORITHMS:
        table,models=quantify(algorithm,reference);tables.append(table)
        plot_quantitative(algorithm,table,reference)
        if algorithm!='nmf':plot_ica_figure5(algorithm,models,reference)
        print('COMPLETE',algorithm,flush=True)
    pd.concat(tables,ignore_index=True).to_csv(TABLE/'all_methods_quantitative_comparisons.csv',index=False)
    settings=dict(current_MT_shape=[15,15,16,5],training_runs=14,units_per_run=64,test_translation_m_s=4,
        model_variants=['Macaque-statistics(bottom33%azimuthKDEsigma10deg)','uniform-normalized'],
        algorithms=ALGORITHMS,bootstrap_draws=B,width_window_deg=45,width_stride_deg=10,min_units_per_width_window=6,
        primary_width='preferred-elevation FWHM and native26preferredazimuth,as in current tuning-space figures',
        primary_neural_width_n=246,horizontal_width_sensitivity='both datasets use0elevation width and native-ring vector sum',
        FI_tuning_smoothing_sigma_deg=7.5,FI_forward_backward_windows_deg=45,
        FI_elevation_reference='Gu2006n246,fixedvariance,as in prior paneld',
        FI_forward_backward_reference='Gu2010n485,independentPoisson,as in current Figure5',
        FI_model_primary='fixedvariance; matchedPoisson and matchedconstant reference sensitivities saved',
        uncertainty='unit-bootstrap95%percentile CIs; run-bootstrap sensitivity also saved;conditional on training set and fits',
        ICA='current exactfullSVD64 whitenedFastICA; mixing-basis projections,not coefficients',
        ICA_ReLU='positive part of mixing basis before MT projection',
        ICA_signed='signed mixing projections; summary curves offset by per-unit min over full evaluation grid,matching existing pipeline',
        signed_caveat='signedreadout is algebraic control;its Poisson sensitivity depends on selected baseline',
        preference_histograms='0elevation native8azimuth vector sum;all896units once')
    (TABLE/'METHODS_AND_REFERENCES.json').write_text(json.dumps(settings,indent=2))
    (TABLE/'FIGURE_CAPTION.txt').write_text(
        'Quantitative comparison of current MT16 models with MSTd. Panels a-c reproduce the previous\n'
        'comparison panels a,d,e:width-pattern Spearman correlation,peakFIat0versus45elevation,and\n'
        'forward/backwardFIaveraged over+/-45degree azimuth sectors. Points show the896-unit model\n'
        'estimate,error bars show2000unit-bootstrap95%percentile intervals. Widths use the current\n'
        'preferred-elevation FWHM summaries,native26preferredazimuths,and45degree running windows\n'
        'sampled every10degrees;neuronal width/elevation references use246Gu2006neurons. The final\n'
        'panel uses485Gu2010vision-only neurons and the exact Poisson FIreference from Figure5.\n'
        'Black dashed lines and shading show neural ratio estimates and95%unit-bootstrap intervals.\n'
        'Model FIuses fixedvariance in the primary plots;the final neural FIuses independentPoisson\n'
        'noise,to match the displayed Figure5curves. Both matched-noise sensitivities are exported.\n'
        'All FIuses circular Gaussian tuning smoothing sigma7.5degrees and the same derivative code.\n'
        'Run-block bootstrap sensitivities and a strictly horizontal-ring width comparison are saved.\n'
        'Bootstrap intervals describe fitted-population uncertainty,not independent training datasets.\n')

if __name__=='__main__':
    with threadpool_limits(1):main()
