"""Exact Figure2 centroid samples and identically defined, mean-scaled models."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-mt16-paper')
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from threadpoolctl import threadpool_limits
import figure5_all_nmf_quantitative_with_centroid_20261127 as shared

OUT=shared.ROOT/'paper_figures_MT16_native26_4mps_bottom33_pinhole90_20261126'
PRIOR=OUT/'diagnostics/all_four_nmf_quantitative_with_centroid'
WORK=OUT/'diagnostics/figure5_figure2_centroid_mean_normalized'
STEM='figure5_model_data_quantitative_comparisons_MT16_nmf_all_four_figure2_centroid_mean_normalized'
FIG2=shared.ROOT/'figure2_larger_text_thicker_lines_20261124/source_data/figure2_mstd_tuning_puzzle_two_elevation_centroid_joint_dense_none_centroid_distance_samples.csv'


def distances(label,z,seed):
    az=np.asarray(z['az_vals']);els=np.asarray(z['el_vals'])
    cube=z['X'].reshape(len(els),len(az),-1)
    a=cube[np.argmin(abs(els))];b=cube[np.argmin(abs(els-45))]
    centroid=np.concatenate([a,b]).mean(axis=0)
    unitsq=(a-centroid)**2
    n=a.shape[1];rng=np.random.default_rng(seed)
    counts=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)])
    raw=np.sqrt(np.einsum('an,bn->ba',unitsq,counts,optimize=False))
    normalized=raw/raw.mean(axis=1,keepdims=True)
    ci=np.percentile(normalized[1:],[2.5,97.5],axis=0)
    np.savez_compressed(WORK/(label+'_distances.npz'),azimuth_deg=az,raw_distance=raw[0],
                        normalized_distance=normalized[0],normalized_ci=ci,
                        raw_distance_bootstrap=raw[1:],normalized_distance_bootstrap=normalized[1:],
                        centroid=centroid,n_units=n)
    return dict(label=label,az=az,raw=raw[0],value=normalized[0],ci=ci,n=n)


def main():
    global WORK, STEM
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directional',action='store_true',help='Append directional differences and RMSE.')
    parser.add_argument('--halfwidth',type=float,default=30.,help='Directional window half-width in degrees.')
    args=parser.parse_args()
    if not np.isfinite(args.halfwidth) or not 0<=args.halfwidth<=45:
        parser.error('--halfwidth must be finite and between0and45degrees.')
    if args.directional:
        WORK=OUT/'diagnostics/figure5_figure2_centroid_mean_normalized_directional'
        STEM=STEM+'_directional_comparisons'
        if args.halfwidth!=30:
            WORK=WORK.with_name(WORK.name+f'_window{args.halfwidth:g}deg')
            STEM+=f'_window{args.halfwidth:g}deg'
    WORK.mkdir(parents=True,exist_ok=True)
    shared.q.OUT=OUT
    neural=shared.q.ex.b.ORIGINAL_FI(shared.q.ex.b.PUB,'RealMSTd')
    real=distances('MSTd population',neural,20261127)
    expected=pd.read_csv(FIG2).query('elevation_deg == 0').sort_values('azimuth_deg')
    np.testing.assert_allclose(real['az'],expected.azimuth_deg,atol=1e-12)
    np.testing.assert_allclose(real['raw'],expected.centroid_distance,rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(real['value'],expected.relative_centroid_distance,atol=1e-12)
    # Retain the Figure2 exports themselves as authoritative point estimates.
    real['raw']=expected.centroid_distance.to_numpy()
    real['value']=expected.relative_centroid_distance.to_numpy()
    profiles=[real]
    for i,(label,key,color) in enumerate(shared.SPECS):
        z,frame=shared.q.load_model('nmf',key)
        profiles.append(distances(label,z,20261128+i))
    table=pd.read_csv(PRIOR/'tables/nmf_quantitative_comparisons.csv')
    with np.load(PRIOR/'source_data/neural_FI_reference_bootstraps.npz') as z:refs=dict(z)
    plt.rcParams.update({'font.family':'Helvetica','font.size':22,'axes.titleweight':'normal',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.8,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(34 if len(profiles)<=5 else 42,15))
    top=fig.add_gridspec(1,3,left=.12,right=.98,bottom=.62,top=.93,wspace=.58)
    bottom=fig.add_gridspec(1,len(profiles),left=.055,right=.98,bottom=.15,top=.43,wspace=.48)
    for j,(metric,title) in enumerate(zip(['width_curve_spearman','peak_FI_0_over_45','forward_backward_FI_window45'],
                                         ['Tuning-width pattern','Peak FI: 0° / 45°','FI: forward / backward'])):
        ax=fig.add_subplot(top[0,j])
        rows=table[(table.metric==metric)&(table.uncertainty=='unit_bootstrap')]
        if j:rows=rows[rows.noise_model=='const']
        for i,(label,key,color) in enumerate(shared.SPECS):
            item=rows[rows.model==label].iloc[0]
            ax.errorbar(item.estimate,len(shared.SPECS)-1-i,xerr=[[max(0,item.estimate-item.ci_low)],[max(0,item.ci_high-item.estimate)]],
                        fmt='o',ms=12,lw=3,capsize=6,color=color)
        if j:
            ref=refs['peak_const' if j==1 else 'fb_poisson'];lo,hi=np.percentile(ref[1:],[2.5,97.5])
            ax.axvspan(lo,hi,color='black',alpha=.1,lw=0);ax.axvline(ref[0],ls='--',lw=2.5,color='black')
            ax.set_xlim(0,max(hi,rows.ci_high.max())*1.15)
        else:ax.set_xlim(min(0,float(rows.ci_low.min()))-.05,1.02)
        ax.set(title=title,yticks=list(range(len(shared.SPECS)-1,-1,-1)),yticklabels=[s[0] for s in shared.SPECS],ylim=(-.5,len(shared.SPECS)-.5),
               xlabel='Spearman correlation' if j==0 else 'Ratio')
        ax.text(-.12,1.12,chr(97+j),transform=ax.transAxes,fontsize=30)
        ax.text(.5,-.26,'MSTd n = '+str(485 if j==2 else 246),transform=ax.transAxes,ha='center',fontsize=20)
        ax.tick_params(width=1.8,length=6,labelsize=21)
    fig.legend([Line2D([0],[0],color='black',lw=2.5,ls='--'),Patch(facecolor='black',alpha=.1)],
               ['MSTd FI ratio estimate','95% neural bootstrap CI'],loc='center',
               bbox_to_anchor=(.57,.515),ncol=2,frameon=False,fontsize=21)
    lo=min(p['ci'].min() for p in profiles);hi=max(p['ci'].max() for p in profiles)
    pad=.06*(hi-lo);ylim=(lo-pad,hi+pad)
    rows=[]
    for i,(profile,color) in enumerate(zip(profiles,['#4c78a8']+[s[2] for s in shared.SPECS])):
        ax=fig.add_subplot(bottom[0,i]);az=profile['az']
        # Closing point repeats0 at360; no smoothing or fitted interpolation.
        close=lambda v:np.r_[v,v[0]]
        x=np.r_[az,360.]
        ax.fill_between(x,close(profile['ci'][0]),close(profile['ci'][1]),color=color,alpha=.18,lw=0)
        ax.plot(x,close(profile['value']),'-o',color=color,lw=3,ms=5)
        if i:
            ax.plot(x,close(real['value']),color='black',ls='--',lw=2.5)
        ax.set(title=profile['label']+f'\nn = {profile["n"]}',xlabel='Azimuth (deg)',
               ylabel='Mean-normalized centroid distance' if i==0 else '',
               xlim=(0,360),xticks=[0,90,180,270,360],ylim=ylim)
        ax.text(-.12,1.17,chr(100+i),transform=ax.transAxes,fontsize=30)
        ax.tick_params(width=1.8,length=6,labelsize=20)
        for k,a in enumerate(az):
            rows.append(dict(population=profile['label'],azimuth_deg=a,raw_centroid_distance=profile['raw'][k],
                             normalized_centroid_distance=profile['value'][k],ci_low=profile['ci'][0,k],ci_high=profile['ci'][1,k]))
    fig.legend([Line2D([0],[0],color='#4c78a8',marker='o',lw=3),
                Line2D([0],[0],color='black',ls='--',lw=2.5),Patch(facecolor='#4c78a8',alpha=.18)],
               ['15° samples; no additional fit','MSTd reference (Figure 2)','95% unit-bootstrap CI'],
               loc='lower center',bbox_to_anchor=(.52,.035),ncol=3,frameon=False,fontsize=21)
    if args.directional:
        from centroid_directional_model_data_comparisons_20261127 import append_panels
        summary=append_panels(fig,profiles,shared,OUT,WORK,primary_halfwidth=args.halfwidth)
        print(summary.to_string(index=False),flush=True)
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/'figures'/(STEM+'.'+ext),dpi=150,bbox_inches='tight',pad_inches=.22)
    fig.savefig(OUT/'review'/(STEM+'.png'),dpi=45,bbox_inches='tight');plt.close(fig)
    pd.DataFrame(rows).to_csv(WORK/'plotted_centroid_distances.csv',index=False)
    (WORK/'METHODS_AND_VALIDATION.json').write_text(json.dumps(dict(
        neural_source=str(FIG2),exact_figure2_neural_values_verified=True,
        centroid='Joint mean of24azimuths at0elevation and24at45elevation, identical for models and neurons.',
        normalization='Each0elevation distance curve divided by its arithmetic mean over24azimuths; bootstrap draws normalized separately.',
        additional_smoothing_or_fitting=False,
        existing_interpolation='Figure2 neural responses were already interpolated to15degree azimuths. These are preserved; not claimed to be native samples.',
        interval='2000unit bootstraps; pointwise95percentile intervals.',
        model_evaluation='Calibrated MT16 at4m/s;14x64units per NMFmodel.',
        interpretation='Relative shape and modulation are comparable; absolute gain and population-size effects are removed. Does not equate raw firing-rate units or validate interpolation.'),indent=2)+'\n')
    print(f'Verified exact Figure2 neural distances; all {len(profiles)} curves use identical centroid and normalization.')
    print(OUT/'figures'/(STEM+'.pdf'))


if __name__=='__main__':
    with threadpool_limits(2):main()
