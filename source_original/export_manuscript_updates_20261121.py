#!/usr/bin/env python3
"""Revise cached large-font figures without changing their original generators."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-revision-20261121')
from pathlib import Path
import pickle,json,shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
import export_large_text_mstd_figures_20261105 as large

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'manuscript_figure_updates_20261121'
CACHE=large.STAGE
FIG=OUT/'figures';REVIEW=OUT/'review'

def load(index):
    with (CACHE/(large.STEMS[index]+'.pickle')).open('rb') as stream:
        fig=pickle.load(stream)
    FigureCanvasAgg(fig)
    large.double_text(fig);large.layout(fig,index)
    return fig

def save(fig,stem):
    large.OUT=FIG;large.STAGE=REVIEW
    large.export(fig,stem)
    plt.close(fig)

def convention(fig):
    ax=fig.axes[0].inset_axes([.57,.56,.34,.42])
    ax.set(xlim=(-1.7,1.7),ylim=(-1.8,1.8));ax.axis('off')
    ax.set_facecolor('white')
    for x,y,label,ha,va in [(1,0,'0°\nRight','left','center'),(-1,0,'180°\nLeft','right','center'),
                          (0,1,'90° Forward','center','bottom'),(0,-1,'270° Backward','center','top')]:
        ax.annotate('',xy=(x*.8,y*.8),xytext=(0,0),arrowprops=dict(arrowstyle='->',lw=1.8,color='#444444'))
        ax.text(x,y,label,ha=ha,va=va,fontsize=15,family='Helvetica')

def ordering(fig):
    # A separate strip avoids squeezing labels into the 26-cell RDMs.
    ax=fig.add_axes([.065,-.08,.56,.105]);ax.axis('off');ax.set(xlim=(0,26),ylim=(-1.8,3.8))
    colors=['#b9c9d3','#d6e7ee','#bcd9e3','#d6e7ee','#b9c9d3']
    blocks=[(0,1,'−90° pole'),(1,8,'−45°'),(9,8,'0°'),(17,8,'+45°'),(25,1,'+90° pole')]
    for (start,width,label),color in zip(blocks,colors):
        ax.add_patch(Rectangle((start,0),width,1,facecolor=color,edgecolor='white',lw=1))
        ax.text(start+width/2,1.6,label,ha='center',fontsize=19)
        if width==8:
            for k in range(1,8):ax.plot([start+k]*2,[0,1],color='white',lw=1)
    ax.text(13,3.2,'RDM order: elevation outer, azimuth inner',ha='center',fontsize=23)
    ax.text(13,-1.0,'Within each ring: 0°, 45°, 90°, …, 315°',ha='center',fontsize=21)

def combined_five():
    # Reuse the exact two updated rows, preserving their line and statistical data.
    # Native source matrices and panel statistics remain in source_data/.
    large.rw.setup_style()
    curves=pd.read_csv(large.PREVIOUS/(large.STEMS[3]+'_curves.csv'))
    stats=pd.read_csv(large.PREVIOUS/(large.STEMS[3]+'_statistics.csv'))
    histstats=pd.read_csv(large.PUB/(large.STEMS[4]+'_population_stats.csv'))
    data=pd.read_csv(OUT/'source_data/gu2010_fig4D_verified_882_neurons.csv')
    prefcol=[c for c in data if 'manuscript' in c or c=='preferred_azimuth_deg'][0]
    prefs=[data[prefcol].to_numpy()]
    for key in ['MacaqueFlow','NormUniformFlow']:
        prefs.append(large.rw.load_frames([key])[key].PD_az_plot_deg.to_numpy())
    fig,axes=plt.subplots(2,3,figsize=(26,14))
    fig.subplots_adjust(left=.07,right=.985,bottom=.09,top=.91,hspace=.48,wspace=.38)
    titles=['MSTd (Gu 2010, visual-only)\nN = 485','Macaque-statistics model\nN = 896','Uniform-L2 model\nN = 896']
    import figure7_fi_forward_backward_1d485 as fi
    for j,(_,r) in enumerate(stats.iterrows()):
        d=curves[curves.population==r.population];ax=axes[0,j]
        fi.plot_curve_panel(ax,d.azimuth_deg.to_numpy(),d.normalized_FI.to_numpy(),titles[j],chr(97+j),
                           r.signflip_p_one_sided_forward_gt_backward,ylabel='Normalized Fisher information' if j==0 else '')
        ax.set_ylim(0,1.26)
    for j,(az,(_,r)) in enumerate(zip(prefs,histstats.iterrows())):
        ax=axes[1,j]
        ax.hist(az%360,bins=np.arange(0,361,15),color='#527c9c',edgecolor='white',linewidth=.6)
        ax.axvspan(45,135,color='#1b9e77',alpha=.10,lw=0);ax.axvspan(225,315,color='#d95f02',alpha=.10,lw=0)
        ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel='Preferred azimuth (deg)',ylabel='Neurons' if j==0 else '')
        ax.set_title(['MSTd (Gu 2010, visual-only)\nN = 882',titles[1],titles[2]][j])
        old=load(4).axes[j]
        annotation=[t.get_text() for t in old.texts if 'Forward:' in t.get_text()][0]
        ax.text(.5,.96,annotation,transform=ax.transAxes,ha='center',va='top',fontsize=19)
        ax.set_ylim(0,ax.get_ylim()[1]*1.85)
        large.rw.style_axis(ax);ax.text(-.12,1.12,chr(100+j),transform=ax.transAxes,fontsize=29)
    for ax in axes.ravel():
        ax.title.set_size(25);ax.title.set_weight('normal');ax.xaxis.label.set_size(23);ax.yaxis.label.set_size(23)
        ax.tick_params(labelsize=21,width=2,length=7)
        for spine in ax.spines.values():spine.set_linewidth(2)
        for t in ax.texts:
            if len(t.get_text())==1:t.set_size(29)
            elif t.get_text().startswith('p'):t.set_size(21)
    save(fig,'figure5_forward_backward_FI_and_preference')

def comparison_plot():
    d=pd.read_csv(OUT/'tables/model_data_unit_bootstrap_comparisons.csv')
    metrics=['width_curve_spearman','cosine_RDM_spearman_el0','cosine_RDM_spearman_el45','peak_FI_0_over_45','forward_backward_FI_window45']
    titles=['Tuning-width pattern','RDM at 0°','RDM at 45°','Peak FI: 0° / 45°','FI: forward / backward']
    models=['Macaque','Uniform-L2','Uniform','Noise'];colors=['#8f4d9c','#237f91','#cc8333','#797979']
    fig,axes=plt.subplots(1,5,figsize=(29,6));fig.subplots_adjust(left=.07,right=.99,bottom=.2,top=.82,wspace=.65)
    for j,(metric,title,ax) in enumerate(zip(metrics,titles,axes)):
        s=d[(d.metric==metric)&d.model.isin(models)]
        if j>=3:s=s[s.noise_model=='const']
        for i,(name,color) in enumerate(zip(models,colors)):
            r=s[s.model==name].iloc[0]
            ax.errorbar(r.estimate,3-i,xerr=[[max(0,r.estimate-r.ci_low)],[max(0,r.ci_high-r.estimate)]],fmt='o',color=color,ms=10,lw=2.5,capsize=5)
        if j>=3:
            r=d[(d.model=='MSTd 2006')&(d.metric==metric)&(d.noise_model=='const')].iloc[0]
            ax.axvspan(r.ci_low,r.ci_high,color='black',alpha=.10);ax.axvline(r.estimate,color='black',ls='--',lw=2,label='MSTd: estimate + 95% CI')
        elif j==0:ax.axvline(0,color='#999999',ls=':',lw=1.2)
        else:ax.set_xlim(.85,1.005);ax.set_xticks([.85,.90,.95,1.])
        ax.set(yticks=range(4),yticklabels=list(reversed(models)) if j==0 else ['']*4,ylim=(-.6,3.6),xlabel='Spearman correlation' if j<3 else 'Ratio')
        ax.set_title(title,fontsize=24,pad=20);ax.tick_params(labelsize=19)
        ax.xaxis.label.set_size(20);large.rw.style_axis(ax)
        ax.text(-.13,1.15,chr(97+j),transform=ax.transAxes,fontsize=28)
    axes[-1].legend(loc='lower left',bbox_to_anchor=(-.2,-.5),frameon=False,fontsize=17)
    save(fig,'model_data_quantitative_comparisons_unit_bootstrap')

def main():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--only',type=int,nargs='*');args=parser.parse_args()
    FIG.mkdir(parents=True,exist_ok=True);REVIEW.mkdir(exist_ok=True)
    large.rw.setup_style()
    manifest=[]
    for i,stem in enumerate(large.STEMS):
        if args.only is not None and i not in args.only:continue
        fig=load(i)
        if i==0:convention(fig)
        if i==2:
            # The inherited MST cache is z-scored, unlike the raw-response MT and
            # flow panels. Preserve it and also supply the consistent raw version.
            from scipy.spatial.distance import pdist,squareform
            alt=pickle.loads(pickle.dumps(fig));FigureCanvasAgg(alt)
            z=large.rw.load_rdm_summary(large.PUB,'NormUniformFlow',0)
            D=squareform(pdist(z['X'],'cosine'))
            ax=next(a for a in alt.axes if a.get_title()=='Model MST RDM')
            im=ax.images[0];im.set_data(D);im.set_clim(0,float(D.max()))
            bar=im.colorbar;bar.update_normal(im)
            bar.set_ticks([0,D.max()/2,D.max()],labels=['0',f'{D.max()/2:.2f}',f'{D.max():.2f}'])
            np.savez_compressed(OUT/'source_data/figure4_raw_MST_RDM_alternative.npz',X=z['X'],RDM=D,azimuth_deg=z['azimuths'])
            save(alt,stem+'_cosine_nozscore')
        if i==3:fig.axes[0].set_title('MSTd population\nGu 2010, visual-only; N = 485',fontsize=28)
        if i==4:
            fig.axes[0].set_title('MSTd\nGu 2010, visual-only; N = 882',fontsize=28)
            az=pd.read_csv(OUT/'source_data/gu2010_fig4D_verified_882_neurons.csv').preferred_azimuth_deg.to_numpy()
            for patch in fig.axes[0].patches:
                if isinstance(patch,Rectangle) and patch.get_width()>0:
                    lo=patch.get_x();hi=lo+patch.get_width()
                    patch.set_height(np.sum((az>=lo)&(az<hi)))
        if i==5:ordering(fig)
        if i==7:
            fig.axes[23].set_title('Preferred-direction\ndensity',fontsize=25,pad=12)
            fig.axes[26].set_ylabel('Relative density',fontsize=17)
            # Retain a heatmap alternative; scatter is the primary revised version.
            with (REVIEW/'toy_heatmap_before_scatter.pickle').open('wb') as stream:pickle.dump(fig,stream)
            save(fig,stem+'_heatmap')
            with (REVIEW/'toy_heatmap_before_scatter.pickle').open('rb') as stream:fig=pickle.load(stream)
            FigureCanvasAgg(fig);large.STAGE=OUT/'source_data'
            large.replace_density_with_scatter(fig)
            stem+='_mstd_preferred_heading_scatter'
        if i==8:
            from matplotlib.text import Text
            for t in fig.findobj(Text):
                t.set_text(t.get_text().replace('Isonormal embedding','Orthonormal embedding').replace('isonormal map','orthonormal map'))
        save(fig,stem)
        manifest.append(dict(source_cache=str(CACHE/(large.STEMS[i]+'.pickle')),output=stem,index=i))
    if args.only is None or any(i in args.only for i in (3,4)):combined_five()
    comparison_plot()
    path=OUT/'figure_manifest.json'
    manifest=[dict(index=i,paper_figure=[2,3,4,5,5,6,7,8,8][i],
                   source_cache=str(CACHE/(s+'.pickle')),
                   output=s+('_mstd_preferred_heading_scatter' if i==7 else ''))
              for i,s in enumerate(large.STEMS)]
    path.write_text(json.dumps(manifest,indent=2)+'\n')

if __name__=='__main__':main()
