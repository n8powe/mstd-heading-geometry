"""Full model tuning figures collected beneath the discussion-summary figures."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-diagnostic-model-results')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import json,shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
from threadpoolctl import threadpool_limits
import combined_geometry_prior_diagnostics_20261126 as study

PARENT=study.OUT;OUT=PARENT/'06_summary_for_Xuexin/figures/model_results'
CONDITIONS={'baseline':('normalization','Baseline:4m/s'),
    'speed_0.5':('speed','Slow translation:0.5m/s'),
    'speed_16':('speed','Fast translation:16m/s'),
    'speed_32':('speed','Very fast translation:32m/s'),
    'center_near':('depth','Near central surfaces:4m/s'),
    'rim_near':('depth','Near peripheral surfaces:4m/s')}

def line(ax,az,y,**kw):
    fine=np.linspace(0,360,721)
    curve=PchipInterpolator(np.r_[az,360],np.r_[y,y[0]])(fine)
    ax.plot(fine,curve,**kw)

def main():
    if not (PARENT/'COMPLETE.json').exists():raise RuntimeError('Full matched analysis must finish before export')
    for p in [OUT,OUT/'normalization',OUT/'speed',OUT/'depth',OUT/'source_data',OUT/'review']:p.mkdir(exist_ok=True)
    source=PARENT/'05_prior_normalization_depth_speed_interactions/source_data'
    for prior in study.PRIORS:
        study.link(source/prior,OUT/'source_data'/prior)
    for name in ['population_metrics_cluster_bootstrap.csv','paired_prior_interaction_contrasts.csv','INPUT_PROVENANCE.json']:
        shutil.copy2(source.parent/name,OUT/'source_data'/name)
    with np.load(study.prior_folder('uniform')/'models/none/evaluation.npz') as z:az=z['az_vals'];el=z['el_vals']
    plt.rcParams.update({'font.family':'Helvetica','font.size':14,'axes.titlesize':16,'axes.labelsize':14,
        'axes.titleweight':'normal','axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.6,
        'xtick.labelsize':12,'ytick.labelsize':12,'lines.linewidth':2.8,'svg.fonttype':'none','pdf.fonttype':42})
    manifest=[]
    for prior,priorlabel in study.PRIORS.items():
        # Existing matched baseline figures supply the constant-variance counterpart
        # and the all-metric bootstrap summary; omit older uncensored activity plots.
        for stem in ['normalization_tuning_overview_14runs','normalization_comparison_bootstrap_14runs']:
            ending='_constant_variance_FI' if 'overview' in stem else ''
            target=OUT/'normalization'/f'{prior}_{stem}{ending}'
            for ext in ['pdf','svg','png']:
                shutil.copy2(study.prior_folder(prior)/'figures'/(stem+'.'+ext),target.with_suffix('.'+ext))
            manifest.append(dict(prior=prior,condition='baseline',figure=str(target.relative_to(OUT)),type='copied complete matched result'))
        for condition,(category,title) in CONDITIONS.items():
            fig,axes=plt.subplots(9,6,figsize=(29,36),squeeze=False)
            fig.subplots_adjust(left=.075,right=.97,bottom=.035,top=.96,hspace=.48,wspace=.5)
            for row,(scheme,label) in enumerate(study.d.SCHEMES.items()):
                with np.load(source/prior/scheme/f'{condition}.npz') as z:data={k:z[k] for k in z.files}
                assert data['native_response'].shape==(26,896)
                a=axes[row]
                a[0].scatter(data['PD_az_plot_deg'],data['PD_el_plot_deg'],s=15,alpha=.4,color='#2878a0',edgecolors='none')
                a[0].set(ylim=(-90,90),yticks=[-90,0,90],ylabel='Preferred elevation (deg)')
                a[0].text(-.22,1.05,f'{chr(97+row)}  {label}',transform=a[0].transAxes,fontsize=17,va='bottom')
                a[1].scatter(data['PD_az_plot_deg'],data['FWHM_width_deg'],s=15,alpha=.35,color='#2878a0',edgecolors='none')
                a[1].set_ylabel('Width (deg)')
                F=data['FI_poisson'];indices=[np.argmin(abs(el-v)) for v in [-45,0,45]]
                scale=F[indices].max();assert np.isfinite(scale) and scale>0
                for elevation,color,ls in [(-45,'#2878a0','--'),(0,'#d95f02','-'),(45,'#629849',':')]:
                    line(a[2],az,F[np.argmin(abs(el-elevation))]/scale,color=color,ls=ls,label=f'{elevation}°')
                a[2].set_ylim(-.02,1.16);a[2].set_ylabel('Relative FI')
                if row==0:a[2].legend(loc='upper center',ncol=3,fontsize=10,frameon=False,columnspacing=.65,handlelength=1.5)
                lo=min(data['RDM0'].min(),data['RDM45'].min());hi=max(data['RDM0'].max(),data['RDM45'].max())
                for ax,rdm in [(a[3],data['RDM0']),(a[4],data['RDM45'])]:
                    im=ax.imshow(rdm,origin='lower',extent=[-7.5,352.5,-7.5,352.5],cmap='YlGnBu',vmin=lo,vmax=hi,interpolation='nearest')
                    ax.set_ylabel('Azimuth (deg)');ax.set_yticks([0,90,180,270])
                bar=fig.colorbar(im,ax=[a[3],a[4]],fraction=.025,pad=.025,shrink=.75)
                bar.set_ticks([lo,hi]);bar.set_ticklabels([f'{lo:.2g}',f'{hi:.2g}']);bar.ax.tick_params(labelsize=12)
                bar.set_label('Cosine distance',fontsize=11)
                radius=data['centroid_distance_el0'];line(a[5],az,radius/radius.mean(),color='#2878a0')
                a[5].plot(az,radius/radius.mean(),'o',ms=4,color='#2878a0');a[5].set_ylabel('Distance / angular mean')
                for ax in a:
                    ax.set_xlim(-7.5,352.5) if ax in [a[3],a[4]] else ax.set_xlim(0,360)
                    ax.set_xticks([0,90,180,270]);ax.tick_params(width=1.5,length=5)
                if row==8:
                    for col,ax in enumerate(a):ax.set_xlabel('Preferred azimuth (deg)' if col in [0,1] else 'Azimuth (deg)')
            headers=['Preferred headings','Tuning widths','Poisson FI','Cosine RDM at0°','Cosine RDM at45°','Centroid distance at0°']
            for ax,header in zip(axes[0],headers):ax.set_title(header,pad=44)
            fig.suptitle(f'{priorlabel} | {title} |14runs,896units per normalization method',fontsize=23,y=.99)
            target=OUT/category/f'{prior}_{condition}_all9_normalizations_tuning_space_Poisson_FI'
            for ext in ['pdf','svg','png']:fig.savefig(Path(str(target)+'.'+ext),dpi=140,bbox_inches='tight',pad_inches=.2)
            fig.savefig(OUT/'review'/(target.name+'.png'),dpi=35,bbox_inches='tight');plt.close(fig)
            manifest.append(dict(prior=prior,condition=condition,figure=str(target.relative_to(OUT)),type='all9methods,PoissonFI'))
            print('SAVED',prior,condition,flush=True)
    pd.DataFrame(manifest).to_csv(OUT/'FIGURE_MANIFEST.csv',index=False)
    (OUT/'README_AND_CAPTIONS.txt').write_text(
        'UPDATED MODEL RESULTS — COMPLETE MATCHED STUDY\n\n'
        'normalization/: all9methods under each prior at baseline, including full tuning grids and bootstrap comparisons.\n'
        'speed/: full tuning grids at0.5,16,32m/s. Baseline4m/s is in normalization/.\n'
        'depth/: full tuning grids with near central or peripheral surfaces at4m/s.\n'
        'All new grids have9rows,one per normalization method. Columns are native26vector-sum preferred heading scatter,\n'
        'preferred-elevation FWHM,FI,0/45degreecosineRDMs,and0degreecentroid radius.14runs x64units=896per row.\n'
        'New grids use independent-Poisson FI with7.5degreecircular Gaussian tuning smoothing. One FI scale spans-45/0/+45\n'
        'within each population; curves are NOT individually normalized. Periodic PCHIP is display-only.\n'
        'The two RDM elevations share one color scale per row,with explicit endpoint values. No zscoring.\n'
        'Centroids use26unique sphere headings,not projected/MDS coordinates. Radius is divided by its angular mean for display.\n'
        'Copied baseline overview files explicitly marked constant_variance_FI give the other noise assumption.\n'
        'Uniform/macaque priors share all elevation/speed/rotation draws; only azimuth sampling differs.\n'
        'Test speeds/depths vary with fixed weights and training-fitted normalization statistics.\n'
        'The full response arrays for every scheme/condition are linked under source_data/,including conditions not plotted here.\n'
        'Mean-activity figures are kept in the parent summary: elevation-collapsed,all255versus246existing-filteredMSTd,\n'
        'with an equal-neuron-weight control. Earlier uncollapsed activity plots are not copied into this collection.\n')
    for entry in manifest:
        for ext in ['pdf','svg','png']:assert (OUT/(entry['figure']+'.'+ext)).is_file()
    study.d.atomic_json(OUT/'COMPLETE.json',dict(figures=len(manifest),new_full_tuning_figures=12,
        complete_runs_per_scheme=14,units_per_scheme=896,all9_methods_in_each_new_grid=True))

if __name__=='__main__':
    with threadpool_limits(1):main()
