"""Keep comparisons a-c, replace centroid ratios with raw-distance profiles."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-mt16-paper')
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from threadpoolctl import threadpool_limits
import figure5_all_nmf_quantitative_with_centroid_20261127 as source

OUT=source.ROOT/'paper_figures_MT16_native26_4mps_bottom33_pinhole90_20261126'
WORK=OUT/'diagnostics/all_four_nmf_quantitative_with_centroid'
STEM='figure5_model_data_quantitative_comparisons_MT16_nmf_all_four_actual_centroid_distances'


def main():
    source.OUT=OUT;source.WORK=WORK;source.q.OUT=OUT
    path=source.q.ex.b.PUB/'centroid_source_data_exports/neural_responses/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz'
    with np.load(path,allow_pickle=True) as z:
        R=z['response_hz'];G=np.column_stack([z['stim_azimuth_deg'],z['stim_elevation_deg']])
    point,angles=source.centroid_metrics('MSTd population',R,G,20261127)
    points=[point]
    for i,(label,key,color) in enumerate(source.SPECS):
        data,frame=source.q.load_model('nmf',key)
        point,_=source.centroid_metrics(label,data['native_response'],data['native_headings'],20261128+i,angles)
        points.append(point)
    table=pd.read_csv(WORK/'tables/nmf_quantitative_comparisons.csv')
    with np.load(WORK/'source_data/neural_FI_reference_bootstraps.npz') as z:
        refs={k:z[k] for k in z.files}
    plt.rcParams.update({'font.family':'Helvetica','font.size':22,'axes.titleweight':'normal',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.8,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(34,15))
    top=fig.add_gridspec(1,3,left=.12,right=.98,bottom=.62,top=.93,wspace=.58)
    bottom=fig.add_gridspec(1,5,left=.055,right=.98,bottom=.15,top=.43,wspace=.48)
    for j,(metric,title) in enumerate(zip(['width_curve_spearman','peak_FI_0_over_45','forward_backward_FI_window45'],
                                          ['Tuning-width pattern','Peak FI: 0° / 45°','FI: forward / backward'])):
        ax=fig.add_subplot(top[0,j])
        rows=table[(table.metric==metric)&(table.uncertainty=='unit_bootstrap')]
        if j:rows=rows[rows.noise_model=='const']
        for i,(label,key,color) in enumerate(source.SPECS):
            item=rows[rows.model==label].iloc[0]
            ax.errorbar(item.estimate,3-i,xerr=[[max(0,item.estimate-item.ci_low)],[max(0,item.ci_high-item.estimate)]],
                        fmt='o',ms=12,lw=3,capsize=6,color=color)
        if j:
            ref=refs['peak_const' if j==1 else 'fb_poisson'];lo,hi=np.percentile(ref[1:],[2.5,97.5])
            ax.axvspan(lo,hi,color='black',alpha=.1,lw=0)
            ax.axvline(ref[0],ls='--',lw=2.5,color='black')
            ax.set_xlim(0,max(hi,rows.ci_high.max())*1.15)
        else:ax.set_xlim(min(0,float(rows.ci_low.min()))-.05,1.02)
        ax.set(title=title,yticks=[3,2,1,0],yticklabels=[s[0] for s in source.SPECS],
               ylim=(-.5,3.5),xlabel='Spearman correlation' if j==0 else 'Ratio')
        ax.text(-.12,1.12,chr(97+j),transform=ax.transAxes,fontsize=30)
        ax.text(.5,-.26,'MSTd n = '+str(485 if j==2 else 246),transform=ax.transAxes,ha='center',fontsize=20)
        ax.tick_params(width=1.8,length=6,labelsize=21)
    fig.legend([Line2D([0],[0],color='black',lw=2.5,ls='--'),Patch(facecolor='black',alpha=.1)],
               ['MSTd FI ratio estimate','95% neural bootstrap CI'],loc='center',
               bbox_to_anchor=(.57,.515),ncol=2,frameon=False,fontsize=21)
    rows=[]
    specs=[('MSTd population',None,'#4c78a8')]+source.SPECS
    for i,((label,key,color),point) in enumerate(zip(specs,points)):
        ax=fig.add_subplot(bottom[0,i])
        with np.load(WORK/'source_data'/(label+'_centroid_bootstrap.npz')) as z:
            az=z['fitted_azimuth_deg'];distance=z['fitted_distance'];ci=z['fitted_distance_ci']
            native_az=z['native_azimuth_deg'];native_distance=z['native_distance']
            values=z['comparison_distances'];directions=np.array([angles[0,0],angles[0,1],0.,180.])
        ax.fill_between(az,ci[0],ci[1],color=color,alpha=.18,lw=0)
        ax.plot(az,distance,color=color,lw=3.5)
        ax.scatter(native_az,native_distance,color='.35',s=55,zorder=3)
        for indices,marker in [([0,1],'D'),([2,3],'o')]:
            ax.scatter(directions[indices],values[0,indices],s=115,marker=marker,
                       facecolor=color if marker=='D' else 'white',edgecolor=color,lw=2,zorder=4)
        ax.set(title=label+'\n'+('n = 246' if i==0 else 'n = 896'),
               xlabel='Azimuth (deg)',ylabel='Centroid distance (spikes/s)' if i==0 else 'Centroid distance (model units)',
               xlim=(0,360),xticks=[0,90,180,270,360])
        ax.text(-.12,1.17,chr(100+i),transform=ax.transAxes,fontsize=30)
        ax.tick_params(width=1.8,length=6,labelsize=20)
        if ax.yaxis.get_offset_text() is not None:ax.yaxis.get_offset_text().set_size(18)
        lower,upper=np.percentile(values[1:],[2.5,97.5],axis=0)
        for j,name in enumerate(['Forward region','Backward region','Right','Left']):
            rows.append(dict(population=label,location=name,azimuth_deg=directions[j],distance=values[0,j],
                             ci_low=lower[j],ci_high=upper[j],n_units=point['n_units']))
    fig.legend([Line2D([0],[0],color='.35',marker='o',ls='None'),
                Line2D([0],[0],color='#4c78a8',lw=3),Patch(facecolor='#4c78a8',alpha=.18),
                Line2D([0],[0],marker='D',ls='None',color='#4c78a8'),
                Line2D([0],[0],marker='o',markerfacecolor='white',ls='None',color='#4c78a8')],
               ['Measured headings','Circular fit','95% unit-bootstrap CI',
                'Forward/backward regions (108°, 291°)','Lateral headings (0°, 180°)'],
               loc='lower center',bbox_to_anchor=(.52,.015),ncol=3,frameon=False,fontsize=20)
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/'figures'/(STEM+'.'+ext),dpi=150,bbox_inches='tight',pad_inches=.22)
    fig.savefig(OUT/'review'/(STEM+'.png'),dpi=45,bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(rows).to_csv(WORK/'tables/actual_centroid_distances_at_comparison_headings.csv',index=False)
    (WORK/'ACTUAL_DISTANCES_METHODS.txt').write_text(
        'New figure: comparison panels a-c retained; d-h show actual Euclidean distances, not ratios.\n'
        'All centroids use all26 unique sphere headings, without z-scoring or rescaling. Horizontal native eight headings are gray dots.\n'
        'First/second harmonic fit to squared radii; shaded pointwise95%CI over2000unit bootstraps.\n'
        'Filled diamonds mark neural-defined minima107.5/290.5deg, evaluated at the SAME angles for all models. Open circles mark lateral0/180.\n'
        'Distances in the table propagate neural minimum-location uncertainty as well as model-unit uncertainty.\n'
        'Each panel has its own y-scale: neural features are firing rates; learned model features have arbitrary gains. Euclidean norm also depends on population size,246vs896. Absolute magnitudes across populations are not directly commensurate.\n'
        'No claim is made that the neural offsets are caused by measurement noise.\n')
    print(OUT/'figures'/(STEM+'.pdf'))


if __name__=='__main__':
    with threadpool_limits(2):main()
