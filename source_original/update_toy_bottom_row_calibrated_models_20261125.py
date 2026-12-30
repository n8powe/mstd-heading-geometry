#!/usr/bin/env python3
"""Preserve cached toy rows; replace empirical geometry panels with new inputs.

One figure per NMF condition/camera. Cache-only toy results are never retrained.
The old bottom-row statistics are removed, not relabeled as calibrated results.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
from pathlib import Path
import argparse,pickle,json,time,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.stats import spearmanr,rankdata
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits
import export_large_text_mstd_figures_20261105 as large
import reworked_manuscript_figures as rw
import train_calibrated_camera90_models_20261125 as training
from combined_pd_widths_publication import preferred_directions_poledup
import manuscript_model_display_names_20261125 as names

ROOT=training.ROOT;MASTER=training.MASTER;OUT=MASTER/'toy_model_updated_bottom_rows'
STEM='toy_model_nnmf_1d_and_2d_ellipsoid_compact_manifold_with_geometry_allocation'
TEMPLATE=ROOT/'analysis/manuscript_large_text_20261105'/f'{STEM}.pickle'
SPECS=[('MacaqueFlow','Macaque-statistics','#d95f02'),
       ('MacaqueBottom50','Macaque-statistics: slowest50%','#326fa6'),
       ('NormUniformFlow','uniform-normalized','#1b9e77'),
       ('UnnormUniformFlow','uniform-unnormalized','#7570b3'),('NoiseFlow','Noise','#555555')]

def folder(camera,key):
    return MASTER/'bottom50_speed_prior'/camera/'MacaqueFlow' if key=='MacaqueBottom50' else MASTER/camera/key

def ready(camera,key):return len(list(folder(camera,key).glob('nmf_run_[0-9][0-9].npz')))==14

def preferred(camera,key):
    path=folder(camera,key);files=sorted(path.glob('nmf_run_[0-9][0-9].npz'));assert len(files)==14
    responses=[]
    with np.load(path/'evaluation.npz') as e:grid=e['dense_headings'];Xn=e['native_mt'];Xd=e['dense_mt']
    for i,p in enumerate(files):
        with np.load(p) as z:
            responses.append(z['dense_response'])
            if i in [0,13]:
                np.testing.assert_allclose(np.einsum('sd,ud->su',Xd,z['W'],optimize=True),z['dense_response'],rtol=1e-10,atol=1e-10)
                np.testing.assert_allclose(np.einsum('sd,ud->su',Xn,z['W'],optimize=True),z['native_response'],rtol=1e-10,atol=1e-10)
    a,e=preferred_directions_poledup(grid,np.hstack(responses),baseline_subtract='none')
    return pd.DataFrame(dict(PD_az_plot_deg=a,PD_el_plot_deg=e))

def camera_geometry(camera):
    with np.load(MASTER/camera/'NormUniformFlow/evaluation.npz') as z:
        grid=z['native_headings'];F=z['native_flow'].reshape(26,-1)
    T=training.base.headings(grid[:,0],grid[:,1]);centroid=F.mean(0)
    B=np.linalg.lstsq(T,F,rcond=None)[0];G=np.einsum('if,jf->ij',B,B)
    np.testing.assert_allclose(np.einsum('si,if->sf',T,B),F,atol=1e-10,rtol=1e-12)
    r=np.round(np.linalg.norm(F-centroid,axis=1),10);mask=abs(grid[:,1])<90
    az=np.arange(0,360,5.);el=np.arange(-90,91,5.);A,E=np.meshgrid(az,el)
    targets=training.base.headings(A,E)
    fine=np.sqrt(np.einsum('...i,ij,...j->...',targets,G,targets))
    return dict(grid=grid,T=T,r=r,mask=mask,az=az,el=el,fine=fine,G=G,B=B)

def density_statistics(frame,geom,seed):
    frame=frame[np.isfinite(frame[['PD_az_plot_deg','PD_el_plot_deg']]).all(axis=1)]
    pref=training.base.headings(frame.PD_az_plot_deg.to_numpy(),frame.PD_el_plot_deg.to_numpy())
    T=geom['T'];mask=geom['mask'];kernels=np.exp(4*np.einsum('si,ni->sn',T,pref)**2)
    density=kernels.mean(1);density/=density[mask].mean()
    rng=np.random.default_rng(seed)
    counts=rng.multinomial(len(pref),np.full(len(pref),1/len(pref)),size=2000)
    boot=np.einsum('bn,sn->bs',counts,kernels,optimize=True)/len(pref)
    null=np.empty((2000,26))
    for i in range(2000):
        rot=Rotation.random(random_state=rng).as_matrix()
        dot=np.einsum('si,ij,nj->sn',T,rot,pref,optimize=True)
        null[i]=np.exp(4*dot*dot).mean(1)
    rows=[]
    for scope,m in [('nonpolar24',mask),('all26',np.ones(26,dtype=bool))]:
        x=geom['r'][m];rho=float(spearmanr(x,density[m]).statistic)
        # Vectorized correlations of rank vectors preserve all symmetry ties.
        xr=rankdata(x);xr-=xr.mean();xr/=np.linalg.norm(xr)
        def correlations(values):
            ranks=rankdata(values[:,m],axis=1);ranks-=ranks.mean(1,keepdims=True)
            return np.einsum('bi,i->b',ranks,xr)/np.linalg.norm(ranks,axis=1)
        draws=correlations(boot);permuted=correlations(null)
        lo,hi=np.percentile(draws,[2.5,97.5]);p=(1+np.sum(abs(permuted)>=abs(rho)))/2001
        rows.append(dict(scope=scope,n_bins=int(m.sum()),n_units=len(pref),rho=rho,
            ci_low=lo,ci_high=hi,rotation_p_two_sided=p,bootstrap_units=2000,rotations=2000,kappa=4))
    return density,rows

def clean_template():
    fig=pickle.loads(TEMPLATE.read_bytes());FigureCanvasAgg(fig)
    top=list(fig.axes[:20]);schematic=fig.axes[20];density=fig.axes[22];density_bar=fig.axes[26]
    for ax in list(fig.axes):
        if ax not in top+[schematic,density,density_bar]:ax.remove()
    for text in list(fig.texts):
        if text.get_text() in ['J','K','L','M']:text.remove()
    large.double_text(fig);large.layout(fig,7)
    snapshot=[]
    for ax in top:
        for line in ax.lines:snapshot.append(('line',line,np.array(line.get_ydata(),copy=True)))
        for image in ax.images:snapshot.append(('image',image,np.array(image.get_array(),copy=True)))
        for collection in ax.collections:
            snapshot.append(('offsets',collection,np.array(collection.get_offsets(),copy=True)))
            if collection.get_array() is not None:snapshot.append(('collection_array',collection,np.array(collection.get_array(),copy=True)))
    return fig,top,schematic,density,density_bar,snapshot

def ptext(p):return 'p < 0.001' if p<.001 else f'p = {p:.3f}'

def scatter_panel(fig,geom,neural,model,neural_stats,model_stats,label,color):
    mask=geom['mask'];x=geom['r'][mask]
    all_y=np.r_[neural[mask],model[mask]];ordered=np.sort(all_y);gaps=np.diff(ordered)
    imax=int(np.argmax(gaps));gap=float(gaps[imax]);maximum=all_y.max()
    broken=gap>.6 and gap>.35*maximum and np.sum(all_y>ordered[imax])<=4
    if broken:
        axes=[fig.add_axes([.773,.178,.212,.057]),fig.add_axes([.773,.055,.212,.113])]
        axes[0].set_ylim(ordered[imax+1]-.15*gap,maximum+.12*maximum)
        axes[1].set_ylim(max(0,all_y.min()-.15),ordered[imax]+.15*gap)
        axes[0].spines['bottom'].set_visible(False);axes[0].tick_params(axis='x',bottom=False,labelbottom=False)
        for ax in axes:
            for xpos in [0,1]:
                ypos=0 if ax is axes[0] else 1
                ax.plot([xpos-.015,xpos+.015],[ypos-.025,ypos+.025],transform=ax.transAxes,color='black',clip_on=False,lw=1.5)
    else:
        axes=[fig.add_axes([.773,.055,.212,.18])];axes[0].set_ylim(max(0,all_y.min()-.15),maximum*1.65)
    rng=np.random.default_rng(20261125);width=np.ptp(x)
    jitters=[rng.uniform(-.006,.006,len(x))*width,rng.uniform(-.006,.006,len(x))*width]
    for ax in axes:
        ax.scatter(x+jitters[0],neural[mask],s=110,color='#4c78a8',alpha=.60,label='MSTd population')
        ax.scatter(x+jitters[1],model[mask],s=110,color=color,alpha=.60,label=label)
        ax.set_xlim(x.min()-.06*width,x.max()+.06*width)
        ax.tick_params(labelsize=20,width=2,length=7)
        for side in ['top','right']:ax.spines[side].set_visible(False)
        for side in ['bottom','left']:ax.spines[side].set_linewidth(2)
    bottom=axes[-1];bottom.set_xlabel('Optic flow centroid distance',fontsize=22);bottom.set_ylabel('Preferred-density',fontsize=22)
    top=axes[0];top.set_title('Preferred density\nby geometry',fontsize=25,pad=18)
    # Figure coordinates keep annotations clear even when a break is required.
    ns,ms=neural_stats[0],model_stats[0]
    if broken:
        fig.text(.782,.300,f'MSTd: '+r'$\rho$'+f' = {ns["rho"]:.2f}, '+ptext(ns['rotation_p_two_sided']),fontsize=18,color='#4c78a8')
        fig.text(.782,.279,f'Model: '+r'$\rho$'+f' = {ms["rho"]:.2f}, '+ptext(ms['rotation_p_two_sided']),fontsize=18,color=color)
    else:
        top.text(.03,.97,f'MSTd: '+r'$\rho$'+f' = {ns["rho"]:.2f}, '+ptext(ns['rotation_p_two_sided']),transform=top.transAxes,va='top',fontsize=18,color='#4c78a8')
        top.text(.03,.88,f'Model: '+r'$\rho$'+f' = {ms["rho"]:.2f}, '+ptext(ms['rotation_p_two_sided']),transform=top.transAxes,va='top',fontsize=18,color=color)
    top.legend(frameon=False,loc='upper left',bbox_to_anchor=(.01,.77 if not broken else .98),fontsize=17,handletextpad=.4)
    return axes,broken

def make(camera,key,label,color,geom,neural_density,neural_stats,model_density,model_stats):
    target=OUT/camera;target.mkdir(parents=True,exist_ok=True)
    fig,top,schematic,density,density_bar,snapshot=clean_template()
    flowax=fig.add_axes([.289,.055,.159,.18])
    az=np.r_[geom['az'],360];image=np.column_stack([geom['fine'],geom['fine'][:,0]])
    mesh=flowax.pcolormesh(az,geom['el'],image,cmap='viridis',shading='nearest')
    flowax.set(title='Optic-flow\ncentroid distance',xlabel='Azimuth (deg)',ylabel='Elevation (deg)',xlim=(0,360),ylim=(-90,90),xticks=[0,90,180,270,360],yticks=[-90,-45,0,45,90])
    flowax.title.set(fontsize=25);flowax.tick_params(labelsize=21,width=2,length=7)
    flowax.xaxis.label.set_size(23);flowax.yaxis.label.set_size(23)
    for side in ['top','right']:flowax.spines[side].set_visible(False)
    cax=fig.add_axes([.453,.066,.007,.158]);cb=fig.colorbar(mesh,cax=cax,ticks=[image.min(),image.max()])
    cb.ax.set_yticklabels([f'{image.min():.1f}',f'{image.max():.1f}']);cb.ax.tick_params(labelsize=19,width=1.5,length=5);cb.outline.set_visible(False)
    axes,broken=scatter_panel(fig,geom,neural_density,model_density,neural_stats,model_stats,label,color)
    for letter,ax in zip('jklm',[schematic,flowax,density,axes[0]]):
        fig.text(ax.get_position().x0-.025,.265,letter,fontsize=34,fontweight='normal',va='top')
    for typ,artist,values in snapshot:
        actual=artist.get_ydata() if typ=='line' else artist.get_offsets() if typ=='offsets' else artist.get_array()
        np.testing.assert_array_equal(actual,values)
    stem=STEM+'_'+camera+'_'+key
    for ext in ['pdf','svg','png']:
        FigureCanvasAgg(fig);fig.savefig(target/f'{stem}.{ext}',dpi=150,bbox_inches='tight',pad_inches=.22)
    (target/'review').mkdir(exist_ok=True)
    fig.savefig(target/'review'/f'{stem}.png',dpi=42,bbox_inches='tight');plt.close(fig)
    statistics=pd.DataFrame([dict(population='MSTd population',**r) for r in neural_stats]+[dict(population=label,**r) for r in model_stats])
    statistics.to_csv(target/f'{stem}_statistics.csv',index=False)
    pd.DataFrame(dict(azimuth=geom['grid'][:,0],elevation=geom['grid'][:,1],
        optic_flow_centroid_distance=geom['r'],mstd_density=neural_density,model_density=model_density,
        included_in_primary_correlation=geom['mask'])).to_csv(target/f'{stem}_headingwise.csv',index=False)
    np.savez_compressed(target/f'{stem}_geometry.npz',G=geom['G'],B=geom['B'],
        azimuth=geom['az'],elevation=geom['el'],centroid_distance=geom['fine'])
    return dict(camera=camera,model=label,key=key,file=stem,axis_break=broken,
        model_rho=model_stats[0]['rho'],model_rotation_p=model_stats[0]['rotation_p_two_sided'],n_bins=24,
        mstd_rho=neural_stats[0]['rho'],mstd_rotation_p=neural_stats[0]['rotation_p_two_sided'],
        mstd_n=neural_stats[0]['n_units'],model_n=model_stats[0]['n_units'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');parser.add_argument('--camera',choices=['pinhole90','spherical90']);args=parser.parse_args()
    OUT.mkdir(exist_ok=True);names.install()
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','DejaVu Sans'],
        'axes.titleweight':'normal','axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    neural=rw.load_frames(['RealMSTd'])['RealMSTd'];manifest=[]
    cameras=[args.camera] if args.camera else ['pinhole90','spherical90']
    for camera in cameras:
        geom=camera_geometry(camera)
        neural_density,neural_stats=density_statistics(neural,geom,20261125)
        for i,(key,label,color) in enumerate(SPECS):
            while not ready(camera,key):
                (OUT/'STATUS.json').write_text(json.dumps(dict(state='waiting_for_NMF_population',camera=camera,model=label)))
                if not args.wait:break
                time.sleep(30)
            if not ready(camera,key):continue
            frame=preferred(camera,key);model_density,model_stats=density_statistics(frame,geom,20261126+i)
            row=make(camera,key,label,color,geom,neural_density,neural_stats,model_density,model_stats);manifest.append(row)
            pd.DataFrame(manifest).to_csv(OUT/'FIGURE_MANIFEST.csv',index=False)
            print('TOY BOTTOM ROW UPDATED',camera,label,flush=True)
    (OUT/'METHODS_AND_CAPTION.txt').write_text('The four cached toy-result rows and conceptual manifold schematic are preserved. Only the optic-flow centroid map and headingwise geometry-allocation comparison are recomputed; the empirical MSTd density heatmap is retained unchanged. Each version uses the specified camera\'s calibrated retinal tangent flow in degrees/s and its14x64 newly fitted NMFunits. Preferred directions use the same pole-compensated vector sum as the new manuscript figures.\n\nFlow centroid distances are measured from all26native headings in the original450component representation. Fine5degree maps use its independently verified linear translation map. Headingwise axial density uses kappa4, normalized by its mean over24nonpolar target headings separately for each population. Primary Spearman rho uses24bins; poles are excluded. All26bin sensitivity,2,000unit-bootstrap intervals and2,000global-rotation-null pvalues are saved per figure. Symmetric radii are rounded to10decimals before ranking. Jitter is display-only; no fit line is drawn. A y-axis break is used only when a genuine large gap exists in the updated plotted data.\n\nMSTd neuron count is recorded in each statistics table; no legacy rho0.96 or p0.005 is carried into the recalibrated analysis. The unchanged empirical heatmap and axial-kernel comparison are distinct estimators, as in the source figure. Model labels follow Macaque-statistics, uniform-normalized, uniform-unnormalized and Noise. Slowest50% means a speed-conditioned heading prior, with simulated motion magnitudes held fixed. Lowercase j-m label the bottom panels; f-i continue to label the original toy-result rows.\n')
    (OUT/'source_template.json').write_text(json.dumps(dict(path=str(TEMPLATE),sha256=hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),toy_retrained=False,top_line_image_arrays_verified_unchanged=True),indent=2))
    expected=len(cameras)*len(SPECS)
    marker=('COMPLETE_'+args.camera+'.json') if args.camera and len(manifest)==expected else 'COMPLETE.json' if len(manifest)==expected else 'PARTIAL.json'
    (OUT/marker).write_text(json.dumps(dict(figures=len(manifest),expected=expected,cameras=cameras)))

if __name__=='__main__':
    with threadpool_limits(2):main()
