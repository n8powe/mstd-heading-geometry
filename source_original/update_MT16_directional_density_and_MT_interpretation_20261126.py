"""Directional/coarse panel l, consistent panel m, MT display and mechanism audit."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-mt16-paper')
import pickle,json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from threadpoolctl import threadpool_limits
from scipy.stats import pearsonr,spearmanr
import export_MT16_native26_main_figures_20261126 as ex
import update_centroid_density_all26_figures_20261125 as u
import directional_heading_density_20261126 as kde

OUT=ex.OUT;CACHE=OUT/'source_data';FIG=OUT/'figures';TABLE=OUT/'tables'
DIAG=OUT/'diagnostics/MT_normalization_interpretation'
TOY='toy_model_nnmf_1d_and_2d_ellipsoid_compact_manifold_with_geometry_allocation'
MT='si_mt_population_vector_length_by_heading_unnormalized_elevations_0_45_centered_camera'

def save(fig,stem,preserve_pickle=False):
    for ext in ['pdf','svg','png']:
        target=FIG/(stem+'.'+ext);temp=target.with_name(target.stem+'.temporary.'+ext)
        fig.savefig(temp,format=ext,dpi=150,bbox_inches='tight',pad_inches=.22);temp.replace(target)
    fig.savefig(OUT/'review'/(stem+'.png'),dpi=45,bbox_inches='tight')
    if preserve_pickle:
        temp=CACHE/(stem+'.temporary.pickle')
        with temp.open('wb') as f:pickle.dump(fig,f)
        temp.replace(CACHE/(stem+'.pickle'))
    plt.close(fig)

def update_directional_toy():
    grid,P,ids,_=u.neural_population()
    with np.load(ex.MODELS/'MacaqueFlow/evaluation.npz') as z:
        T=ex.bank.probe.c.base.headings(z['native_headings'][:,0],z['native_headings'][:,1])
        flow=z['native_flow'].reshape(26,-1)
    radii=np.round(np.linalg.norm(flow-flow.mean(axis=0),axis=1),10)
    R=np.hstack([np.load(path)['native_response'] for path in sorted((ex.MODELS/'MacaqueFlow').glob('nmf_run_[0-9][0-9].npz'))])
    M=u.directions(R,T)
    nd,ns,ni=kde.statistics(P,T,radii,grid[:,1],seed=20261125)
    md,ms,mi=kde.statistics(M,T,radii,grid[:,1],seed=20261126)
    with (CACHE/(TOY+'.pickle')).open('rb') as f:fig=pickle.load(f)
    FigureCanvasAgg(fig)
    ax=next(a for a in fig.axes if 'MSTd preferred-direction' in a.get_title())
    for item in list(ax.collections):item.remove()
    az_edges=np.arange(0,361,30.);el_edges=np.arange(-90,91,30.)
    A,E=np.meshgrid((az_edges[:-1]+az_edges[1:])/2,(el_edges[:-1]+el_edges[1:])/2)
    targets=ex.bank.probe.c.base.headings(A,E)
    image=kde.evaluate(targets,P)
    im=ax.pcolormesh(az_edges,el_edges,image,cmap='viridis',shading='flat')
    ax.set_xlim(0,360);ax.set_ylim(-90,90)
    # This template has one density colorbar distinct from the flow colorbar.
    baraxes=[a for a in fig.axes if a.get_position().width<.02 and a.get_position().x0>.65]
    assert len(baraxes)==1
    cax=baraxes[0];cax.clear()
    cb=fig.colorbar(im,cax=cax,ticks=[image.min(),image.max()])
    cb.ax.set_yticklabels([f'{image.min():.1f}',f'{image.max():.1f}']);cb.ax.tick_params(labelsize=19)
    cb.outline.set_visible(False)
    m=next(a for a in fig.axes if 'Preferred density' in a.get_title() and 'geometry' in a.get_title())
    m.clear();rng=np.random.default_rng(20261125)
    for values,label,color,stats in [(nd,'MSTd population','#4c78a8',ns),
                                     (md,'Macaque-statistics','#d95f02',ms)]:
        x=radii+rng.uniform(-.006,.006,26)*np.ptp(radii)
        m.scatter(x,values,s=110,alpha=.6,color=color,label=label)
    m.set(xlabel='Optic flow centroid distance',ylabel='Preferred-direction density',
        title='Preferred density\nby geometry',xlim=(radii.min()-.06*np.ptp(radii),radii.max()+.06*np.ptp(radii)),
        ylim=(max(0,min(nd.min(),md.min())-.15),max(nd.max(),md.max())*1.65))
    for s,label,color,y in [(ns[0],'MSTd','#4c78a8',.97),(ms[0],'Model','#d95f02',.87)]:
        p=s['rotation_p_two_sided'];ptext='p < 0.001' if p<.001 else f'p = {p:.3f}'
        m.text(.03,y,label+': '+r'$\rho$'+f' = {s["rho"]:.2f}, '+ptext,
            transform=m.transAxes,va='top',fontsize=18,color=color)
    m.legend(frameon=False,loc='upper left',bbox_to_anchor=(.01,.76),fontsize=17)
    m.tick_params(labelsize=20,width=2,length=7);m.xaxis.label.set_size(22);m.yaxis.label.set_size(22)
    m.title.set_size(25)
    for side in ['top','right']:m.spines[side].set_visible(False)
    for side in ['bottom','left']:m.spines[side].set_linewidth(2)
    save(fig,TOY,preserve_pickle=True)
    table=pd.DataFrame([dict(population='MSTd population',**s) for s in ns]+
                       [dict(population='Macaque-statistics',**s) for s in ms])
    table.to_csv(TABLE/'toy_centroid_density_statistics.csv',index=False)
    pd.DataFrame(dict(azimuth_deg=grid[:,0],elevation_deg=grid[:,1],optic_flow_centroid_distance=radii,
        MSTd_directional_density=nd,Macaque_model_directional_density=md)).to_csv(
            CACHE/(TOY+'_directional_headingwise_density.csv'),index=False)
    np.savez_compressed(CACHE/(TOY+'_panel_l_directional_coarse30.npz'),azimuth_edges_deg=az_edges,
        elevation_edges_deg=el_edges,density_relative_to_uniform=image,preferred_vectors=P,neuron_ids=ids.astype(str),
        kappa=kde.KAPPA,**{'neural_'+k:v for k,v in ni.items()},**{'model_'+k:v for k,v in mi.items()})
    (TABLE/'TOY_DIRECTIONAL_DENSITY_METHODS.txt').write_text(
        'Panel l:246recorded Gu2006vision-only MSTdneurons;30degree display cells.\n'
        '3D preferred directions are response-weighted vector sums on26unique headings.\n'
        'Directional spherical KDE:mean exp(4*TdotP)/(sinh(4)/4),relative to uniform.\n'
        'No squared dot product,no antipodal mirroring,no pole duplication.\n'
        'Panel m uses the SAME directional estimator at all26headings,including2poles.\n'
        '24nonpolar sensitivity,2000neuron/unit bootstraps,and20000rigid-rotation-null draws saved.\n'
        'The macaque-statistics model uses896MT16readouts at4m/s,native26vector-sum preferences.\n')
    print('DIRECTIONAL DENSITY\n'+table.to_string(index=False),flush=True)

def zoom_mt():
    with (CACHE/(MT+'.pickle')).open('rb') as f:fig=pickle.load(f)
    FigureCanvasAgg(fig);ax=fig.axes[0]
    with np.load(CACHE/(MT+'_source_data.npz')) as z:values=z['unnormalized_vector_length']
    lo=float(values.min());hi=float(values.max());span=hi-lo
    ax.set_ylim(lo-.10*span,hi+.12*span)
    ax.set_title('MT Population',fontweight='normal',fontsize=24,pad=16)
    ax.xaxis.label.set_size(21);ax.yaxis.label.set_size(21);ax.tick_params(labelsize=18)
    fig.subplots_adjust(top=.77)
    legend=ax.get_legend()
    if legend:legend.remove()
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.25),ncol=2,fontsize=18)
    for line in ax.lines:line.set_linewidth(3.5)
    for text in list(ax.texts):
        if 'Expanded y-axis' in text.get_text():text.remove()
    ax.text(.99,.02,'Expanded y-axis',transform=ax.transAxes,ha='right',va='bottom',fontsize=12,color='.35')
    save(fig,MT,preserve_pickle=True)
    (TABLE/'MT_VECTOR_LENGTH_DISPLAY.json').write_text(json.dumps(dict(
        y_limits=[lo-.10*span,hi+.12*span],raw_values_unchanged=True,zscored=False,
        shared_scale_for_both_elevations=True),indent=2))

def mechanism():
    DIAG.mkdir(parents=True,exist_ok=True)
    with np.load(ex.MODELS/'UnnormUniformFlow/evaluation.npz') as z:
        G=z['native_headings'];flow=z['native_flow'];X=z['native_mt']
    N=X/(np.linalg.norm(X,axis=1,keepdims=True)+1e-12)
    lat=(G[:,1]==0)&np.isin(G[:,0],[0,180]);fb=(G[:,1]==0)&np.isin(G[:,0],[90,270]);ring=G[:,1]==0
    rows=[];profiles={};bootstrap={};rng=np.random.default_rng(20261126)
    picks=rng.integers(0,14,(2000,14))
    def measure(name,R,model=False,scaling='original'):
        centered=R-R.mean(axis=0);r=np.linalg.norm(centered,axis=1);norm=np.linalg.norm(R,axis=1)
        ratio=r[fb].mean()/r[lat].mean()
        record=dict(representation=name,readout_scaling=scaling,centroid_forward_backward_over_lateral=ratio,
            vector_length_forward_backward_over_lateral=norm[fb].mean()/norm[lat].mean())
        if model:
            byrun=(centered**2).reshape(26,14,64).sum(axis=2)
            boot=np.sqrt(byrun[:,picks].sum(axis=2))
            ratios=boot[fb].mean(axis=0)/boot[lat].mean(axis=0)
            record['ci_low'],record['ci_high']=np.percentile(ratios,[2.5,97.5]);bootstrap[name+'_'+scaling]=ratios
        rows.append(record)
        if scaling=='original':profiles[name]=r
    measure('Optic flow',flow.reshape(26,-1));measure('MT unnormalized',X);measure('MT L2',N)
    neural_source=u.toy.rw.PUB/'centroid_source_data_exports/neural_responses/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz'
    with np.load(neural_source,allow_pickle=True) as z:
        np.testing.assert_allclose(G[:,0],z['stim_azimuth_deg']);np.testing.assert_allclose(G[:,1],z['stim_elevation_deg'])
        measure('Recorded MSTd246',z['response_hz'])
    identities=[]
    for key,label in [('NormUniformFlow','uniform-normalized MST'),('UnnormUniformFlow','uniform-unnormalized MST'),
                      ('MacaqueFlow','Macaque-statistics MST')]:
        files=sorted((ex.MODELS/key).glob('nmf_run_[0-9][0-9].npz'))
        W=np.vstack([np.load(path)['W'].astype(float) for path in files])
        R=np.hstack([np.load(path)['native_response'].astype(float) for path in files])
        inputs=X if key=='UnnormUniformFlow' else N
        centered_projection=np.einsum('sd,ud->su',inputs-inputs.mean(axis=0),W,optimize=True)
        direct=np.einsum('sd,ud->su',inputs,W,optimize=True)
        np.testing.assert_allclose(centered_projection,direct-direct.mean(axis=0),rtol=1e-9,atol=1e-8)
        storage_error=np.linalg.norm(centered_projection-(R-R.mean(axis=0)))/np.linalg.norm(centered_projection)
        assert storage_error<2e-6
        identities.append(dict(model=key,max_abs_centered_projection_error=float(
            np.max(abs(centered_projection-(direct-direct.mean(axis=0))))),
            saved_float32_response_relative_error=float(storage_error)))
        measure(label,R,model=True)
        control=np.einsum('sd,ud->su',inputs,W/(np.linalg.norm(W,axis=1,keepdims=True)+1e-15),optimize=True)
        measure(label,control,model=True,scaling='unit_L2_basis_control')
    # Exact squared-energy factorization of the separable direction/speed bank.
    mag=np.linalg.norm(flow,axis=-1);angle=np.arctan2(flow[...,1],flow[...,0])
    pref=np.linspace(-np.pi,np.pi,16,endpoint=False)
    de=np.exp(4.5*np.cos(angle[...,None]-pref)-1)**2
    se=np.exp(-np.log2((mag[...,None]+.33)/(np.array([2,4,8,16,32])+.33))**2/(2*1.16**2))**2
    predicted=np.sum(de.sum(axis=-1)*se.sum(axis=-1),axis=(1,2))
    np.testing.assert_allclose(predicted,np.sum(X**2,axis=1),rtol=1e-12,atol=1e-9)
    speed=np.geomspace(.001,500,2000)
    energy=(np.exp(-np.log2((speed[:,None]+.33)/(np.array([2,4,8,16,32])+.33))**2/(2*1.16**2))**2).sum(axis=1)
    pd.DataFrame(dict(speed_deg_s=speed,summed_squared_speed_tuning=energy)).to_csv(DIAG/'MT_speed_bank_energy.csv',index=False)
    table=pd.DataFrame(rows);table.to_csv(DIAG/'stage_centroid_and_vector_length_ratios.csv',index=False)
    pd.DataFrame(identities).to_csv(DIAG/'linear_readout_centering_identity.csv',index=False)
    np.savez_compressed(DIAG/'run_bootstrap_centroid_ratios.npz',**bootstrap)
    plt.rcParams.update({'font.family':'Helvetica','font.size':18,'axes.titleweight':'normal',
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1.7,'svg.fonttype':'none'})
    fig,axs=plt.subplots(1,3,figsize=(25,7));fig.subplots_adjust(left=.07,right=.98,bottom=.27,top=.85,wspace=.4)
    a=G[ring,0];order=np.argsort(a);a=a[order]
    for name,color in [('Optic flow','#333333'),('MT unnormalized','#d6604d'),('MT L2','#2166ac')]:
        y=profiles[name][ring][order];y=y/y.mean()
        axs[0].plot(np.r_[a,360],np.r_[y,y[0]],lw=3,label=name,color=color)
    for name,color in [('uniform-normalized MST','#1b9e77'),('uniform-unnormalized MST','#7570b3'),('Macaque-statistics MST','#d95f02')]:
        y=profiles[name][ring][order];y=y/y.mean()
        axs[1].plot(np.r_[a,360],np.r_[y,y[0]],lw=3,label=name,color=color)
    for ax,title in zip(axs[:2],['Flow to MT','Learned MST readouts']):
        ax.set(title=title,xlabel='Azimuth (deg)',ylabel='Centroid distance / ring mean',xticks=[0,90,180,270,360],xlim=(0,360))
        ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.24),fontsize=14)
    axs[2].semilogx(speed,energy,lw=3,color='#2166ac')
    axs[2].set(title='MT speed-bank energy',xlabel='Retinal speed (deg/s)',ylabel='Sum of squared speed responses',xlim=(.01,200))
    for ext in ['pdf','svg','png']:fig.savefig(DIAG/('MT_geometry_reversal_explanation.'+ext),dpi=130,bbox_inches='tight')
    plt.close(fig)
    metadata=dict(centroid='arithmetic mean over same26unique native headings at4m/s for every stage',
        MT_energy_factorization_verified=True,speed_bank_energy_peak_deg_s=float(speed[np.argmax(energy)]),
        projection_identity='R-center(R)=(X-center(X))W^T; radius^2=(X-center(X))W^TW(X-center(X))^T',
        bootstrap='2000training-run resamples,14blocks of64;initialization uncertainty,not neural uncertainty',
        readout_gain_control='also normalize every basis vector to unitL2 before projection')
    (DIAG/'VALIDATION.json').write_text(json.dumps(metadata,indent=2))
    (DIAG/'INTERPRETATION.txt').write_text(
        'NORMALIZATION AND MT GEOMETRY\n\n'+table.to_string(index=False)+'\n\n'
        'Normalization is not necessary for the qualitative downstream centroid ordering: both uniform NMF variants\n'
        'have lateral distances larger than forward/backward distances. It changes their relative strength.\n'
        'Raw flow magnitude and MT activity are different quantities. MT uses positive band-pass speed responses,\n'
        'not a linear representation of flow magnitude. Its squared response length sums products of direction-bank\n'
        'and speed-bank energy. This exact identity is verified. More retinal motion need not imply more MT energy.\n'
        'L2 removes scalar population gain but retains the within-stimulus pattern across MT features. NMF can learn\n'
        'direction-dependent readouts from those patterns with or without this normalization. This is a plausible\n'
        'explanation of shared qualitative tuning,not proof that normalization has no effect.\n'
        'MST readouts impose a learned anisotropic metric W^TW on centered MT responses,so downstream centroid\n'
        'ordering can differ from the ordinary Euclidean MT ordering. The centering identity is directly verified.\n'
        'This supports a geometry-aware constraint account; it does not support literal preservation of the same\n'
        'Euclidean centroid-distance profile at every layer. Distances also depend on readout gains; the unit-basis\n'
        'control is reported alongside the original scaling. The recorded246-neuron ratio is0.950under this same\n'
        'native26-centroid definition,so the recorded horizontal asymmetry is weaker than the modeled one.\n')
    print('STAGE GEOMETRY\n'+table.to_string(index=False),flush=True)

def main():
    update_directional_toy();zoom_mt();mechanism()

if __name__=='__main__':
    with threadpool_limits(1):main()
