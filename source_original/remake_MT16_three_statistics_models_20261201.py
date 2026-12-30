"""Export the existing calibrated MT16 paper set with three retained model fits.

No fitting and no writes to the source figure/model folders. Uniform-statistics
always means UnnormUniformFlow, including Figure 4 and all comparisons.
"""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/mstd-mt16-paper')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, copy, inspect, json, pickle, re, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.patches import Rectangle
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
import export_MT16_native26_main_figures_20261126 as ex
import figure5_all_nmf_quantitative_with_centroid_20261127 as shared
import figure5_calibrated_figure2_centroid_samples_20261127 as comp
import figure5_calibrated_comparisons_actual_centroid_distances_20261127 as actual
import figure5_tuning_space_models_with_uniform_l2_20260919 as columns

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'paper_figures_MT16_native26_4mps_bottom33_pinhole90_20261126'
OUT = ROOT/'paper_figures_MT16_three_models_20261201'
FIG = OUT/'figures'; CACHE = OUT/'source_data'; TABLE = OUT/'tables'; REVIEW = OUT/'review'
SPECS = [('Macaque-statistics','MacaqueFlow','#d95f02'),
         ('Uniform-statistics','UnnormUniformFlow','#7570b3'),
         ('Noise flow','NoiseFlow','#555555')]
b=ex.b; q=shared.q
MANIFEST={}; STATS_MODE='ring'


def label(s):
    s=s.replace('fore-aft','forward/backward').replace('Fore-aft','Forward/backward')
    for old,new in [('uniform-unnormalized','Uniform-statistics'),('Uniform-L2','Uniform-statistics'),
                    ('uniform-normalized','Uniform-statistics')]:
        s=s.replace(old,new)
    if s in ['Uniform','Noise','Macaque']:
        s={'Uniform':'Uniform-statistics','Noise':'Noise flow','Macaque':'Macaque-statistics'}[s]
    return s


def save(fig,stem):
    stem=Path(stem).name
    # These generators now receive only the retained model arrays. Label changes
    # below are cosmetic; no normalized response is relabeled as unnormalized.
    for ax in fig.axes:
        for name in ['x','y']:
            ticks=ax.get_xticklabels() if name=='x' else ax.get_yticklabels()
            before=[t.get_text() for t in ticks];after=[label(t) for t in before]
            if before!=after:
                loc=ax.get_xticks() if name=='x' else ax.get_yticks()
                (ax.set_xticks if name=='x' else ax.set_yticks)(loc,labels=after)
    for t in fig.findobj(Text):
        s=label(t.get_text())
        if len(s)==1 and s.isalpha():s=s.lower()
        t.set_text(s);t.set_fontfamily('Helvetica');t.set_fontweight('normal')
    for ext in ['pdf','svg','png']:
        fig.savefig(FIG/(stem+'.'+ext),dpi=140,bbox_inches='tight',pad_inches=.25)
    fig.savefig(REVIEW/(stem+'.png'),dpi=42,bbox_inches='tight',pad_inches=.25)
    with (CACHE/(stem+'.pickle')).open('wb') as f:pickle.dump(fig,f,pickle.HIGHEST_PROTOCOL)
    MANIFEST[stem]=dict(action='regenerated',models=[s[0] for s in SPECS])
    plt.close(fig);print('EXPORTED',stem,flush=True)


def prepare():
    for p in [OUT,FIG,CACHE,TABLE,REVIEW,OUT/'models',OUT/'reference_figures']:
        p.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'Helvetica','font.size':24,'axes.titleweight':'normal',
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':2.,
        'svg.fonttype':'none','pdf.fonttype':42})
    b.SPECS=SPECS;b.OUT=SOURCE/'models';b.FIG=FIG;b.CACHE=CACHE;b.TABLE=TABLE;b.REVIEW=REVIEW;b.save=save
    for _,key,_ in SPECS:
        link=OUT/'models'/key
        if not link.exists():link.symlink_to((SOURCE/'models'/key).resolve(),target_is_directory=True)
    link=CACHE/'unchanged_figure_sources'
    if not link.exists():link.symlink_to((SOURCE/'source_data').resolve(),target_is_directory=True)
    for algorithm in ['nmf','ica_relu','ica_signed']:
        registry={};folder=CACHE/algorithm;folder.mkdir(exist_ok=True)
        for title,key,color in SPECS:
            for suffix in ['_population.npz','_preference_width_units.csv']:
                shutil.copy2(SOURCE/'source_data'/algorithm/(key+suffix),folder/(key+suffix))
            with np.load(folder/(key+'_population.npz')) as z:d=dict(z)
            f=pd.read_csv(folder/(key+'_preference_width_units.csv'))
            np.testing.assert_allclose(f.PD_az_plot_deg,f.native26_PD_azimuth)
            fisher={k:v for k,v in d.items() if k.startswith('F_') or k in ['az_vals','el_vals']}
            fisher['X']=d['summary_response']
            fisher['tuning_smooth_sigma_deg']=np.array(7.5)
            rdms={};cube=d['dense_response'].reshape(5,24,896)
            for el in [-45,0,45]:
                X=cube[np.argmin(abs(d['el_vals']-el))]
                rdms[el]=dict(X=X,RDM=squareform(pdist(X,'cosine')),azimuths=d['az_vals'],elevation=el)
            registry[key]=dict(label=title,frame=f,fisher=fisher,rdms=rdms,R=d['dense_response'],
                Rn=d['native_response'],grid=d['native_headings'],dense_grid=d['dense_headings'],color=color)
        b.REGISTRY[algorithm]=registry
    b.install_loaders();b.ACTIVE='nmf'
    shutil.copy2(SOURCE/'source_data/MSTd485_FI_source.npz',CACHE/'MSTd485_FI_source.npz')
    q.OUT=OUT;q.FIG=FIG;q.SPECS=SPECS;q.save=stats_save
    q.CACHE=CACHE/'figure5_current_models';q.TABLE=TABLE/'figure5_current_models'
    q.CACHE.mkdir(exist_ok=True);q.TABLE.mkdir(exist_ok=True)
    shared.SPECS=SPECS;shared.OUT=OUT
    with np.load(SOURCE/'models/UnnormUniformFlow/evaluation.npz') as z:
        for name,field in [('Optic_flow','dense_flow'),('MT','dense_mt')]:
            X=z[field].reshape(120,-1)
            np.savez_compressed(CACHE/f'flow_mt_fullspace_rdm_fisher_no_mds__{name}.npz',
                X=X,az_vals=z['az_vals'],el_vals=z['el_vals'],**b.fisher_maps_from_matrix(X,z['az_vals'],z['el_vals'],**b.KW))
    provenance=json.loads((SOURCE/'MODEL_PROVENANCE.json').read_text())
    provenance.update(source_figure_folder=str(SOURCE),selection={title:key for title,key,_ in SPECS},
        excluded_model='NormUniformFlow',figure4_model='UnnormUniformFlow',retraining=False,
        normalization_note='Only the normalized Uniform variant is removed. Macaque and Noise keep their original per-stimulus L2 MT normalization. Uniform-statistics uses raw MT.',
        figure4_MT='Raw MT from UnnormUniformFlow evaluation, without final population L2',
        dataset_or_geometry_changes=False)
    (OUT/'MODEL_PROVENANCE.json').write_text(json.dumps(provenance,indent=2))


def model_figure(algorithm):
    b.ACTIVE=algorithm
    fig,axs=plt.subplots(5,3,figsize=(30,43))
    fig.subplots_adjust(left=.08,right=.96,bottom=.055,top=.95,wspace=.52,hspace=.66)
    for j,(title,key,color) in enumerate(SPECS):
        rec=b.REGISTRY[algorithm][key]
        columns.plot_model_column(fig,list(axs[:,j]),rec['frame'],rec['frame'],rec['fisher'],rec['rdms'][0],rec['rdms'][45],
            title,color,show_ylabels=j==0,show_fi_legend=False,rdm_metric_label='Cosine distance',preferred_panel='scatter')
        for i,ax in enumerate(axs[:,j]):
            ax.text(-.17,1.14,chr(97+3*i+j),transform=ax.transAxes,fontsize=37)
            ax.title.set_fontsize(32);ax.xaxis.label.set_fontsize(29);ax.yaxis.label.set_fontsize(29)
            ax.tick_params(labelsize=25,width=2,length=7)
            for line in ax.lines:
                if line.get_linestyle()==':':line.set_visible(False)
                else:line.set_linewidth(max(line.get_linewidth(),4))
            if i in [0,1]:
                for c in ax.collections:
                    if hasattr(c,'get_sizes') and c.get_sizes().size:c.set_sizes(c.get_sizes()*2)
        for el in [-45,0,45]:
            np.savez_compressed(CACHE/algorithm/(key+f'_rdm_el{el:+g}.npz'),**rec['rdms'][el])
    handles,labels=axs[2,0].get_legend_handles_labels()
    axs[2,1].legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,-.40),ncol=3,frameon=False,fontsize=24)
    for ax in fig.axes:
        if ax not in axs.ravel():
            ax.tick_params(labelsize=22);ax.yaxis.label.set_fontsize(23)
    if algorithm!='nmf':
        fig.text(.5,.01,'Noise ICA: 14/14 runs reached the 800-iteration limit; interpret this control provisionally.',
                 fontsize=22,ha='center')
    stem='figure5_tuning_space_models_with_uniform_l2_cosine_nozscore_rdm_colorbars_preferred_2d_scatter' if algorithm=='nmf' else 'figure5_beyeler_'+algorithm+'_scaled3_tuning_space_models'
    save(fig,stem);b.ACTIVE='nmf'


def figure4():
    # The historical layout names its single model NormUniformFlow. Supply the
    # raw Uniform record under that temporary layout alias, then remove it.
    assert 'NormUniformFlow' not in b.REGISTRY['nmf']
    b.REGISTRY['nmf']['NormUniformFlow']=b.REGISTRY['nmf']['UnnormUniformFlow']
    oldpub=b.rw.PUB;oldout=b.rw.OUT
    b.rw.PUB=CACHE;b.rw.OUT=CACHE
    try:
        with b.capture(b.rw) as figures:b.rw.figure4b()
    finally:
        b.rw.PUB=oldpub;b.rw.OUT=oldout
        del b.REGISTRY['nmf']['NormUniformFlow']
    fig=figures[0];fig.set_size_inches(30,30)
    diagram,pref,width=fig.axes[:3]
    diagram.set_position([.085,.87,.865,.09])
    pref.set_position([.085,.64,.36,.16]);width.set_position([.59,.64,.36,.16])
    # Same measured panels; give the enlarged text dedicated space instead of
    # multiplying the old small-layout typography several times.
    for j,ax in enumerate([a for a in fig.axes if a.images]):
        ax.set_position([.085+.31*j,.31,.225,.24])
        p=ax.get_position();ax.images[0].colorbar.ax.set_position([p.x1+.012,p.y0+.02,.009,p.height-.04])
    for j,ax in enumerate([a for a in fig.axes if 'Fisher metric' in a.get_title()]):
        ax.set_position([.085+.31*j,.07,.225,.15]);ax.set_xticks([0,90,180,270,360])
        ax.set_title(ax.get_title().replace(' Fisher metric','\nFisher metric'),pad=22)
    for ax in fig.axes:
        ax.title.set_fontsize(34);ax.xaxis.label.set_fontsize(31);ax.yaxis.label.set_fontsize(31)
        ax.tick_params(labelsize=26,width=2,length=7)
        for line in ax.lines:line.set_linewidth(max(line.get_linewidth(),4))
        for c in ax.collections:
            if hasattr(c,'get_sizes') and c.get_sizes().size:c.set_sizes(c.get_sizes()*3)
        for t in ax.texts:
            if len(t.get_text())==1 and t.get_text().isalpha():
                t.set_fontsize(40);t.set_position((-.16,1.17));t.set_va('bottom')
        if ax.images:ax.set_title(ax.get_title(),fontsize=34,pad=24)
    for t in diagram.texts:
        if len(t.get_text())>1:t.set_fontsize(30 if t.get_text()!='decomposition' else 25)
    for annotation in diagram.texts:
        if hasattr(annotation,'arrow_patch') and annotation.arrow_patch:annotation.arrow_patch.set_linewidth(4)
    save(fig,'figure4_flow_mt_mst_geometry_overview_0_elevation2')
    p=CACHE/'figure4_flow_mt_mst_geometry_overview_0_elevation_source_data.npz'
    with np.load(p) as z:
        np.testing.assert_allclose(z['rdm_0_elevation'][2],b.REGISTRY['nmf']['UnnormUniformFlow']['rdms'][0]['RDM'])
        np.testing.assert_allclose(z['fisher_raw_0_elevation'][2],b.REGISTRY['nmf']['UnnormUniformFlow']['fisher']['F_azimuth'][2])
    (TABLE/'figure4_model_validation.json').write_text(json.dumps(dict(model='UnnormUniformFlow',
        RDM_matches_raw_Uniform=True,FI_matches_raw_Uniform=True,MT_layer_uses_raw_features=True),indent=2))


def figure6(outline):
    with np.load(SOURCE/'source_data/mstd_grid_rdm_four_representations.npz') as z:
        panels=[('Optic flow',z['RDM_Optic_flow']),('MSTd population',z['RDM_MSTd_neurons'])]
        az=z['stim_az'];el=z['stim_el']
    panels += [(label,squareform(pdist(b.REGISTRY['nmf'][key]['Rn'],'cosine'))) for label,key,_ in SPECS]
    fig=plt.figure(figsize=(35,24))
    positions=[[.065,.565,.255,.36],[.395,.565,.255,.36],
               [.055,.18,.18,.29],[.28,.18,.18,.29],[.505,.18,.18,.29]]
    levels=np.unique(el);ticks=[np.where(el==e)[0].mean() for e in levels]
    for i,((title,D),pos) in enumerate(zip(panels,positions)):
        ax=fig.add_axes(pos);im=ax.imshow(D,origin='lower',cmap='viridis',vmin=0,vmax=float(D.max()))
        ax.set(title=title,xticks=ticks,yticks=ticks,xticklabels=[f'{v:g}' for v in levels],yticklabels=[f'{v:g}' for v in levels],
               xlabel='Elevation (deg)',ylabel='Elevation (deg)' if i in [0,2] else '')
        ax.tick_params(labelsize=23);ax.title.set_fontsize(31 if i<2 else 27)
        ax.text(-.15,1.12,chr(97+i),transform=ax.transAxes,fontsize=36)
        for sp in ax.spines.values():sp.set_visible(False)
        p=ax.get_position();cax=fig.add_axes([p.x1+.009,p.y0+.03,.009,p.height-.06])
        cb=fig.colorbar(im,cax=cax,ticks=[0,float(D.max())]);cb.ax.set_yticklabels(['0',f'{D.max():.2g}']);cb.ax.tick_params(labelsize=22);cb.outline.set_visible(False)
        if i==0 and outline:ax.add_patch(Rectangle((8.5,8.5),8,8,fill=False,ec='white',lw=3))
    corr=np.eye(5);off=np.triu_indices(26,1)
    for i in range(5):
        for j in range(i):corr[i,j]=corr[j,i]=spearmanr(panels[i][1][off],panels[j][1][off]).statistic
    ax=fig.add_axes([.765,.36,.19,.44])
    im=ax.imshow(np.ma.masked_where(np.triu(np.ones((5,5)),1).astype(bool),corr),cmap='viridis',vmin=0,vmax=1)
    labels=[p[0] for p in panels]
    ax.set_xticks(range(5),labels,rotation=55,ha='right',fontsize=25);ax.set_yticks(range(5),labels,fontsize=25)
    ax.set_title('Pairwise RDM similarity',fontsize=30,pad=28)
    ax.text(-.14,1.16,'f',transform=ax.transAxes,fontsize=36)
    for i in range(5):
        for j in range(i+1):ax.text(j,i,f'{corr[i,j]:.2f}',ha='center',va='center',fontsize=24,color='black' if corr[i,j]>.55 else 'white')
    for sp in ax.spines.values():sp.set_visible(False)
    p=ax.get_position();cb=fig.colorbar(im,cax=fig.add_axes([p.x1+.019,p.y0,.01,p.height]));cb.set_label('Spearman correlation',fontsize=25);cb.ax.tick_params(labelsize=23);cb.outline.set_visible(False)
    # Explicit ordering: elevation is the outer index; azimuth runs inside rings.
    order=fig.add_axes([.07,.055,.58,.045]);colors=np.array([[.65,.65,.65,1] if abs(e)==90 else plt.get_cmap('twilight')(a/360) for a,e in zip(az,el)])
    order.imshow(colors[None,:,:],aspect='auto');order.set_yticks([]);order.set_xticks(range(26),['pole' if abs(e)==90 else f'{a:g}' for a,e in zip(az,el)],fontsize=14,rotation=90)
    for x in [.5,8.5,16.5,24.5]:order.axvline(x,color='white',lw=3)
    for loc,e in zip(ticks,levels):order.text(loc,1.1,f'{e:g}°',transform=order.get_xaxis_transform(),ha='center',fontsize=22)
    order.set_xlabel('RDM order: elevation outer; azimuth inner (deg); unique poles at edges',fontsize=23,labelpad=12)
    for sp in order.spines.values():sp.set_visible(False)
    if outline:fig.text(.72,.09,'Outlined block: 0° elevation\nAzimuths 0°–315°',fontsize=25,ha='left')
    stem='figure6_fullspace_rdms_pairwise_similarity_split_vmin05_no_mt_large_top_explicit_heading_order_similarity_vmin00'+('' if outline else '_no_outline_or_inset')
    np.savez_compressed(CACHE/(stem+'.npz'),labels=np.array(labels),rdms=np.array([d for _,d in panels]),spearman=corr,stim_az=az,stim_el=el)
    save(fig,stem)


def adapted(fn,replacements):
    """Run established generators with local, checked layout generalizations."""
    code=inspect.getsource(fn)
    for old,new in replacements:
        assert old in code,(fn.__name__,old)
        code=code.replace(old,new)
    namespace=dict(fn.__globals__);exec(compile(code,str(Path(__file__)), 'exec'),namespace)
    return namespace[fn.__name__]


def stats_save(fig,stem):
    if 'horizontal_ring_preferences' not in stem:return save(fig,stem)
    if STATS_MODE=='native':stem='figure5_forward_backward_FI_and_preference'
    elif stem.endswith('_nmf'):stem=stem[:-4]
    # Single-row exports preserve the same tested curves, counts and p values.
    if stem.endswith('horizontal_ring_preferences'):
        for row,name,letters in [(0,'figure7_fi_forward_backward_1d485_0_elevation','abc'),(1,'gu2010_mstd_forward_bias_stats','def')]:
            f=pickle.loads(pickle.dumps(fig));axes=list(f.axes)
            if f._suptitle:f._suptitle.remove()
            for ax in axes[3*(1-row):3*(1-row)+3]:ax.remove()
            f.set_size_inches(29,8)
            for j,ax in enumerate(axes[3*row:3*row+3]):
                ax.set_position([.08+j*.315,.20,.245,.55])
                for t in ax.texts:
                    if len(t.get_text())==1:t.set_text(letters[j]);t.set_position((-.16,1.16))
            save(f,name)
    save(fig,stem)


def quantitative():
    global STATS_MODE
    reference=q.refs();alltables=[];nmfmodels=None
    for algorithm in ['nmf','ica_relu','ica_signed']:
        table,models=q.quantify(algorithm,reference);alltables.append(table)
        adapted(q.plot_quantitative,[('1-i','len(SPECS)-1-i'),
            ("yticks=[0,1],yticklabels=['uniform-normalized','Macaque-statistics'] if j==0 else ['', '']",
             "yticks=list(range(len(SPECS)-1,-1,-1)),yticklabels=[s[0] for s in SPECS] if j==0 else ['']*len(SPECS)"),
            ('ylim=(-.6,1.6)','ylim=(-.6,len(SPECS)-.4)')])(algorithm,table,reference)
        old=q.SPECS;q.SPECS=SPECS[:2]
        try:q.plot_ica_figure5(algorithm,models,reference)
        finally:q.SPECS=old
        if algorithm=='nmf':
            nmfmodels=models
            oldpd=q.ring_pd;STATS_MODE='native'
            q.ring_pd=lambda R,G:np.degrees(np.arctan2(np.einsum('su,s->u',R,np.sin(np.deg2rad(G[:,0]))*np.cos(np.deg2rad(G[:,1])),optimize=False),np.einsum('su,s->u',R,np.cos(np.deg2rad(G[:,0]))*np.cos(np.deg2rad(G[:,1])),optimize=False)))%360
            q.SPECS=SPECS[:2]
            try:q.plot_ica_figure5('nmf',models,reference)
            finally:q.ring_pd=oldpd;q.SPECS=old;STATS_MODE='ring'
    pd.concat(alltables).to_csv(TABLE/'all_methods_quantitative_comparisons.csv',index=False)
    shared.WORK=OUT/'diagnostics/three_model_quantitative_with_centroid'
    for p in [shared.WORK/'source_data',shared.WORK/'tables']:p.mkdir(parents=True,exist_ok=True)
    for p in q.CACHE.glob('*'):shutil.copy2(p,shared.WORK/'source_data'/p.name)
    for p in q.TABLE.glob('*'):shutil.copy2(p,shared.WORK/'tables'/p.name)
    path=b.PUB/'centroid_source_data_exports/neural_responses/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz'
    with np.load(path,allow_pickle=True) as z:R=z['response_hz'];G=np.column_stack([z['stim_azimuth_deg'],z['stim_elevation_deg']])
    point,angles=shared.centroid_metrics('MSTd population',R,G,20261127);centroids=[point]
    for i,(name,key,color) in enumerate(SPECS):
        data,_=nmfmodels[key];point,_=shared.centroid_metrics(name,data['native_response'],data['native_headings'],20261128+i,angles);centroids.append(point)
    pd.DataFrame(centroids).to_csv(shared.WORK/'tables/centroid_distance_ratios.csv',index=False)
    shared.STEM='figure5_model_data_quantitative_comparisons_a_d_e_MT16_nmf_three_models_with_centroid'
    adapted(shared.plot,[('3-i','len(SPECS)-1-i'),('yticks=[3,2,1,0]','yticks=list(range(len(SPECS)-1,-1,-1))'),('ylim=(-.5,3.5)','ylim=(-.5,len(SPECS)-.5)')])(alltables[0],reference,centroids)
    MANIFEST[shared.STEM]=dict(action='regenerated',models=[s[0] for s in SPECS])
    actual.OUT=OUT;actual.WORK=shared.WORK
    actual.STEM='figure5_model_data_quantitative_comparisons_MT16_nmf_three_models_actual_centroid_distances'
    adapted(actual.main,[('subgridspec','subgridspec')] if False else [
        ('add_gridspec(1,5,','add_gridspec(1,len(source.SPECS)+1,'),('3-i','len(source.SPECS)-1-i'),
        ('yticks=[3,2,1,0]','yticks=list(range(len(source.SPECS)-1,-1,-1))'),('ylim=(-.5,3.5)','ylim=(-.5,len(source.SPECS)-.5)')])()
    MANIFEST[actual.STEM]=dict(action='regenerated',models=[s[0] for s in SPECS])
    comp.OUT=OUT;comp.PRIOR=shared.WORK
    base='figure5_model_data_quantitative_comparisons_MT16_nmf_three_models_figure2_centroid_mean_normalized'
    for args in [[],['--directional'],['--directional','--halfwidth','20']]:
        comp.WORK=OUT/'diagnostics/figure5_figure2_centroid_mean_normalized';comp.STEM=base
        oldargs=sys.argv;sys.argv=[oldargs[0]]+args
        try:comp.main()
        finally:sys.argv=oldargs
        MANIFEST[comp.STEM]=dict(action='regenerated',models=[s[0] for s in SPECS])


def rotation():
    ex.OUT=OUT;ex.MODELS=SOURCE/'models';ex.r.OUT=OUT;ex.r.CACHE=CACHE;ex.r.save=save
    ex.r.names.replace=lambda text:label(text)
    ex.ROTATION_MT_TRANSFORM=lambda raw,key:raw if key=='UnnormUniformFlow' else raw/(np.linalg.norm(raw,axis=1,keepdims=True)+1e-12)
    ex.rotation()


def copy_independent():
    affected_prefixes=('figure4_','figure5_','figure6_','figure7_','gu2010_','rotation_')
    movie='image_sequence_v1_mt_speed_matched_centered_retrained_full_figure_text169_helvetica'
    for p in sorted((SOURCE/'figures').glob('*.pdf')):
        stem=p.stem
        if stem.startswith(affected_prefixes):continue
        target=OUT/'reference_figures' if stem==movie else FIG
        for ext in ['pdf','svg','png']:
            src=p.with_suffix('.'+ext)
            if src.exists():shutil.copy2(src,target/src.name)
        MANIFEST[stem]=dict(action='unchanged independent reference' if stem==movie else 'unchanged; not a four-model comparison',destination=str(target.relative_to(OUT)))


def finish():
    original=[p.stem for p in (SOURCE/'figures').glob('*.pdf')]
    mapping={}
    for old in original:
        new=old.replace('all_four','three_models')
        if old in MANIFEST:mapping[old]=old
        elif new in MANIFEST:mapping[old]=new
        else:raise AssertionError(('Missing source figure counterpart',old))
    for stem,info in MANIFEST.items():
        dest=OUT/info.get('destination','figures')
        for ext in ['pdf','svg','png']:assert (dest/(stem+'.'+ext)).exists(),(stem,ext)
    (OUT/'FIGURE_MANIFEST.json').write_text(json.dumps(MANIFEST,indent=2))
    (OUT/'SOURCE_TO_NEW_FIGURES.json').write_text(json.dumps(mapping,indent=2))
    (OUT/'README.txt').write_text(
        'THREE-MODEL MANUSCRIPT FIGURES — 2026-12-01\n\n'
        'Macaque-statistics = existing MacaqueFlow (bottom33% azimuth KDE sigma10deg; original L2 MT).\n'
        'Uniform-statistics = existing UnnormUniformFlow (raw MT; no population L2).\n'
        'Noise flow = existing NoiseFlow (original L2 MT). NormUniformFlow is excluded.\n'
        'Figure4 uses Uniform-statistics throughout, including raw MT, learned population, RDM, FI and tuning widths.\n'
        'No retraining, prior changes, neural data changes or FI smoothing changes (sigma7.5deg).\n'
        'Original figure files and model fits are preserved. Existing numerical caches are reused.\n'
        'Quantitative comparisons retain2000unit and run bootstrap draws; 896units/model.\n'
        'FI/preference statistics retain neural485FI and882preference references, respectively.\n'
        'Native26sphere-vector and horizontal-ring-vector preference versions remain separate.\n'
        'The movie-based V1→MT figure is an independent model and uses different fits. It is retained unchanged\n'
        'under reference_figures; it has NOT been relabeled as an unnormalized analytic MT16 model.\n'
        'Separate MT-normalization diagnostics retain their normalization labels because those labels describe the diagnostic.\n'
        'Source data for regenerated figures are under source_data; unchanged figure sources are linked there.\n'
        'SOURCE_TO_NEW_FIGURES.json provides a counterpart for every source PDF.\n')
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(source_figures=len(original),exported_main_figures=len(list(FIG.glob('*.pdf'))),models=[s[0] for s in SPECS],figure4='UnnormUniformFlow'),indent=2))
    print('COMPLETE',OUT,flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','models','stats','rotation','finish'],default='all');args=parser.parse_args()
    prepare()
    if args.stage in ['all','models']:
        for method in ['nmf','ica_relu','ica_signed']:model_figure(method)
        figure4();figure6(True);figure6(False)
    if args.stage in ['all','stats']:quantitative()
    if args.stage in ['all','rotation']:rotation()
    if args.stage=='all':copy_independent();finish()


if __name__=='__main__':
    with threadpool_limits(1):main()
