#!/usr/bin/env python3
"""Rebuild manuscript camera-dependent figures and tests from corrected weights."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/camera90-manuscript-20261125')
from pathlib import Path
import argparse,contextlib,json,pickle,shutil,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist,squareform
from scipy.stats import spearmanr,rankdata,binomtest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from threadpoolctl import threadpool_limits
import reworked_manuscript_figures as rw
import export_large_text_mstd_figures_20261105 as large
import export_manuscript_updates_20261121 as previous
import retrain_manuscript_camera90_20261125 as training
from combined_pd_widths_publication import preferred_directions_poledup
from widths_only_from_csv_preferredel_or_fixedel_with_inputG import preferred_directions,fwhm_beyeler_style
from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix
from real_mstd_fi_forward_backward_stats import fisher_unit_contributions
from real_mstd_forward_backward_by_elevation import signflip_and_bootstrap_batched
from stimulus_space_2d_flow_mt_model_real_mstd import load_real_mstd,interpolate_real_to_grid

ROOT=training.ROOT;OUT=training.OUT;FIG=OUT/'figures';CACHE=OUT/'source_data';TABLE=OUT/'tables';REVIEW=OUT/'review'
PUB=rw.PUB
SPECS=[('Macaque','MacaqueFlow','#D95F02'),('Uniform-L2','NormUniformFlow','#1B9E77'),
       ('Uniform','UnnormUniformFlow','#7570B3'),('Noise','NoiseFlow','#555555')]
REGISTRY={};ACTIVE='nmf'
ORIGINAL_FRAME=rw.load_frames;ORIGINAL_FI=rw.load_fisher_summary;ORIGINAL_RDM=rw.load_rdm_summary
KW=dict(noise_model='const',fano=1.,rate_floor_abs=1e-9,rate_floor_frac=.02,
        rectify_for_fi=False,tuning_smooth_sigma_deg=7.5)

def save(fig,stem):
    for ext in ['pdf','svg','png']:
        FigureCanvasAgg(fig)
        fig.savefig(FIG/f'{stem}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.22)
    FigureCanvasAgg(fig)
    fig.savefig(REVIEW/f'{stem}.png',dpi=55,bbox_inches='tight',pad_inches=.12)
    plt.close(fig);print('EXPORTED',stem,flush=True)

def collect(algorithm):
    registry={}
    for label,key,color in SPECS:
        files=sorted((OUT/key).glob(('nmf' if algorithm=='nmf' else 'ica')+'_run_*.npz'))
        assert len(files)==14,(algorithm,key,len(files))
        native=[];dense=[]
        for f in files:
            with np.load(f) as z:
                prefix='' if algorithm=='nmf' else 'relu_' if algorithm=='ica_relu' else 'signed_'
                native.append(z[prefix+'native_response']);dense.append(z[prefix+'dense_response'])
        Rn=np.hstack(native);R=np.hstack(dense)
        assert Rn.shape==(26,896) and R.shape==(120,896)
        with np.load(OUT/key/'evaluation.npz') as z:
            native_grid=z['native_headings'];dense_grid=z['dense_headings'];az=z['az_vals'];el=z['el_vals']
        # Preserve the manuscript's pole-compensated Eq.7 convention. Also save
        # the unweighted-native26 result to make that distinction reviewable.
        offset=R.min(0) if algorithm=='ica_signed' else np.zeros(896)
        positive=R-offset;positive_native=Rn-offset
        pa,pe=preferred_directions_poledup(dense_grid,positive,baseline_subtract='none')
        pna,pne=preferred_directions(native_grid,positive_native)
        widths=fwhm_beyeler_style(dense_grid,positive,width_method='preferred_el',fine_deg=.5,
            rectify=True,use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
        frame=pd.DataFrame(dict(NeuronID=np.arange(896),PD_az_plot_deg=pa,PD_el_plot_deg=pe,
            FWHM_width_deg=widths,native26_PD_azimuth=pna,native26_PD_elevation=pne,
            run=np.repeat(np.arange(1,15),64)))
        fisher=dict(az_vals=az,el_vals=el,X=positive,**fisher_maps_from_matrix(positive,az,el,**KW),
                    tuning_smooth_sigma_deg=np.array(7.5))
        rdms={}
        cube=R.reshape(5,24,896)
        for elevation in [0,45,-45]:
            X=cube[np.argmin(abs(el-elevation))]
            rdms[elevation]=dict(X=X,RDM=squareform(pdist(X,'cosine')),azimuths=az,elevation=np.array(elevation))
        registry[key]=dict(label=label,frame=frame,fisher=fisher,rdms=rdms,R=R,Rn=Rn,
                           grid=native_grid,dense_grid=dense_grid,color=color)
        folder=CACHE/algorithm;folder.mkdir(exist_ok=True)
        frame.to_csv(folder/f'{key}_preference_width_units.csv',index=False)
        np.savez_compressed(folder/f'{key}_population.npz',native_response=Rn,dense_response=R,
            summary_response=positive,native_headings=native_grid,dense_headings=dense_grid,
            run_id=frame.run,**{k:v for k,v in fisher.items() if k not in ['X']})
        if algorithm=='nmf':
            np.savez_compressed(CACHE/f'model_real_combined__{label}_fisher.npz',**fisher)
            aliases=[label]+(['Norm'] if key=='NormUniformFlow' else [])
            for alias in aliases:
                np.savez_compressed(CACHE/f'model_real_combined__{alias}_fisher.npz',**fisher)
            rdm_label='UniformmL2' if key=='NormUniformFlow' else label
            for elevation in [0,45,-45]:
                token='p'+str(elevation) if elevation>=0 else 'm'+str(abs(elevation))
                np.savez_compressed(CACHE/f'model_real_combined__{rdm_label}__el_{token}_rdm.npz',**rdms[elevation])
    REGISTRY[algorithm]=registry

def install_loaders():
    def frames(keys=None):
        wanted=list(REGISTRY[ACTIVE])+['RealMSTd'] if keys is None else list(keys)
        out={k:REGISTRY[ACTIVE][k]['frame'].copy() for k in wanted if k in REGISTRY[ACTIVE]}
        other=[k for k in wanted if k not in out]
        if other:out.update(ORIGINAL_FRAME(other))
        return out
    def fi(path,key):
        return REGISTRY[ACTIVE][key]['fisher'] if key in REGISTRY[ACTIVE] else ORIGINAL_FI(PUB,key)
    def rdm(path,key,elevation=0):
        return REGISTRY[ACTIVE][key]['rdms'][int(elevation)] if key in REGISTRY[ACTIVE] else ORIGINAL_RDM(PUB,key,elevation)
    rw.load_frames=frames;rw.load_fisher_summary=fi;rw.load_rdm_summary=rdm

@contextlib.contextmanager
def capture(module,attribute='save'):
    old=getattr(module,attribute);got=[]
    def grab(fig,stem,*args,**kwargs):
        got.append(fig);return CACHE/str(Path(stem).name)
    setattr(module,attribute,grab)
    try:yield got
    finally:setattr(module,attribute,old)

def corrected_input_caches():
    with np.load(OUT/'NormUniformFlow/evaluation.npz') as z:
        grid=z['native_headings'];dense=z['dense_headings'];az=z['az_vals'];el=z['el_vals']
        flow=z['dense_flow'].reshape(120,-1);mt=z['dense_mt'];nativeflow=z['native_flow'].reshape(26,-1);native_mt=z['native_mt']
    for name,X in [('Optic_flow',flow),('MT',mt)]:
        np.savez_compressed(CACHE/f'flow_mt_fullspace_rdm_fisher_no_mds__{name}.npz',
            X=X,az_vals=az,el_vals=el,RDM=squareform(pdist(X,'cosine')),**fisher_maps_from_matrix(X,az,el,**KW))
    np.savez_compressed(CACHE/'model_real_combined__Real_MSTd_fisher.npz',**ORIGINAL_FI(PUB,'RealMSTd'))
    for elevation in [0,45]:
        np.savez_compressed(CACHE/f'model_real_combined__Real_MSTd__el_p{elevation}_rdm.npz',**ORIGINAL_RDM(PUB,'RealMSTd',elevation))
    old=np.load(PUB/'mstd_grid_rdm_four_representations.npz')
    np.testing.assert_allclose(old['stim_az'],grid[:,0]);np.testing.assert_allclose(old['stim_el'],grid[:,1])
    mats=dict(stim_az=grid[:,0],stim_el=grid[:,1],RDM_Optic_flow=squareform(pdist(nativeflow,'cosine')),
        RDM_MT=squareform(pdist(native_mt,'cosine')),RDM_MSTd_neurons=old['RDM_MSTd_neurons'])
    for key,tag in [('NormUniformFlow','UniformmL2'),('UnnormUniformFlow','Uniform'),('MacaqueFlow','Macaque')]:
        mats['RDM_'+tag]=squareform(pdist(REGISTRY['nmf'][key]['Rn'],'cosine'))
    np.savez_compressed(CACHE/'mstd_grid_rdm_four_representations.npz',**mats)
    np.savez_compressed(CACHE/'fullspace_rdm_downsampled__Model_MSTd_Noise_Flow.npz',
                       RDM=squareform(pdist(REGISTRY['nmf']['NoiseFlow']['Rn'],'cosine')))
    return mats

def figure4():
    import restyle_figure4_larger_text_20261124 as style
    originalPUB=rw.PUB;originalOUT=rw.OUT
    rw.PUB=CACHE;rw.OUT=CACHE
    try:
        with capture(rw) as figs:rw.figure4b()
    finally:rw.PUB=originalPUB;rw.OUT=originalOUT
    fig=figs[0];large.double_text(fig);large.layout(fig,2)
    # Reuse the latest typography, arrow weights, scatter sizes and label alignment.
    oldload=style.previous.load;oldroot=style.ROOT;oldout=style.OUT
    style.previous.load=lambda index:fig;style.OUT=FIG;style.ROOT=OUT
    try:style.main()
    finally:style.previous.load=oldload;style.ROOT=oldroot;style.OUT=oldout
    manifest=FIG/(style.STEM+'_style_manifest.json')
    d=json.loads(manifest.read_text());d['source']='corrected_camera90_manuscript_20261125/NormUniformFlow'
    d['style_template']='restyle_figure4_larger_text_20261124.py';manifest.write_text(json.dumps(d,indent=2))
    # The generator wrote source data at CACHE before styling.

def model_figure(algorithm):
    global ACTIVE
    ACTIVE=algorithm
    import figure5_tuning_space_models_with_uniform_l2_20260919 as f
    old=f.OUT;f.OUT=CACHE
    try:
        with capture(f) as figs:f.make_figure(rdm_mode='cosine',preferred_panel='scatter')
    finally:f.OUT=old
    fig=figs[0];large.double_text(fig);large.layout(fig,6)
    for ax in fig.axes:
        for text in ax.texts:
            if text.get_text().isalpha() and len(text.get_text())==1:
                text.set_text(text.get_text().lower());text.set_fontweight('normal')
    stem='figure5_tuning_space_models_with_uniform_l2_cosine_nozscore_rdm_colorbars_preferred_2d_scatter'
    if algorithm!='nmf':stem='figure5_beyeler_'+('ica_relu' if algorithm=='ica_relu' else 'ica_signed')+'_scaled3_tuning_space_models'
    if algorithm!='nmf':
        warning_runs=0
        for file in (OUT/'NoiseFlow').glob('ica_run_*.npz'):
            with np.load(file) as z:info=json.loads(str(z['metadata']))
            warning_runs+=any('did not converge' in warning for warning in info['warnings'])
        if warning_runs:
            fig.axes[3].set_title('Noise*',fontsize=30)
            fig.text(.5,-.01,f'*Noise ICA: {warning_runs}/14 runs reached the 800-iteration limit; interpret this control provisionally.',ha='center',fontsize=22)
    save(fig,stem)
    ACTIVE='nmf'

def figure6():
    import figure6_fullspace_rdms_with_geometry_allocation_20260919 as g
    import restyle_figure6_similarity_vmin08_20261124 as style
    g.PUB=CACHE;g.OUT=CACHE
    with capture(g) as figs:g.make_split_top_rdm_similarity_figure(panel_h_vmin=0,panel_h_vmax=1)
    fig=figs[0];large.double_text(fig);large.layout(fig,5)
    oldload=style.original.revision.load;oldout=style.OUT
    oldexport=large.export
    def clean_export(figure,stem):
        for text in figure.findobj(Text):
            if '→' in text.get_text():text.set_text(text.get_text().replace('→',r'$\rightarrow$'))
        return oldexport(figure,stem)
    large.export=clean_export
    style.original.revision.load=lambda index:fig
    style.OUT=FIG;(FIG/'source_data').mkdir(exist_ok=True)
    try:style.main()
    finally:style.original.revision.load=oldload;style.OUT=oldout;large.export=oldexport

def preference_stats(az,seed):
    forward=rw.circular_distance_deg(az,90)<=45;backward=rw.circular_distance_deg(az,270)<=45
    nF,nB=int(forward.sum()),int(backward.sum())
    projection=np.cos(np.deg2rad(az-90))
    test=signflip_and_bootstrap_batched(projection,100000,seed)
    return {**test,'n_units':len(az),'n_forward':nF,'n_backward':nB,
        'binomial_p':float(binomtest(nF,nF+nB,.5,alternative='greater').pvalue)}

def statistics_figures():
    import figure7_fi_forward_backward_1d485 as fi
    originalPUB=fi.PUB;old_save=fi.save
    neural=fi.load_1d_mstd_panel()
    fi.PUB=CACHE
    try:
        models=[fi.model_panel('Macaque','Macaque-statistics model',20261125,100000),
                fi.model_panel('Uniform-L2','Uniform-L2 model',20261126,100000)]
    finally:fi.PUB=originalPUB
    panels=[neural]+models
    curve_rows=[];stat_rows=[]
    for az,y,s in panels:
        stat_rows.append(s);curve_rows.extend(dict(population=s['population'],azimuth_deg=a,normalized_FI=v) for a,v in zip(az,y))
    pd.DataFrame(stat_rows).to_csv(TABLE/'figure7_fi_forward_backward_1d485_0_elevation_statistics.csv',index=False)
    pd.DataFrame(curve_rows).to_csv(CACHE/'figure7_fi_forward_backward_1d485_0_elevation_curves.csv',index=False)
    verified=ROOT/'manuscript_figure_updates_20261121/source_data/gu2010_fig4D_verified_882_neurons.csv'
    pdreal=pd.read_csv(verified).preferred_azimuth_deg.to_numpy()
    preferences=[pdreal,REGISTRY['nmf']['MacaqueFlow']['frame'].PD_az_plot_deg.to_numpy(),
                 REGISTRY['nmf']['NormUniformFlow']['frame'].PD_az_plot_deg.to_numpy()]
    titles=['MSTd (Gu 2010)\nN = 882','Macaque-statistics model\nN = 896','Uniform-L2 model\nN = 896']
    pst=[preference_stats(a,20261125+i) for i,a in enumerate(preferences)]
    pd.DataFrame([dict(population=t,**s) for t,s in zip(titles,pst)]).to_csv(TABLE/'preferred_forward_backward_statistics.csv',index=False)
    def draw_fi(ax,j):
        az,y,s=panels[j]
        fi.plot_curve_panel(ax,az,y,s['population'],chr(97+j),s['signflip_p_one_sided_forward_gt_backward'],ylabel='Normalized FI' if j==0 else '')
        ax.set_ylim(0,1.25)
    def draw_pref(ax,j):
        a=preferences[j];s=pst[j]
        ax.hist(a,bins=np.arange(0,361,15),color='#527c9c',ec='white',lw=.6)
        ax.axvspan(45,135,color='#1b9e77',alpha=.1,lw=0);ax.axvspan(225,315,color='#d95f02',alpha=.1,lw=0)
        ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel='Preferred azimuth (deg)',ylabel='Neurons' if j==0 else '',title=titles[j])
        ax.set_ylim(0,ax.get_ylim()[1]*1.55)
        p=s['binomial_p'];ptext='p < 0.0001' if p<1e-4 else f'p = {p:.2g}'
        ax.text(.5,.97,f'Forward: {s["n_forward"]}; backward: {s["n_backward"]}\n{ptext}',transform=ax.transAxes,ha='center',va='top',fontsize=21)
        ax.text(-.15,1.18,chr(100+j),transform=ax.transAxes,fontsize=34);rw.style_axis(ax)
    rw.setup_style()
    for mode,stem in [('fi','figure7_fi_forward_backward_1d485_0_elevation'),('pref','gu2010_mstd_forward_bias_stats'),('both','figure5_forward_backward_FI_and_preference')]:
        fig,axes=plt.subplots(2 if mode=='both' else 1,3,figsize=(28,15 if mode=='both' else 7),squeeze=False)
        fig.subplots_adjust(left=.08,right=.98,bottom=.15,top=.82,wspace=.4,hspace=.7)
        for j in range(3):
            if mode in ['fi','both']:draw_fi(axes[0,j],j)
            if mode in ['pref','both']:draw_pref(axes[-1,j],j)
        for ax in axes.flat:
            ax.title.set_size(31);ax.xaxis.label.set_size(29);ax.yaxis.label.set_size(29);ax.tick_params(labelsize=26)
            for line in ax.lines:line.set_linewidth(max(line.get_linewidth(),3))
            for t in ax.texts:
                if len(t.get_text())==1:
                    t.set_fontsize(36);t.set_position((-.18,1.25));t.set_va('bottom')
                elif t.get_text().startswith('p'):t.set_fontsize(25)
        save(fig,stem)

def quantitative_comparisons():
    import manuscript_revision_statistics_20261121 as stats
    stats.OUT=OUT;stats.TABLE=TABLE;stats.CACHE=CACHE;stats.PUB=PUB
    stats.RNG=np.random.default_rng(20261125)
    stats.comparisons()
    import update_model_data_comparison_485_FI_20261123 as newer
    newer.OLD=OUT;newer.OUT=OUT
    data=newer.update_statistics()
    # Preserve the latest neural-reference split: 246 for geometry/elevation;
    # 485 for forward/backward FI. Corrected model draws replace old ones first.
    original_export=newer.export.export
    def revised_export(fig,stem):
        for j,ax in enumerate(fig.axes[:5]):
            if j in [1,2]:
                metric=['cosine_RDM_spearman_el0','cosine_RDM_spearman_el45'][j-1]
                d=data[(data.metric==metric)&data.model.isin([s[0] for s in SPECS])]
                lo=min(.85,float(d.ci_low.min())-.025);ax.set_xlim(max(-1,lo),1.005)
            for t in ax.texts:
                if len(t.get_text())==1:t.set_fontweight('normal')
        save(fig,stem)
    newer.export.export=revised_export
    try:newer.plot(data);newer.plot(data,'poisson')
    finally:newer.export.export=original_export
    oldpath=ROOT/'manuscript_figure_updates_20261123/model_data_unit_bootstrap_comparisons.csv'
    if not oldpath.exists():oldpath=ROOT/'manuscript_figure_updates_20261121/tables/model_data_unit_bootstrap_comparisons.csv'
    old=pd.read_csv(oldpath)
    comparison=data.merge(old,on=['model','metric','noise_model'],suffixes=('_corrected','_legacy'))
    comparison['estimate_change']=comparison.estimate_corrected-comparison.estimate_legacy
    comparison.to_csv(TABLE/'legacy_vs_corrected_model_comparisons.csv',index=False)
    return data

def rankrho(a,b,flow=None):
    if flow is None:return float(spearmanr(a,b).statistic)
    x=rankdata(a);y=rankdata(b);v=rankdata(flow);design=np.column_stack([np.ones(len(v)),v])
    x=x-design@np.linalg.lstsq(design,x,rcond=None)[0]
    y=y-design@np.linalg.lstsq(design,y,rcond=None)[0]
    return float(np.corrcoef(x,y)[0,1])

def run_cluster_controls():
    rng=np.random.default_rng(20261125)
    picks=rng.integers(14,size=(5000,14))
    signs=1-2*((np.arange(2**14)[:,None]>>np.arange(14))&1)
    rows=[];per_run=[]
    for label,key,_ in SPECS:
        z=REGISTRY['nmf'][key];az=z['fisher']['az_vals'];els=z['fisher']['el_vals']
        units=fisher_unit_contributions(z['fisher']['X'],az,els,**KW)['F_azimuth']
        f=rw.circular_distance_deg(az,90)<=45;b=rw.circular_distance_deg(az,270)<=45
        unitF=units[np.argmin(abs(els))][f].mean(0);unitB=units[np.argmin(abs(els))][b].mean(0)
        pref=z['frame'].PD_az_plot_deg.to_numpy()
        for metric,a,c in [('FI_forward_backward',unitF.reshape(14,64).sum(1),unitB.reshape(14,64).sum(1)),
            ('preference_forward_backward',(rw.circular_distance_deg(pref,90)<=45).reshape(14,64).sum(1),
             (rw.circular_distance_deg(pref,270)<=45).reshape(14,64).sum(1))]:
            delta=a-c;null=signs@delta
            probability=float(np.mean(null>=delta.sum()-1e-12))
            draws=a[picks].sum(1)/np.maximum(c[picks].sum(1),1e-15)
            low,high=np.percentile(draws,[2.5,97.5])
            rows.append(dict(model=label,metric=metric,ratio=a.sum()/c.sum(),ci_low=low,ci_high=high,
                exact_run_signflip_p_one_sided=probability,n_runs=14,n_units=896,
                interpretation='initialization uncertainty conditional on one shared training stimulus set'))
            per_run.extend(dict(model=label,metric=metric,run=i+1,forward=x,backward=y) for i,(x,y) in enumerate(zip(a,c)))
    pd.DataFrame(rows).to_csv(TABLE/'run_cluster_forward_backward_controls.csv',index=False)
    pd.DataFrame(per_run).to_csv(CACHE/'per_run_forward_backward_contributions.csv',index=False)

def rdm_comparisons():
    import manuscript_revision_statistics_20261121 as st
    a,e,real,ids=load_real_mstd(ROOT/'common_run_scripts/all_neurons_mstd.csv')
    with np.load(CACHE/'mstd_grid_rdm_four_representations.npz') as z:
        np.testing.assert_array_equal(z['RDM_MSTd_neurons'],squareform(pdist(real,'cosine')))
        nativeflow=z['RDM_Optic_flow']
    rng=np.random.default_rng(20261125);rows=[];distances=[]
    with np.load(OUT/'NormUniformFlow/evaluation.npz') as z:
        az=z['az_vals'];el=z['el_vals'];flow=z['dense_flow'].reshape(120,-1)
    _,_,interp=interpolate_real_to_grid(a,e,real,az,el)
    for grid_name,real_X,flow_D,boots in [('native26',real,nativeflow,2000),
        ('interpolated_model_grid',interp,squareform(pdist(flow,'cosine')),500)]:
        upper=np.triu_indices(len(real_X),1);flowv=flow_D[upper]
        rc=rng.multinomial(real_X.shape[1],np.full(real_X.shape[1],1/real_X.shape[1]),size=boots)
        realvectors=st.weighted_rdm_vectors(real_X,np.vstack([np.ones(real_X.shape[1]),rc]))
        for label,key,_ in SPECS:
            X=REGISTRY['nmf'][key]['Rn' if grid_name=='native26' else 'R']
            mc=rng.multinomial(896,np.full(896,1/896),size=boots)
            modelvectors=st.weighted_rdm_vectors(X,np.vstack([np.ones(896),mc]))
            for adjusted in [False,True]:
                point=rankrho(modelvectors[0],realvectors[0],flowv if adjusted else None)
                values=np.array([rankrho(m,r,flowv if adjusted else None) for m,r in zip(modelvectors[1:],realvectors[1:])])
                lo,hi=np.nanpercentile(values,[2.5,97.5])
                rows.append(dict(model=label,grid=grid_name,flow_regressed=adjusted,spearman=point,
                    ci_low=lo,ci_high=hi,n_model=896,n_neural=246,n_boot=boots,n_heading_pairs=len(upper[0])))
    pd.DataFrame(rows).to_csv(TABLE/'fullspace_raw_and_flow_regressed_RDM_comparisons.csv',index=False)
    # Full-native-grid slice distances at both elevations, for all four variants.
    for label,key,_ in SPECS:
        D=squareform(pdist(REGISTRY['nmf'][key]['Rn'],'cosine'));neural=squareform(pdist(real,'cosine'))
        for me in [0,45]:
            mi=np.flatnonzero(e==me);mv=D[np.ix_(mi,mi)][np.triu_indices(8,1)]
            for ne in [0,45]:
                ni=np.flatnonzero(e==ne);nv=neural[np.ix_(ni,ni)][np.triu_indices(8,1)]
                distances.append(dict(model=label,model_elevation=me,neural_elevation=ne,
                    cosine_distance=float(1-np.dot(mv,nv)/np.linalg.norm(mv)/np.linalg.norm(nv)),
                    raw_euclidean_distance=float(np.linalg.norm(mv-nv)),
                    zscored_euclidean_distance=float(np.linalg.norm((mv-mv.mean())/mv.std(ddof=1)-(nv-nv.mean())/nv.std(ddof=1))),
                    spearman=float(spearmanr(mv,nv).statistic),n_pairs=28))
    d=pd.DataFrame(distances);d.to_csv(TABLE/'rdm_0_45_fullgrid_slice_comparisons.csv',index=False)
    for metric in ['cosine_distance','raw_euclidean_distance','zscored_euclidean_distance']:
        fig,axes=plt.subplots(1,4,figsize=(24,6));fig.subplots_adjust(wspace=.65,left=.08,right=.97,bottom=.22,top=.78)
        vmax=float(d[metric].max())
        for ax,(label,key,_),letter in zip(axes,SPECS,'abcd'):
            z=d[d.model==label].pivot(index='model_elevation',columns='neural_elevation',values=metric).to_numpy()
            im=ax.imshow(z,cmap='viridis',vmin=0,vmax=vmax)
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['0°','45°'],yticklabels=['0°','45°'],
                xlabel='MSTd elevation',ylabel='Model elevation',title=label)
            for i in range(2):
                for j in range(2):ax.text(j,i,f'{z[i,j]:.2f}',ha='center',va='center',color='white' if z[i,j]<vmax*.5 else 'black',fontsize=24)
            ax.text(-.15,1.15,letter,transform=ax.transAxes,fontsize=30)
            fig.colorbar(im,ax=ax,fraction=.045,pad=.04)
        save(fig,'rdm_0_45_fullgrid_slice_'+metric+'_comparison')

def supporting_figures():
    """Camera-dependent SI present in the draft, rebuilt with current responses."""
    import si_elevation_geometry_model_data_comparison as si
    si.PUB=CACHE;si.OUT=CACHE
    with capture(si,'save_all') as figs:si.main()
    for i,fig in enumerate(figs):
        large.double_text(fig)
        for t in fig.findobj(Text):t.set_fontweight('normal')
        for ax in fig.axes:
            if ax.get_title() == 'Model RDM vs MSTd RDM':
                ax.set_ylim(.75, 1.015)
            if ax.get_title() == 'Input optic-flow FI metric':
                ax.legend(loc='center', bbox_to_anchor=(.5,.56),
                          ncol=2,frameon=False,fontsize=20)
        save(fig,'si_elevation0_45_rdm_fi_model_data_input_comparison'+('' if i==0 else f'_{i}'))
    old=rw.load_response_npz
    mapping={label:key for label,key,_ in SPECS}
    def response(path,key):
        return REGISTRY['nmf'][mapping[key]]['fisher'] if key in mapping else old(PUB,key)
    rw.load_response_npz=response
    try:
        with capture(rw) as figs:rw.mean_population_activity_reproduction()
    finally:rw.load_response_npz=old
    fig=figs[0];large.double_text(fig)
    save(fig,'mean_population_activity_across_azimuth_axes_reworked')
    # The historical MT-only slices contain no learned MST weights but their
    # responses still depend on the corrected input camera.
    fig,axes=plt.subplots(2,4,figsize=(27,12));fig.subplots_adjust(wspace=.55,hspace=.65,left=.07,right=.97,bottom=.12,top=.85)
    for row,(key,label) in enumerate([('NormUniformFlow','Normalized MT'),('UnnormUniformFlow','Unnormalized MT')]):
        with np.load(OUT/key/'evaluation.npz') as z:
            X=z['dense_mt'];az=z['az_vals'];el=z['el_vals']
        cube=X.reshape(5,24,9000);F=fisher_maps_from_matrix(X,az,el,**KW)['F_azimuth']
        mats=[squareform(pdist(cube[e],'cosine')) for e in [1,2,3]];vmax=max(m.max() for m in mats)
        for col,(D,elevation) in enumerate(zip(mats,[-45,0,45])):
            im=axes[row,col].imshow(D,origin='lower',extent=[0,360,0,360],cmap='viridis',vmin=0,vmax=vmax)
            axes[row,col].set(title=f'{label}\nRDM at {elevation}°',xlabel='Azimuth (deg)',ylabel='Azimuth (deg)')
            fig.colorbar(im,ax=axes[row,col],fraction=.045,pad=.03)
        scale=F[1:4].max()
        for ei,color,elevation in [(1,'#4676a5',-45),(2,'#222222',0),(3,'#c07739',45)]:
            axes[row,3].plot(az,F[ei]/scale,color=color,label=f'{elevation}°',lw=4)
        axes[row,3].set(title=label+'\nFisher metric',xlabel='Azimuth (deg)',ylabel='FI / common maximum',ylim=(0,1.08))
        for col in range(4):axes[row,col].text(-.15,1.18,chr(97+row*4+col),transform=axes[row,col].transAxes,fontsize=30)
    fig.legend(*axes[0,3].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=23)
    save(fig,'model_mt_rdm_fisher_slices')
    # Recompute the original circular skewness and Gaussian-fit controls.
    import rdm_activity_skewness_followup_figures as skew
    skew.setup_style()
    original=skew.save_all
    captured=[]
    def grab(fig,base):captured.append((fig,Path(base).name))
    skew.save_all=grab
    try:summary=skew.make_skewness_figure(CACHE,np.random.default_rng(20261125),7.5)
    finally:skew.save_all=original
    summary.to_csv(TABLE/'mstd_tuning_skewness_summary.csv',index=False)
    for fig,name in captured:
        if fig.get_constrained_layout():fig.set_layout_engine(None)
        large.double_text(fig)
        fig.set_size_inches(32,20)
        fig.subplots_adjust(left=.07,right=.97,bottom=.09,top=.94,wspace=.4,hspace=.55)
        for t in fig.findobj(Text):t.set_fontweight('normal')
        for ax in fig.axes:
            ax.grid(False)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        save(fig,name)
    # Keep the histogram-only summary that was also used as the draft SI crop.
    metrics=pd.read_csv(CACHE/'mstd_tuning_skewness_unit_metrics.csv')
    rw.setup_style()
    plt.rcParams.update({'font.size':22,'axes.titlesize':26,'axes.labelsize':24,
                         'xtick.labelsize':20,'ytick.labelsize':20})
    fig,axes=plt.subplots(1,5,figsize=(28,6));fig.subplots_adjust(left=.065,right=.985,wspace=.4,bottom=.20,top=.8)
    for ax,(label,_,color) in zip(axes,[*SPECS,('MSTd neurons','RealMSTd','#222222')]):
        v=metrics.loc[metrics.dataset==label,'weighted_skewness'].dropna()
        ax.hist(v,bins=30,density=True,color=color,alpha=.8,ec='none')
        ax.set(title=label,xlabel='Circular tuning skewness',ylabel='Density')
    save(fig,'nmf_models_mstd_circular_tuning_skewness_distributions')
    import corrected_camera90_supporting_geometry_20261125 as geometry
    # When this module is __main__, pass the live registry rather than a second
    # empty module instance created by the supporting module's import.
    import sys
    geometry.rebuild=sys.modules[__name__]
    geometry.run()

def report(algorithms):
    training_rows=[]
    for label,key,_ in SPECS:
        for algo in ['nmf']+(['ica'] if 'ica_relu' in algorithms else []):
            for f in sorted((OUT/key).glob(algo+'_run_*.npz')):
                with np.load(f) as z:
                    d=json.loads(str(z['metadata']));d.update(model=label,method=algo);training_rows.append(d)
    pd.DataFrame(training_rows).to_csv(TABLE/'all_training_runs.csv',index=False)
    convergence=[]
    for method in ['nmf','ica']:
        for label,key,_ in SPECS:
            sample=[r for r in training_rows if r['method']==method and r['model']==label]
            if not sample:continue
            limit=1400 if method=='nmf' else 800
            convergence.append(dict(model=label,method=method,runs=len(sample),iteration_limit=limit,
                runs_at_iteration_limit=sum(r['iterations']>=limit for r in sample),
                median_iterations=float(np.median([r['iterations'] for r in sample]))))
    pd.DataFrame(convergence).to_csv(TABLE/'solver_convergence.csv',index=False)
    captions='''CORRECTED-CAMERA FIGURE CAPTIONS

Figure 4. Corrected 90-degree optic-flow→MT→MST model. (a) Processing stages, with global MT L2 normalization and a learned nonnegative decomposition. (b,c) Predicted preferred-azimuth distribution and preferred-elevation tuning widths for 896 units. (d–f) Non-z-scored cosine RDMs at zero elevation for flow, MT and MST, with separate explicit color scales. (g–i) Corresponding fixed-variance Fisher metrics, each normalized to its azimuthal maximum. All inputs use the calibrated, centered 15×15 pinhole camera (focal length 7.5 pixels; 90 degrees at pixel-cell boundaries). All other model parameters are retained.

Figure 5 (combined and standalone source figures). Forward/backward FI and preference comparisons. FI panels a–c show MSTd, Macaque-statistics and Uniform-L2, respectively; preferred-heading panels d–f have the same population order. The neural FI reference remains the 485-neuron visual-only cardinal-heading dataset, excluding the intermediate headings before periodic interpolation, with independent-Poisson variability. Model FI retains the established constant-variance metric. Forward and backward comparisons average the ±45-degree sectors centered at 90 and 270 degrees. Preferred-heading neural data remain the 882-neuron Gu2010 workbook; model populations contain 896 units each. Exact conditional binomial preference tests and paired sign-flip FI tests are recomputed for the models; the neural input curves and exclusions are unchanged. Model-unit p-values describe the fitted population, not independent neural recordings or training datasets. Run-level sensitivity results should be distinguished from unit bootstraps.

Figure 6. Full-sphere RDMs on the shared 26-heading grid: optic flow, unchanged MSTd neural responses, Uniform-L2, Uniform, Macaque-statistics and Noise (a–f), with pairwise Spearman RDM similarity in g. Elevation is the outer index and azimuth the inner index; two poles occupy single edge cells. Similarity is displayed over 0–1 in the lower triangle. Both versions are provided: with the outlined equatorial optic-flow block and its detailed azimuth inset, and with both removed. All corrected flow, MT and model RDMs are recomputed from the new camera-dependent responses; the neural RDM is verified to be unchanged.

Figure 7 (historical filename begins figure5_tuning_space). Columns are Macaque-statistics, Uniform-L2, Uniform, and Noise. Rows show pole-compensated activity-vector-sum preferred-heading scatter, preferred-elevation FWHM versus preferred azimuth, fixed-variance Fisher metrics at −45/0/+45 elevation, and raw cosine RDMs at 0 and +45 elevation. One common FI scale is used across the three elevation curves within a model, and the two RDM slices share one explicit color scale within each model. Fourteen runs of 64 units provide 896 units per model; no seed filtering is applied. Width calculation, preferred-direction convention and smoothing are unchanged. Unweighted native26 preferences are separately exported as a diagnostic.

ICA supplements. Same corrected inputs, MT, evaluation grids and summary methods as Figure7, with NMF replaced by FastICA (64 components, fourteen initializations, unit-variance whitening, parallel/logcosh, max_iter800, tol1e-4). Full SVD whitening is cached exactly between initializations, without randomized or approximate PCA. Signed and ICA-ReLU figures use the same learned mixing axes: raw signed mixing weights versus their positive part before projection. Signed summary metrics use a constant per-unit minimum offset, while signed RDMs use unshifted responses. Convergence warnings are retained. No reconstruction-coefficient tuning is substituted for projected tuning.

Model–data quantitative comparisons. Width-curve and 0/45 RDM Spearman correlations, elevation peak-FI ratios, and forward/backward FI ratios are recomputed using independent unit bootstraps. The 246-neuron sphere dataset supplies geometry and elevation comparisons; the 485-neuron dataset supplies the forward/backward FI reference. Both matched constant-variance and Poisson forward/backward variants are exported. Confidence intervals are conditional on the fitted ensembles; model units within a training run are not independent model instances. Native and interpolated fullspace RDM residualization controls are exported separately. Cross-elevation RDM-vector comparisons distinguish raw Euclidean, z-scored-vector Euclidean and cosine distances explicitly.
'''
    (OUT/'CAPTIONS.txt').write_text(captions)
    manifest=[dict(paper_figure='4',file='figure4_flow_mt_mst_geometry_overview_0_elevation',dependencies='corrected flow, MT and Uniform-L2'),
        dict(paper_figure='5',file='figure5_forward_backward_FI_and_preference',dependencies='new Macaque/Uniform-L2; unchanged Gu2010 882 and 485'),
        dict(paper_figure='6',file='figure6_fullspace_rdms_pairwise_similarity_split_vmin05_no_mt_large_top_explicit_heading_order_similarity_vmin00',dependencies='new input/four NMF RDMs; unchanged neural RDM'),
        dict(paper_figure='7',file='figure5_tuning_space_models_with_uniform_l2_cosine_nozscore_rdm_colorbars_preferred_2d_scatter',dependencies='all four corrected NMF models'),
        dict(paper_figure='SI',file='si_elevation0_45_rdm_fi_model_data_input_comparison',dependencies='corrected input/four NMF; unchanged neural'),
        dict(paper_figure='SI',file='model_mt_rdm_fisher_slices',dependencies='corrected MT with and without normalization'),
        dict(paper_figure='SI',file='mean_population_activity_across_azimuth_axes_reworked',dependencies='corrected model responses; unchanged neurons'),
        dict(paper_figure='SI',file='mstd_tuning_skewness_analysis',dependencies='corrected model circular tuning and Gaussian fits; unchanged neurons')]
    if 'ica_relu' in algorithms:
        manifest.extend([dict(paper_figure='SI',file='figure5_beyeler_ica_relu_scaled3_tuning_space_models',dependencies='four corrected ICA positive-mixing readouts'),
            dict(paper_figure='SI',file='figure5_beyeler_ica_signed_scaled3_tuning_space_models',dependencies='same four ICA fits; signed mixing readouts')])
    pd.DataFrame(manifest).to_csv(OUT/'FIGURE_REPLACEMENT_MANIFEST.csv',index=False)
    (OUT/'CAMERA_CORRECTION_REPORT.txt').write_text(
        'CAMERA-CORRECTED MANUSCRIPT MODELS — 25 November 2026\n\n'
        'The original 15×15 focal-length-16 pinhole camera spanned approximately 47 degrees between extreme pixel centers (approximately 50 degrees at pixel boundaries). '
        'All new fits use a centered 15×15 camera with focal length 7.5 pixels and 90-degree field of view at pixel-cell boundaries. '
        'The principal point is (7,7). Both translation AND rotation are corrected for this principal point. Heading 90 is expansion; 270 contraction; 0/180 lateral. '
        'The rotation mapping was tested by projecting a spherical tangent field back into the pinhole plane.\n\n'
        'Four NMF variants: Uniform-L2, Uniform (no MT normalization), Macaque-statistics (empirical joint azimuth/elevation prior, global MT L2), and Noise (independent Gaussian u/v fields, global MT L2). '
        'Each has 6000 training inputs, fourteen 64-component fits, and 896 projected units. The Uniform-L2 ensemble is reused from the completed EXACT matched camera90 experiment; all other NMF fits are new. '
        'The noise training distribution has no physical FOV; its test responses nevertheless must be evaluated on the corrected camera, and its ensemble was rerun as requested. '
        'Training translations retain magnitudes 3–6 and small rotations ±.1. Macaque azimuth/elevation is sampled from the existing verified joint prior; speed is not newly coupled to heading.\n\n'
        'Current manuscript preferred-direction scatter uses the existing pole-compensated activity-vector-sum method, with no baseline subtraction for nonnegative projections. '
        'Unweighted native26 vector sums are also saved in every unit table so this convention is explicit. Widths retain preferred-elevation selection, p10 baseline adjustment and periodic .5-degree interpolation. '
        'NMF responses are X_MT W^T; no coefficient tuning, hidden per-unit scaling, or post hoc seed filtering is substituted. '
        'Fisher metrics retain constant variance and 7.5-degree circular smoothing. Poisson sensitivity calculations are separately reported. '
        'All newly displayed RDMs use raw, non-z-scored cosine responses. This removes the older Figure4 inconsistency where the MST RDM cache was z-scored while the flow and MT panels were not; that distinction is explicitly documented rather than attributed to the camera. '
        'Euclidean comparisons between RDM vectors remain separate analyses, including the explicitly named z-scored-vector control.\n\n'
        'Neural datasets are unchanged: 246 Gu2006 neurons for FI/geometry and matched 0/45 RDM comparisons; existing preference/width exports retain their original 255-neuron scope; '
        '485 Gu2010 visual neurons for forward/backward FI; 882 workbook neurons for preferred-heading statistics. The same input exclusions and interpolation are retained for the neural FI reference. '
        'Neural-only Figures2/3 are not regenerated because their data do not depend on the camera.\n\n'
        'Affected main figures: Figure4 flow→MT→MST overview; Figure5 combined forward/backward FI and preference statistics (also saved as the two standalone source figures); '
        'Figure6 full-sphere RDMs and lower-triangle similarity (with/without outlined block and inset); Figure7 four-model tuning-space comparison (its historical filename begins figure5). '
        'Model–data unit-bootstrap comparisons and their 485-neuron FI-reference versions, native/interpolated RDM residualization, and 0/45 RDM-vector comparisons are recomputed. '
        'Historical originals are preserved; use only outputs in this folder for the corrected set. Other historical camera-dependent exploratory figures outside this replacement set remain legacy outputs, not automatically validated.\n\n'
        +('ICA and ICA-ReLU supplements are also regenerated from the same corrected training inputs. Each condition shares one exact full-SVD whitening across fourteen ICA initializations; whitening is algebraically the same as sklearn FastICA unit-variance whitening. '
          'Both readouts come from each identical ICA fit: signed mixing axes, and positive-part mixing axes followed by projection (the established scaled3 definition). '
          'Signed summary metrics shift each unit by its minimum over the evaluation grid; signed RDMs retain raw signed projections. This is an algorithm control, not a positive firing-rate model. '
          'Warnings and convergence are retained for every run.\n' if 'ica_relu' in algorithms else 'ICA/ICA-ReLU training is still pending; these supplemental outputs are not yet replaced.\n'))
    with (OUT/'CAMERA_CORRECTION_REPORT.txt').open('a') as file:
        file.write('\nSOLVER CONVERGENCE\n'+pd.DataFrame(convergence).to_string(index=False)+'\n')
        file.write('The Noise ICA control reaches the canonical 800-iteration limit in all fourteen runs. Its signed and rectified figures are explicitly marked provisional. All other ICA conditions converge within the limit; no runs were silently discarded.\n' if 'ica_relu' in algorithms else '')
    (OUT/'START_HERE.txt').write_text(
        'Corrected 90-degree pinhole manuscript rebuild.\n\nUse figures/ for the regenerated main figures and comparison plots. '
        'The historical figure5_tuning_space filename corresponds to the paper Figure7; paper Figure5 is figure5_forward_backward_FI_and_preference. '
        'See CAMERA_CORRECTION_REPORT.txt for camera settings, algorithms, dataset bookkeeping and analysis distinctions. '
        'source_data/ contains corrected response/FI/RDM exports and tables/ contains newly computed statistics. '
        'Each training-condition directory contains every fitted basis and per-run log. Prior manuscript folders were not overwritten.\n')
    files=[Path(__file__),Path(training.__file__),ROOT/'common_run_scripts/train_uniform_l2_spherical_nmf_20261125.py',
           ROOT/'common_run_scripts/mst_pipeline_beyeler_norm.py',training.PRIOR]
    pd.DataFrame([dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]).to_csv(OUT/'source_manifest.csv',index=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--nmf-only',action='store_true');p.add_argument('--supplements-only',action='store_true');args=p.parse_args()
    for folder in [FIG,CACHE,TABLE,REVIEW]:folder.mkdir(exist_ok=True)
    with threadpool_limits(2):
        collect('nmf');install_loaders();corrected_input_caches()
        if not args.supplements_only:
            figure4();model_figure('nmf');figure6();statistics_figures();quantitative_comparisons();run_cluster_controls();rdm_comparisons();supporting_figures()
        algorithms=['nmf']
        if not args.nmf_only and (OUT/'ICA_COMPLETE.json').exists():
            for algo in ['ica_relu','ica_signed']:
                collect(algo);model_figure(algo);algorithms.append(algo)
        report(algorithms)
    (OUT/('NMF_OUTPUTS_COMPLETE.json' if args.nmf_only else 'OUTPUTS_COMPLETE.json')).write_text(json.dumps(dict(algorithms=algorithms)))
    print('REBUILT',algorithms,OUT,flush=True)

if __name__=='__main__':main()
