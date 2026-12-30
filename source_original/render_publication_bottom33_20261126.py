"""Selected manuscript figures: calibrated pinhole90 and bottom33 macaque prior."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-pub33')
from pathlib import Path
import argparse,json,pickle,re,shutil,time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.interpolate import CubicSpline,PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits
import prepare_publication_bottom33_20261126 as prep
import rebuild_camera90_manuscript_outputs_20261125 as b
import manuscript_model_display_names_20261125 as names

OUT=prep.OUT;FIG=OUT/'figures';CACHE=OUT/'source_data';TABLE=OUT/'tables';REVIEW=OUT/'review'
TUNING_SIGMA=10.;MANIFEST=[]

def fi_tag():return f'{TUNING_SIGMA:g}'.replace('.','p')


def clean(fig,stem):
    for text in fig.findobj(Text):
        s=text.get_text()
        s=re.sub(r'(?i)fore[\s–—-]*aft','forward/backward',s)
        s=re.sub(r'(?i)Macaque\s+statistics','Macaque-statistics',s)
        s=re.sub(r'(?i)(?:[:;,]?\s*|\n)(?:bottom|slowest)\s*33\s*%', '', s)
        if len(s)==1 and s.isupper():s=s.lower()
        text.set_text(s);text.set_fontfamily('Helvetica');text.set_fontweight('normal')
    names.apply(fig)
    records=[]
    for ai,ax in enumerate(fig.axes):
        descriptor=(ax.get_title()+' '+ax.get_ylabel()).lower()
        fi=('fisher' in descriptor or re.search(r'\bfi\b',descriptor) or 'fi_forward_backward' in stem)
        if not fi or ax.images:continue
        for li,line in enumerate(ax.lines):
            if getattr(line,'_display_smoothed',False):continue
            try:x=np.asarray(line.get_xdata(),float);y=np.asarray(line.get_ydata(),float)
            except (TypeError,ValueError):continue
            if len(x)<8 or np.ptp(x)<300 or not np.isfinite(y).all():continue
            order=np.argsort(x);xx=x[order];yy=y[order]
            xx,index=np.unique(xx,return_index=True);yy=yy[index]
            if xx[-1]>=360:xx=xx[:-1];yy=yy[:-1]
            if xx[0]!=0:continue
            dense=np.arange(360.)
            # Shape-preserving periodic display interpolation cannot introduce
            # extrema higher than the calculated, commonly normalized values.
            curve=PchipInterpolator(np.r_[xx-360,xx,xx+360],np.tile(yy,3))(dense)
            # Display interpolation only. Gaussian smoothing is applied to
            # tuning responses BEFORE derivatives, consistently with tests.
            smooth=np.maximum(curve,0)
            records.extend(dict(axis=ai,line=li,azimuth_deg=a,raw_plotted_FI=v) for a,v in zip(x,y))
            line.set_data(np.r_[dense,360],np.r_[smooth,smooth[0]]);line._display_smoothed=True
    if records:pd.DataFrame(records).to_csv(CACHE/(stem+'_FI_native_calculated_values.csv'),index=False)


def save(fig,stem):
    clean(fig,stem)
    for ext in ['pdf','svg','png']:
        fig.savefig(FIG/f'{stem}.{ext}',dpi=160,bbox_inches='tight',pad_inches=.22)
    fig.savefig(REVIEW/f'{stem}.png',dpi=45,bbox_inches='tight')
    # Preserve editable source and raw numerical caches separately.
    with (CACHE/(stem+'.pickle')).open('wb') as f:pickle.dump(fig,f)
    plt.close(fig)
    if stem not in MANIFEST:MANIFEST.append(stem)
    pd.DataFrame(dict(figure=MANIFEST)).to_csv(OUT/'FIGURE_MANIFEST.csv',index=False)
    print('EXPORTED',stem,flush=True)


def setup():
    prep.prepare()
    for folder in [FIG,CACHE,TABLE,REVIEW]:folder.mkdir(exist_ok=True)
    names.install();b.rw.setup_style()
    b.KW['tuning_smooth_sigma_deg']=TUNING_SIGMA
    b.OUT=prep.MODELS;b.FIG=FIG;b.CACHE=CACHE;b.TABLE=TABLE;b.REVIEW=REVIEW;b.save=save
    b.collect('nmf')
    for record in b.REGISTRY['nmf'].values():
        record['fisher']['tuning_smooth_sigma_deg']=np.array(TUNING_SIGMA)
        record['frame']['polecomp_azimuth_sensitivity']=record['frame'].PD_az_plot_deg
        record['frame']['polecomp_elevation_sensitivity']=record['frame'].PD_el_plot_deg
        record['frame']['PD_az_plot_deg']=record['frame'].native26_PD_azimuth
        record['frame']['PD_el_plot_deg']=record['frame'].native26_PD_elevation
    b.install_loaders();b.corrected_input_caches()


def figures45():
    b.rw.setup_style();b.model_figure('nmf')
    # Capture the established large-text Figure4 exporter, substituting no models.
    old=b.large.export
    b.large.export=lambda fig,stem:save(fig,stem+'2')
    try:b.figure4()
    finally:b.large.export=old
    # b.figure4 expects a style manifest written by its style module.


def stats_figure():
    import figure7_fi_forward_backward_1d485 as f
    from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix
    from real_mstd_fi_forward_backward_stats import fisher_unit_contributions
    old=(f.load_1d_mstd_panel,f.model_panel,f.fisher_maps_from_matrix,f.fisher_unit_contributions)
    def maps(*a,**kw):kw['tuning_smooth_sigma_deg']=TUNING_SIGMA;return fisher_maps_from_matrix(*a,**kw)
    def units(*a,**kw):kw['tuning_smooth_sigma_deg']=TUNING_SIGMA;return fisher_unit_contributions(*a,**kw)
    def neural():
        source=b.PUB/'mstd_1d_azimuth_vision_only_pd_width_fi_interpolated_poisson_cardinal_only_geometry.npz'
        with np.load(source) as z:az=z['dense_az'];R=z['interpolated_rates']
        assert R.shape==(24,485)
        kw=dict(b.KW);kw['noise_model']='poisson'
        F=maps(R,az,np.array([0.]),**kw)['F_azimuth'][0]
        U=units(R,az,np.array([0.]),**kw)['F_azimuth'][0]
        fm=b.rw.circular_distance_deg(az,90)<=45;bm=b.rw.circular_distance_deg(az,270)<=45
        uf=U[fm].mean(0);ub=U[bm].mean(0)
        s=b.signflip_and_bootstrap_batched(uf-ub,100000,20260924)
        s.update(population='MSTd population',n_units=485,forward_mean=float(uf.sum()),backward_mean=float(ub.sum()),
            smoothing_sigma_deg=TUNING_SIGMA,window_half_width_deg=45,noise_model='poisson',elevations='0',source=str(source))
        np.savez_compressed(CACHE/f'MSTd485_FI_sigma{fi_tag()}_source.npz',azimuth_deg=az,interpolated_rates=R,
            raw_FI=F,per_neuron_FI=U,smoothing_sigma_deg=TUNING_SIGMA)
        return az,F/F.max(),s
    def model(*a,**kw):
        az,y,s=old[1](*a,**kw);s['smoothing_sigma_deg']=TUNING_SIGMA;return az,y,s
    f.load_1d_mstd_panel=neural;f.model_panel=model;f.fisher_maps_from_matrix=maps;f.fisher_unit_contributions=units
    try:b.statistics_figures()
    finally:f.load_1d_mstd_panel,f.model_panel,f.fisher_maps_from_matrix,f.fisher_unit_contributions=old


def toy_figure():
    import update_centroid_density_all26_figures_20261125 as u
    import directional_heading_density_20261126 as directional
    grid,P,ids,frame=u.neural_population()
    geom=u.toy.camera_geometry('pinhole90');geom['camera']='pinhole90';geom['mask']=np.ones(26,bool)
    u.OUT=OUT/'toy_inference';u.OUT.mkdir(exist_ok=True)
    nd,ns,ni=directional.statistics(P,geom['T'],geom['r'],grid[:,1],seed=20261125)
    T=geom['T'];Rn=b.REGISTRY['nmf']['MacaqueFlow']['Rn'];M=u.directions(Rn,T)
    md,ms,mi=directional.statistics(M,geom['T'],geom['r'],grid[:,1],seed=20261126)
    np.savez_compressed(CACHE/'toy_directional_density_inference.npz',
        **{'neural_'+k:v for k,v in ni.items()},**{'model_'+k:v for k,v in mi.items()})
    oldclean=u.toy.clean_template
    def template():
        fig,top,schematic,ax,bar,snapshot=oldclean();ax.clear();bar.clear()
        import simple_model_additional_diagnostics_20260917 as t
        # Preserve the original toy noise model and interpolation, increasing
        # only Gaussian tuning smoothing to10degrees.
        for row,variant in enumerate(['circle_ordered','ellipse_uniform_angle','ellipse_high_aspect']):
            data=t.combined_1d_row_data(variant)
            theta=np.deg2rad(np.arange(360.))
            x,F=t.TOY.population_fi_from_curves(data['R_pool'].T,theta,fine_deg=1.,smooth_sigma_deg=TUNING_SIGMA,
                fano=1.,floor_frac=.02,floor_abs=1e-9)
            top[row*5+3].lines[0].set_data(x,F/F.max())
            np.savez_compressed(CACHE/f'toy_{variant}_FI_sigma{fi_tag()}.npz',azimuth_deg=x,raw_FI=F,smoothing_sigma_deg=TUNING_SIGMA)
        with np.load(t.OUTDIR/'ellipsoid_2d_pooled_response__nmf_fro.npz') as z:
            az,el=z['az_vals'],z['el_vals'];R=z['R_pool'].reshape(len(el),len(az),-1)
        curves=[]
        for e in [-45,0,45]:
            x,F=t.TOY.population_fi_from_curves(R[np.argmin(abs(el-e))].T,np.deg2rad(az),fine_deg=1.,
                smooth_sigma_deg=TUNING_SIGMA,fano=1.,floor_frac=.02,floor_abs=1e-9)
            curves.append((x,F))
            np.savez_compressed(CACHE/f'toy_ellipsoid_el{e}_FI_sigma{fi_tag()}.npz',azimuth_deg=x,raw_FI=F,smoothing_sigma_deg=TUNING_SIGMA)
        scale=max(F.max() for x,F in curves)
        for line,(x,F) in zip(top[18].lines,curves):line.set_data(x,F/scale)
        # Refresh the preservation snapshot AFTER the explicitly requested FI
        # recalculation. All other cached toy panels remain unchanged.
        snapshot=[(typ,artist,np.array(artist.get_ydata(),copy=True) if typ=='line' else values)
                  for typ,artist,values in snapshot]
        # Directional density on30degree display cells; no antipodal mirroring.
        az_edges=np.arange(0.,361.,30.);el_edges=np.arange(-90.,91.,30.)
        A,E=np.meshgrid((az_edges[:-1]+az_edges[1:])/2,(el_edges[:-1]+el_edges[1:])/2)
        targets=u.toy.training.base.headings(A,E)
        image=directional.evaluate(targets,P)
        im=ax.pcolormesh(az_edges,el_edges,image,cmap='viridis',shading='flat')
        ax.set(title='MSTd preferred-direction\ndensity',xlabel='Azimuth (deg)',ylabel='Elevation (deg)',xticks=[0,90,180,270,360],yticks=[-90,0,90])
        ax.title.set_size(25);ax.xaxis.label.set_size(23);ax.yaxis.label.set_size(23);ax.tick_params(labelsize=21)
        cb=fig.colorbar(im,cax=bar,ticks=[image.min(),image.max()]);cb.ax.set_yticklabels([f'{image.min():.1f}',f'{image.max():.1f}']);cb.ax.tick_params(labelsize=19);cb.outline.set_visible(False)
        return fig,top,schematic,ax,bar,snapshot
    u.toy.clean_template=template;u.toy.OUT=OUT/'toy_intermediate'
    u.toy.OUT.mkdir(exist_ok=True)
    # Route the existing generator's save calls to the requested flat figure set.
    original=Figure.savefig;stem=u.toy.STEM;done=False
    def capture(fig,path,*args,**kwargs):
        nonlocal done
        if not done:
            done=True;save(fig,stem)
        return None
    Figure.savefig=capture
    try:
        # save() itself must temporarily access the unpatched savefig.
        def captured(fig,path,*args,**kwargs):
            nonlocal done
            if done:return
            done=True;Figure.savefig=original
            try:save(fig,stem)
            finally:Figure.savefig=captured
        Figure.savefig=captured
        u.toy.make('pinhole90','MacaqueBottom33','Macaque-statistics','#d95f02',geom,nd,ns,md,ms)
    finally:Figure.savefig=original;u.toy.clean_template=oldclean
    pd.DataFrame([dict(population='MSTd population',**s) for s in ns]+[dict(population='Macaque-statistics',**s) for s in ms]).to_csv(TABLE/'toy_centroid_density_statistics.csv',index=False)


def flow_mds():
    import optic_flow_interpolated_full_sphere_euclidean_mds as m
    import optic_flow_full_sphere_mds_reference_wireframe as w
    m.SOURCE=CACHE/'flow_mt_fullspace_rdm_fisher_no_mds__Optic_flow.npz'
    F,index,az,el,sa,se,original,diagnostics=m.interpolate_fields()
    # Classical Euclidean MDS equals centered SVD; no N x N eigendecomposition.
    centered=F-F.mean(0);U,S,V=np.linalg.svd(centered,full_matrices=False);coordinates=U[:,:3]*S[:3]
    zero=coordinates[index[np.flatnonzero(el==0)[0]]]
    lateral=zero[0]-zero[np.flatnonzero(az==180)[0]]
    forward=zero[np.flatnonzero(az==90)[0]]-zero[np.flatnonzero(az==270)[0]]
    first=lateral/np.linalg.norm(lateral);second=forward-first*np.dot(first,forward);second/=np.linalg.norm(second)
    third=np.cross(first,second)
    if np.dot(coordinates[-1]-coordinates[0],third)<0:third=-third
    basis=np.column_stack([first,second,third]);oriented=coordinates@basis
    error=np.linalg.norm(pdist(oriented)-pdist(F))/np.linalg.norm(pdist(F));assert error<1e-10
    np.savez_compressed(CACHE/(m.STEM+'_source.npz'),interpolated_flow_features=F,
        original_flow_features=original,displayed_3d_coordinates=oriented,mesh_to_unique_heading_index=index,
        mesh_azimuth_deg=az,mesh_elevation_deg=el,display_basis=basis)
    w.OUT=CACHE
    originalsave=w.save;originalwire=w.wireframe
    def wire(ax,*args):
        artist=originalwire(ax,*args)
        from matplotlib.ticker import MaxNLocator
        for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:axis.set_major_locator(MaxNLocator(3))
        return artist
    w.wireframe=wire;w.save=save
    try:w.main()
    finally:w.save=originalsave;w.wireframe=originalwire
    diagnostics['pairwise_distance_relative_error_3D']=float(error)
    (TABLE/'flow_mds_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))


def mt_length():
    import mt_population_vector_length_unnormalized_elevations as p
    az=np.arange(360.);cam=prep.c.CalibratedCamera('pinhole90')
    fields=np.array([[cam(a,e) for a in az] for e in [0,45]])
    R=prep.c.calibration.mt_batch(fields.reshape(-1,15,15,2)).reshape(2,360,9000)
    lengths=np.linalg.norm(R,axis=2)
    np.testing.assert_allclose(lengths,np.roll(lengths,180,axis=1),rtol=1e-12,atol=1e-9)
    stem='si_mt_population_vector_length_by_heading_unnormalized_elevations_0_45_centered_camera'
    original=Figure.savefig;oldout=p.OUT;p.OUT=FIG;done=False
    def capture(fig,*args,**kwargs):
        nonlocal done
        if done:return
        done=True;Figure.savefig=original
        try:save(fig,stem)
        finally:Figure.savefig=capture
    Figure.savefig=capture
    try:p.make_figure(az,lengths,False,stem,'MT Population')
    finally:Figure.savefig=original;p.OUT=oldout
    np.savez_compressed(CACHE/(stem+'_source_data.npz'),azimuth_deg=az,elevation_deg=[0,45],unnormalized_vector_length=lengths,
        flow_fields=fields,flow_units='local retinal tangent degrees/s')


def rotation():
    import rotation_axis_manifold_and_model_preferences as r
    cam=prep.c.CalibratedCamera('pinhole90')
    r.OUT=CACHE
    def flow(axis,omega_deg_s=20.):return cam(90,0,m=0,w=np.asarray(axis)*np.deg2rad(omega_deg_s))
    r.rotation_flow_from_axis=flow
    def mt(axes,norm_mode='l2_global'):
        X=prep.c.calibration.mt_batch(np.array([flow(a) for a in axes])).reshape(len(axes),9000)
        if norm_mode=='l2_global':X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-12
        return X
    r.rotation_mt_matrix=mt
    oldring=r.plot_ring_mds
    def ring(ax,*a,**kw):
        oldring(ax,*a,**kw)
        ax.set_xlim(np.asarray(ax.get_xlim())*1.14);ax.set_ylim(np.asarray(ax.get_ylim())*1.14)
    r.plot_ring_mds=ring
    specs=[]
    for label,key,color in b.SPECS:
        W=np.vstack([np.load(p)['W'] for p in sorted((prep.MODELS/key).glob('nmf_run_[0-9][0-9].npz'))])
        path=CACHE/(key+'_rotation_basis.npy');np.save(path,W);specs.append((names.replace(label),path,color))
    r.MODEL_SPECS=specs
    # The older generator wrongly used normalized MT for its unnormalized readout.
    # Recompute each model's preferred axes from its own matched normalization.
    oldpref=r.vector_sum_preferences
    counter=0
    def preferences(R,axes):
        nonlocal counter
        if specs[counter][0]=='uniform-unnormalized':R=mt(axes,'none')@np.load(specs[counter][1]).T
        counter+=1
        return oldpref(R,axes)
    r.vector_sum_preferences=preferences
    oldsave=r.save_all
    def formatted(fig,base):
        b.large.double_text(fig);fig.set_size_inches(29,17)
        for ax in fig.axes:
            legend=ax.get_legend()
            if legend:legend.set_bbox_to_anchor((.5,-.28))
        save(fig,base.name)
    r.save_all=formatted
    try:r.main()
    finally:r.save_all=oldsave;r.vector_sum_preferences=oldpref
    aa,ee,axes=r.make_26_axis_grid();rawmt=mt(axes,'none');normmt=mt(axes)
    arrays=dict(rotation_axis_azimuth_deg=aa,rotation_axis_elevation_deg=ee,rotation_axis_vectors=axes,
                unnormalized_MT=rawmt,normalized_MT=normmt,flow_fields=np.array([flow(a) for a in axes]))
    for label,path,_ in specs:
        key=next(key for old,key,_ in b.SPECS if names.replace(old)==label)
        arrays[key+'_responses']=(rawmt if key=='UnnormUniformFlow' else normmt)@np.load(path).T
    np.savez_compressed(CACHE/'rotation_matched_projection_source.npz',**arrays)


def ica_figures():
    assert (OUT/'ICA_COMPLETE.json').exists()
    for method in ['ica_relu','ica_signed']:
        b.collect(method)
        for record in b.REGISTRY[method].values():
            record['fisher']['tuning_smooth_sigma_deg']=np.array(TUNING_SIGMA)
            record['frame']['PD_az_plot_deg']=record['frame'].native26_PD_azimuth
            record['frame']['PD_el_plot_deg']=record['frame'].native26_PD_elevation
        b.model_figure(method)


def movie():
    import plot_speed_matched_movie_full_results as p
    oldsave=p.base.savefig
    oldsummary=p.summary_figure
    def summary(directory,data,means,configuration,**kw):
        for key,d in data.items():
            d['fisher']=b.fisher_maps_from_matrix(d['response'],p.base.plotting.AZ,p.base.plotting.EL,**b.KW)['F_azimuth']
            native=np.array([i for i,(a,e) in enumerate(p.base.plotting.STIM)
                if (abs(e)==90 and a==0) or (abs(e)!=90 and a%45==0)])
            R=d['response'][native];G=p.base.plotting.STIM[native]
            T=prep.c.base.headings(G[:,0],G[:,1]);v=np.einsum('sn,sd->nd',R,T);v/=np.linalg.norm(v,axis=1,keepdims=True)
            d['frame']['PD_az_plot_deg']=np.degrees(np.arctan2(v[:,1],v[:,0]))%360
            d['frame']['PD_el_plot_deg']=np.degrees(np.arcsin(np.clip(v[:,2],-1,1)))
            np.savez_compressed(CACHE/f'movie_{key}_analysis_sigma{fi_tag()}.npz',response=d['response'],fisher=d['fisher'],rdms=d['rdms'],
                preferred_azimuth_deg=d['frame'].PD_az_plot_deg.to_numpy(),preferred_elevation_deg=d['frame'].PD_el_plot_deg.to_numpy(),
                smoothing_sigma_deg=TUNING_SIGMA)
        return oldsummary(directory,data,means,configuration,**kw)
    p.summary_figure=summary
    p.base.savefig=lambda fig,directory,stem:save(fig,stem)
    try:p.main(prep.MOVIE,larger_text=True,text_scale=1.69)
    finally:p.base.savefig=oldsave;p.summary_figure=oldsummary


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['main','ica','movie'],default='main');args=p.parse_args()
    setup()
    if args.stage=='main':
        figures45();stats_figure();toy_figure();flow_mds();mt_length();rotation()
        (OUT/'MAIN_FIGURES_COMPLETE.json').write_text(json.dumps(dict(figures=MANIFEST)))
    elif args.stage=='ica':ica_figures()
    else:movie()
    (OUT/f'{args.stage.upper()}_EXPORT_COMPLETE.json').write_text(json.dumps(dict(figures=MANIFEST)))


if __name__=='__main__':
    with threadpool_limits(2):main()
