"""Promote matched MT16 native26 vector-sum preferences to the paper figure set.

Uses complete14-run populations only. Exports Figure4 immediately; other model
figures wait for the background fits. All panels use the same retrained models.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-mt16-paper')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
from pathlib import Path
import argparse,json,time,shutil
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,squareform
from threadpoolctl import threadpool_limits
import retrain_MT16_direction_bank_20261126 as bank
import build_focused_logspeed_paper_figures_20261126 as focused

ROOT=bank.ROOT
SOURCE=bank.SOURCE
OUT=ROOT/'paper_figures_MT16_native26_4mps_bottom33_pinhole90_20261126'
MODELS=bank.OUT/'models'
r=focused.r
b=r.b
# Optional study-specific transform(raw_MT,model_key); default preserves the
# original per-stimulus featureL2 pipeline. Used by normalization controls.
ROTATION_MT_TRANSFORM=None


def write_status(state,**kw):
    bank.atomic_json(OUT/'STATUS.json',dict(state=state,**kw))
    print(state,kw,flush=True)


def prepare():
    for p in [OUT,OUT/'figures',OUT/'source_data',OUT/'tables',OUT/'review']:
        p.mkdir(parents=True,exist_ok=True)
    for name in ['models','pinhole90']:
        link=OUT/name
        if not link.exists():link.symlink_to(MODELS.resolve(),target_is_directory=True)
    # Two shared evaluation arrays suffice: identical heading probes for all
    # model variants, with either raw MT or per-stimulus population L2.
    rawpath=OUT/'source_data/evaluation_raw_MT16.npz'
    normpath=OUT/'source_data/evaluation_L2_MT16.npz'
    if not (rawpath.exists() and normpath.exists()):
        with np.load(SOURCE/'models/UnnormUniformFlow/evaluation.npz') as z:
            grids={k:z[k] for k in ['native_headings','dense_headings','az_vals','el_vals']}
        camera=bank.probe.c.CalibratedCamera('pinhole90')
        nf=np.array([camera(a,e,4.,(0,0,0)) for a,e in grids['native_headings']])
        df=np.array([camera(a,e,4.,(0,0,0)) for a,e in grids['dense_headings']])
        N=bank.mt_batch(nf);D=bank.mt_batch(df)
        for path,norm in [(rawpath,False),(normpath,True)]:
            if path.exists():continue
            np.savez_compressed(path,**grids,native_flow=nf,dense_flow=df,
                native_mt=N/(np.linalg.norm(N,axis=1,keepdims=True)+1e-12) if norm else N,
                dense_mt=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-12) if norm else D,
                flow_units=np.array('local retinal tangent degrees/second'))
    for key,_ in bank.SPECS:
        link=MODELS/key/'evaluation.npz'
        target=rawpath if key=='UnnormUniformFlow' else normpath
        if not link.exists():link.symlink_to(target.resolve())
    bank.atomic_json(OUT/'MODEL_PROVENANCE.json',dict(MT_shape=[15,15,16,5],n_features=18000,
        training_models=str(MODELS),test_translation_m_s=4.,test_rotation_rad_s=[0,0,0],
        preferred_direction='3D activity-weighted vector sum; native26 equal sample weights; one unique response per pole',
        preference_grid='8azimuths at elevations-45,0,+45 plus2unique poles',
        dense_grid_PD_not_substituted=True,all_model_panels='matched retrained16-direction populations',
        training_samples=6000,runs=14,units_per_run=64,macaque_prior='bottom33%speed azimuthKDEsigma10deg; uniform solid-angle elevation',
        training_translation_m_s='loguniform0.125..8',FI_tuning_smoothing_sigma_deg=7.5,
        camera='same calibrated90degree pinhole',old_paper_folder=str(SOURCE)))


def setup_globals():
    focused.OUT=OUT;focused.MODELS=MODELS;focused.SOURCE=SOURCE
    focused.prepare=prepare
    focused.setup()
    persist_preference_frames('nmf')


def persist_preference_frames(algorithm):
    validations=[]
    for key,record in b.REGISTRY[algorithm].items():
        frame=record['frame']
        # Authoritative primary PD is Eq7 on native26, at4m/s.
        frame['PD_az_plot_deg']=frame.native26_PD_azimuth
        frame['PD_el_plot_deg']=frame.native26_PD_elevation
        frame.to_csv(r.CACHE/algorithm/(key+'_preference_width_units.csv'),index=False)
        T=bank.probe.c.base.headings(record['grid'][:,0],record['grid'][:,1])
        V=np.einsum('su,sd->ud',record['Rn'],T,optimize=False)
        V/=np.linalg.norm(V,axis=1,keepdims=True)
        plotted=bank.probe.c.base.headings(frame.PD_az_plot_deg.to_numpy(),frame.PD_el_plot_deg.to_numpy())
        error=bank.probe.angle(V,plotted)
        assert np.nanmax(error)<.001,(algorithm,key,np.nanmax(error))
        validations.append(dict(algorithm=algorithm,model=key,n_units=len(frame),
            max_native26_vector_sum_angle_error_deg=float(np.nanmax(error))))
    path=OUT/'tables'/(algorithm+'_preferred_direction_validation.csv')
    pd.DataFrame(validations).to_csv(path,index=False)


def input_caches():
    with np.load(MODELS/'NormUniformFlow/evaluation.npz') as z:
        az=z['az_vals'];el=z['el_vals'];flow=z['dense_flow'].reshape(120,-1);mt=z['dense_mt']
    for name,X in [('Optic_flow',flow),('MT',mt)]:
        np.savez_compressed(r.CACHE/f'flow_mt_fullspace_rdm_fisher_no_mds__{name}.npz',
            X=X,az_vals=az,el_vals=el,RDM=squareform(pdist(X,'cosine')),
            **b.fisher_maps_from_matrix(X,az,el,**b.KW))


def early_figure4():
    prepare()
    r.OUT=OUT;r.FIG=OUT/'figures';r.CACHE=OUT/'source_data';r.TABLE=OUT/'tables';r.REVIEW=OUT/'review'
    r.TUNING_SIGMA=7.5;r.prep.OUT=OUT;r.prep.MODELS=MODELS
    r.names.install();b.rw.setup_style();b.KW['tuning_smooth_sigma_deg']=7.5
    b.OUT=MODELS;b.FIG=r.FIG;b.CACHE=r.CACHE;b.TABLE=r.TABLE;b.REVIEW=r.REVIEW;b.save=r.save
    specs=b.SPECS
    b.SPECS=[s for s in specs if s[1]=='NormUniformFlow']
    try:b.collect('nmf')
    finally:b.SPECS=specs
    persist_preference_frames('nmf');b.install_loaders();input_caches()
    old=b.large.export;b.large.export=lambda fig,stem:r.save(fig,stem+'2')
    try:b.figure4()
    finally:b.large.export=old
    bank.atomic_json(OUT/'FIGURE4_COMPLETE.json',dict(model='NormUniformFlow',MT_directions=16,
        preference='native26 Eq7 vector sum at4m/s',n_units=896))


def mt_length():
    import mt_population_vector_length_unnormalized_elevations as plot
    az=np.arange(360.)
    camera=bank.probe.c.CalibratedCamera('pinhole90')
    F=np.array([[camera(a,e,4.,(0,0,0)) for a in az] for e in [0,45]])
    lengths=np.linalg.norm(bank.mt_batch(F.reshape(-1,15,15,2)).reshape(2,360,18000),axis=2)
    plot.OUT=r.FIG
    from matplotlib.figure import Figure
    original=Figure.savefig;done=False
    def capture(fig,*args,**kwargs):
        nonlocal done
        if done:return
        done=True;Figure.savefig=original
        try:r.save(fig,focused.STEMS[9])
        finally:Figure.savefig=capture
    Figure.savefig=capture
    try:plot.make_figure(az,lengths,False,focused.STEMS[9],'MT Population')
    finally:Figure.savefig=original
    np.savez_compressed(r.CACHE/(focused.STEMS[9]+'_source_data.npz'),azimuth_deg=az,elevation_deg=[0,45],
        unnormalized_vector_length=lengths,flow_fields=F,MT_shape=[15,15,16,5])


def rotation():
    # Same established figure generator; direct MT16 projections in RAM avoid
    # duplicating approximately0.5GBof concatenated bases on disk.
    import rotation_axis_manifold_and_model_preferences as rot
    camera=bank.probe.c.CalibratedCamera('pinhole90')
    rot.OUT=r.CACHE
    def flow(axis,omega_deg_s=20.):
        return camera(90,0,m=0,w=np.asarray(axis)*np.deg2rad(omega_deg_s))
    def mt(axes,norm_mode='l2_global'):
        X=bank.mt_batch(np.array([flow(a) for a in axes]))
        if norm_mode=='l2_global':X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-12
        return X
    rot.rotation_flow_from_axis=flow;rot.rotation_mt_matrix=mt
    specs=[];virtual={};responses={}
    for label,key,color in b.SPECS:
        W=np.vstack([np.load(path)['W'].astype(float) for path in sorted((MODELS/key).glob('nmf_run_[0-9][0-9].npz'))])
        path=r.CACHE/(key+'_rotation_basis.npy');virtual[str(path)]=W
        specs.append((r.names.replace(label),path,color))
    rot.MODEL_SPECS=specs
    original_load=np.load
    def load(path,*args,**kw):
        if isinstance(path,(str,os.PathLike)) and str(path) in virtual:return virtual[str(path)]
        return original_load(path,*args,**kw)
    oldpref=rot.vector_sum_preferences;counter=0
    def prefs(R,axes):
        nonlocal counter
        if ROTATION_MT_TRANSFORM is not None:
            key=b.SPECS[counter][1]
            R=ROTATION_MT_TRANSFORM(mt(axes,'none'),key)@virtual[str(specs[counter][1])].T
        elif specs[counter][0]=='uniform-unnormalized':R=mt(axes,'none')@virtual[str(specs[counter][1])].T
        counter+=1
        return oldpref(R,axes)
    oldsave=rot.save_all
    def save(fig,path):
        b.large.double_text(fig);fig.set_size_inches(29,17)
        for ax in fig.axes:
            legend=ax.get_legend()
            if legend:legend.set_bbox_to_anchor((.5,-.28))
            if 'rotation preferences' in ax.get_title().lower():
                for collection in ax.collections:
                    if hasattr(collection,'get_sizes') and collection.get_sizes().size:
                        collection.set_sizes(np.full_like(collection.get_sizes(),72.))
                        collection.set_alpha(.48)
                if legend:
                    handles=legend.legend_handles if hasattr(legend,'legend_handles') else legend.legendHandles
                    for handle in handles:
                        if hasattr(handle,'set_sizes'):handle.set_sizes([100.]);handle.set_alpha(1.)
        r.save(fig,path.name)
    rot.vector_sum_preferences=prefs;rot.save_all=save;np.load=load
    try:rot.main()
    finally:rot.vector_sum_preferences=oldpref;rot.save_all=oldsave;np.load=original_load
    # Keep model-file references in place of repeated basis matrices.
    bank.atomic_json(r.CACHE/'rotation_basis_references.json',{
        key:[str(path.resolve()) for path in sorted((MODELS/key).glob('nmf_run_[0-9][0-9].npz'))]
        for _,key,_ in b.SPECS})


def render_nmf():
    setup_globals()
    r.figures45();persist_preference_frames('nmf')
    focused.fi_figure();r.toy_figure();rotation()
    for stem in [focused.STEMS[4],focused.STEMS[8]]:focused.copy_unchanged(stem)
    mt_length()
    bank.atomic_json(OUT/'NMF_FIGURES_COMPLETE.json',dict(primary_figures=8,MT_directions=16))


def render_ica():
    bank.atomic_json(OUT/'ICA_COMPLETE.json',dict(fits=56,MT_directions=16))
    setup_globals()
    for method in ['ica_relu','ica_signed']:
        b.collect(method);persist_preference_frames(method);b.model_figure(method)
    bank.atomic_json(OUT/'ICA_FIGURES_COMPLETE.json',dict(MT_directions=16,readouts=['signed','positive-part mixing basis']))


def ready(alg):
    return all(len(list((MODELS/key).glob(alg+'_run_[0-9][0-9].npz')))==14 for key,_ in bank.SPECS)


def finish():
    records=[]
    for stem in focused.STEMS:
        for ext in ['pdf','svg','png']:assert (OUT/'figures'/(stem+'.'+ext)).is_file(),(stem,ext)
        records.append(dict(figure=stem,MT_directions=16 if stem not in [focused.STEMS[4],focused.STEMS[8]] else 'independent/unchanged',
            model_test_speed_m_s=4,preferred_method='native26 vector sum'))
    pd.DataFrame(records).to_csv(OUT/'FIGURE_MANIFEST.csv',index=False)
    (OUT/'METHODS_AND_CHANGES.txt').write_text(
        'MAIN FIGURES WITH16MT MOTION DIRECTIONS\n\n'
        'MT15x15spatial positions x16directions x5speeds=18000features.\n'
        'Preferred headings: activity-weighted3Dvector sum on native26unique headings,\n'
        'not the dense-area-weighted diagnostic. Translation4m/s,rotation0.\n'
        '14runs x64units=896units in every plotted model population; all freshly trained\n'
        'for the16-direction frontend. Original camera,depths,6000training samples,\n'
        'loguniform translation0.125..8m/s,bottom33%macaque azimuth KDEsigma10deg,\n'
        'matched uniform-solid-angle elevations,and hyperparameters are retained.\n'
        'Widths,FIandRDMs in each model figure use the SAME new trained populations.\n'
        'FI tuning smoothing remains7.5deg. Native26PD is saved explicitly in CSVs.\n'
        'The independent movie model and optic-flow-only MDS are unchanged.\n'
        'Rotation and MT vector-length plots are regenerated using16-direction MT.\n'
        'Neural references and cached toy latent-manifold rows remain unchanged.\n'
        'Original8-direction paper figures retained in the prior folder.\n')
    bank.atomic_json(OUT/'COMPLETE.json',dict(primary_figures=10,MT_directions=16,
        preferred_heading='native26 Eq7 vector sum',test_translation_m_s=4))
    write_status('complete')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
    prepare()
    if not (OUT/'FIGURE4_COMPLETE.json').exists():
        write_status('exporting Figure4 from completed uniform-normalized ensemble')
        early_figure4()
    while True:
        if ready('nmf') and not (OUT/'NMF_FIGURES_COMPLETE.json').exists():
            write_status('exporting main NMF figures');render_nmf()
        if ready('nmf') and ready('ica') and not (OUT/'ICA_FIGURES_COMPLETE.json').exists():
            write_status('exporting ICA figures');render_ica()
        if (OUT/'NMF_FIGURES_COMPLETE.json').exists() and (OUT/'ICA_FIGURES_COMPLETE.json').exists():
            finish();return
        if (bank.OUT/'ERROR.json').exists():
            raise RuntimeError('Retraining reported an error; see '+str(bank.OUT/'ERROR.json'))
        write_status('waiting for remaining complete14-run populations',training=bank.counts())
        if not args.wait:return
        time.sleep(30)


if __name__=='__main__':
    with threadpool_limits(1):
        try:main()
        except Exception as error:
            if OUT.exists():write_status('error',error_type=type(error).__name__,message=str(error))
            raise
