"""Requested paper set only: calibrated90pinhole,bottom33azimuthPDF,log-speed NMF/ICA."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-focused-paper')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import argparse,json,time,warnings,shutil,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import linalg
from sklearn.decomposition import FastICA
from threadpoolctl import threadpool_limits
import render_publication_bottom33_20261126 as r
import train_MT_log_speed_coverage_control_20261126 as logstudy

ROOT=logstudy.OLD.parent
OUT=ROOT/'paper_figures_logspeed_bottom33_pinhole90_20261126';MODELS=OUT/'models'
SOURCE=ROOT/'publication_calibrated_mt_bottom33_azimuth_pdf10_fi7p5_20261126'
LOG=logstudy.OUT
MAPPING={'NormUniformFlow':('uniform','features_l2',0),'UnnormUniformFlow':('uniform','none',1),
         'MacaqueFlow':('macaque','features_l2',2)}
STEMS=['toy_model_nnmf_1d_and_2d_ellipsoid_compact_manifold_with_geometry_allocation',
 'figure5_tuning_space_models_with_uniform_l2_cosine_nozscore_rdm_colorbars_preferred_2d_scatter',
 'figure7_fi_forward_backward_1d485_0_elevation','figure4_flow_mt_mst_geometry_overview_0_elevation2',
 'optic_flow_full_sphere_interpolated_euclidean_mds3d_20261019_reference_wireframe_matched_view_compact_elev20_rings_only',
 'figure5_beyeler_ica_relu_scaled3_tuning_space_models','figure5_beyeler_ica_signed_scaled3_tuning_space_models',
 'rotation_axis_manifold_and_model_preference_comparison',
 'image_sequence_v1_mt_speed_matched_centered_retrained_full_figure_text169_helvetica',
 'si_mt_population_vector_length_by_heading_unnormalized_elevations_0_45_centered_camera']

def link(source,target):
    if not target.exists():target.symlink_to(source.resolve(),target_is_directory=source.is_dir())

def prepare():
    assert (LOG/'COMPLETE.json').exists()
    for p in [OUT,MODELS,OUT/'figures',OUT/'diagnostics',OUT/'source_data',OUT/'tables',OUT/'review']:p.mkdir(exist_ok=True)
    for key,(prior,scheme,index) in MAPPING.items():
        folder=MODELS/key;folder.mkdir(exist_ok=True)
        source=LOG/'04_matched_prior_normalization'/prior
        link(source/'source_data/training_headings.npy',folder/'training_headings.npy')
        # The evaluation camera/MT are deterministic and unchanged by training distribution.
        link(SOURCE/'models'/key/'evaluation.npz',folder/'evaluation.npz')
        for file in (source/'models'/scheme).glob('nmf_run_[0-9][0-9].npz'):link(file,folder/file.name)
        with np.load(folder/'evaluation.npz') as z:D=z['dense_mt']
        for file in folder.glob('nmf_run_[0-9][0-9].npz'):
            with np.load(file) as z:np.testing.assert_allclose(np.einsum('sd,ud->su',D,z['W'],optimize=True),z['dense_response'],rtol=1e-10,atol=1e-9)
    link(SOURCE/'models/NoiseFlow',MODELS/'NoiseFlow')
    link(MODELS,OUT/'pinhole90')
    link(SOURCE/'image_sequence_models',OUT/'image_sequence_models')
    np.testing.assert_array_equal(np.load(MODELS/'MacaqueFlow/training_headings.npy')[:,:2],
        np.load(LOG/'04_matched_prior_normalization/macaque/source_data/training_headings.npy')[:,:2])
    prior=ROOT/'publication_old_mt_bottom33_azimuth_pdf10_fi7p5_20261126'
    for name in ['azimuth_prior_source.npz','azimuth_prior_pdf.csv','PRIOR_VALIDATION.json']:
        link(prior/name,OUT/'source_data'/name)
    (OUT/'MODEL_PROVENANCE.json').write_text(json.dumps(dict(camera='calibrated90degree pinhole',
        translation_training='loguniform0.125–8m/s',heading_prior='bottom33%speed macaque azimuth wrapped Gaussian KDE,sigma10deg',
        macaque_observations=2096,speed_cutoff_m_s=.5167102206132265,elevation='uniform solid angle; matched across priors',
        runs=14,components=64,n_training=6000,FI_tuning_sigma_deg=7.5,
        NMF='complete matched log-speed ensembles',ICA='fresh matched log-speed fits for three flow variants',
        Noise='same Gaussian training distribution; translation speed is not defined for this control; verified calibrated reference reused',
        movie='independent movie-based V1/MT control,latest bottom33azimuthPDF; existing movie-training protocol retained,not log-speed retrained',
        toy='cached toy top rows retained; empirical geometry/allocation row updated from current flow and macaque model'),indent=2))

def setup():
    r.prep.OUT=OUT;r.prep.MODELS=MODELS;r.prep.prepare=prepare
    r.OUT=OUT;r.FIG=OUT/'figures';r.CACHE=OUT/'source_data';r.TABLE=OUT/'tables';r.REVIEW=OUT/'review';r.TUNING_SIGMA=7.5
    r.setup()
    import update_toy_bottom_row_calibrated_models_20261125 as toy
    toy.MASTER=OUT

def copy_unchanged(stem):
    for ext in ['pdf','svg','png']:shutil.copy2(SOURCE/'figures'/(stem+'.'+ext),OUT/'figures'/(stem+'.'+ext))
    for file in (SOURCE/'source_data').glob(stem+'*'):
        if file.is_file():link(file,OUT/'source_data'/file.name)
    if stem not in r.MANIFEST:r.MANIFEST.append(stem)

def fi_figure():
    import figure7_fi_forward_backward_1d485 as f
    from real_mstd_fi_forward_backward_stats import fisher_unit_contributions
    source=r.b.PUB/'mstd_1d_azimuth_vision_only_pd_width_fi_interpolated_poisson_cardinal_only_geometry.npz'
    with np.load(source) as z:az=z['dense_az'];R=z['interpolated_rates']
    assert R.shape==(24,485)
    kw=dict(r.b.KW);kw['noise_model']='poisson'
    F=r.b.fisher_maps_from_matrix(R,az,np.array([0.]),**kw)['F_azimuth'][0]
    U=fisher_unit_contributions(R,az,np.array([0.]),**kw)['F_azimuth'][0]
    fw=r.b.rw.circular_distance_deg(az,90)<=45;bw=r.b.rw.circular_distance_deg(az,270)<=45
    delta=U[fw].mean(axis=0)-U[bw].mean(axis=0)
    stats=r.b.signflip_and_bootstrap_batched(delta,100000,20260924)
    stats.update(population='MSTd population',n_units=485,noise_model='poisson',smoothing_sigma_deg=7.5)
    panels=[(az,F/F.max(),stats)]
    original=f.PUB;f.PUB=r.CACHE
    try:
        panels.extend([f.model_panel('Macaque','Macaque-statistics model',20261125,100000),
                       f.model_panel('Uniform-L2','uniform-normalized model',20261126,100000)])
    finally:f.PUB=original
    fig,axes=plt.subplots(1,3,figsize=(28,7));fig.subplots_adjust(left=.08,right=.98,bottom=.18,top=.8,wspace=.4)
    rows=[];curves=[]
    for i,(ax,(a,y,s)) in enumerate(zip(axes,panels)):
        f.plot_curve_panel(ax,a,y,s['population'],chr(97+i),s['signflip_p_one_sided_forward_gt_backward'],ylabel='Normalized FI' if i==0 else '')
        ax.set_ylim(0,1.25);ax.title.set_size(31);ax.xaxis.label.set_size(29);ax.yaxis.label.set_size(29);ax.tick_params(labelsize=26)
        for t in ax.texts:
            if len(t.get_text())==1:t.set_fontsize(36);t.set_position((-.18,1.25));t.set_va('bottom')
            elif t.get_text().startswith('p'):t.set_fontsize(25)
        rows.append(s);curves.extend(dict(population=s['population'],azimuth_deg=x,normalized_FI=v) for x,v in zip(a,y))
    pd.DataFrame(rows).to_csv(r.TABLE/(STEMS[2]+'_statistics.csv'),index=False)
    pd.DataFrame(curves).to_csv(r.CACHE/(STEMS[2]+'_curves.csv'),index=False)
    np.savez_compressed(r.CACHE/'MSTd485_FI_source.npz',rates=R,azimuth_deg=az,raw_FI=F,per_neuron_FI=U)
    r.save(fig,STEMS[2])

def rotation_without_duplicate_bases():
    # The established generator consumes stacked bases through numpy I/O. Keep
    # these four temporary arrays in RAM instead of duplicating256MB on disk.
    original_save=np.save;original_load=np.load;virtual={}
    def save(file,array,*a,**kw):
        if isinstance(file,(str,os.PathLike)) and str(file).endswith('_rotation_basis.npy'):
            virtual[str(file)]=array;return
        return original_save(file,array,*a,**kw)
    def load(file,*a,**kw):
        if isinstance(file,(str,os.PathLike)) and str(file) in virtual:return virtual[str(file)]
        return original_load(file,*a,**kw)
    np.save=save;np.load=load
    try:r.rotation()
    finally:np.save=original_save;np.load=original_load
    (r.CACHE/'rotation_basis_references.json').write_text(json.dumps({key:[str(p.resolve()) for p in sorted((MODELS/key).glob('nmf_run_[0-9][0-9].npz'))] for _,key,_ in r.b.SPECS},indent=2))

def main_figures():
    setup();r.figures45();fi_figure();r.toy_figure();rotation_without_duplicate_bases()
    for stem in [STEMS[4],STEMS[8],STEMS[9]]:copy_unchanged(stem)
    diagnostic_figures()
    (OUT/'NMF_FIGURES_COMPLETE.json').write_text(json.dumps(dict(primary_figures=8,ICA_pending=True)))

def train_X(key):
    prior,scheme,index=MAPPING[key]
    with np.load(LOG/'04_matched_prior_normalization'/prior/'source_data/training_normalization_parameters.npz') as z:stats={k:z[k] for k in z.files}
    meta=np.load(MODELS/key/'training_headings.npy');camera=r.prep.c.CalibratedCamera('pinhole90');X=np.empty((6000,9000))
    for start in range(0,6000,100):
        F=np.array([camera(a,e,m,w) for a,e,m,*w in meta[start:start+100]])
        X[start:start+len(F)]=r.prep.c.calibration.mt_batch(F).reshape(len(F),9000)
    if scheme=='features_l2':X/=np.linalg.norm(X,axis=1,keepdims=True)+1e-12
    return X

def train_ICA():
    prepare()
    for key in ['NormUniformFlow','UnnormUniformFlow','MacaqueFlow']:
        folder=MODELS/key;path=folder/'ica_whitening.npz'
        if not path.exists():
            (OUT/'STATUS.json').write_text(json.dumps(dict(state='ICA whitening',model=key)))
            start=time.monotonic();X=train_X(key);mean=X.mean(axis=0);XT=np.array((X-mean).T,order='F');del X
            U,S,Vt=linalg.svd(XT,full_matrices=False,check_finite=False);U*=np.sign(U[0]);K=(U/S).T[:64].copy();del U,S,Vt
            X1=np.einsum('kd,dn->kn',K,XT,optimize=True)*np.sqrt(6000);del XT
            np.testing.assert_allclose(np.einsum('kn,jn->kj',X1,X1,optimize=False)/6000,np.eye(64),atol=1e-7)
            np.savez_compressed(path,K=K,mean=mean,X1=X1,n_samples=6000,seconds=time.monotonic()-start)
            print('WHITENED',key,time.monotonic()-start,flush=True)
        with np.load(path) as z:K=z['K'];mean=z['mean'];X1=z['X1']
        with np.load(folder/'evaluation.npz') as z:N=z['native_mt'];D=z['dense_mt']
        for run in range(14):
            target=folder/f'ica_run_{run+1:02d}.npz'
            if target.exists():continue
            seed=1729+1000*MAPPING[key][2]+10000*run+37;start=time.monotonic()
            model=FastICA(n_components=None,whiten=False,random_state=seed,max_iter=800,tol=1e-4)
            with warnings.catch_warnings(record=True) as caught:warnings.simplefilter('always');model.fit(X1.T)
            rotation=model.components_;sources=np.einsum('ij,jn->ni',rotation,X1,optimize=True)/np.sqrt(6000)
            std=sources.std(axis=0);components=np.einsum('ij,jd->id',rotation/std[:,None],K,optimize=True)
            basis=linalg.pinv(components,check_finite=False).T;positive=np.maximum(basis,0)
            sn=np.einsum('sd,ud->su',N,basis,optimize=True);sd=np.einsum('sd,ud->su',D,basis,optimize=True)
            rn=np.einsum('sd,ud->su',N,positive,optimize=True);rd=np.einsum('sd,ud->su',D,positive,optimize=True)
            assert all(np.isfinite(a).all() for a in [basis,sn,sd,rn,rd])
            info=dict(run=run+1,seed=seed,iterations=int(model.n_iter_),seconds=time.monotonic()-start,
                warnings=sorted(set(str(w.message) for w in caught)),whitening='exact full SVD; same scaled3 method',
                training_speed_distribution='loguniform0.125–8m/s',components_reconstruction='(rotation/std[:,None])@whitening.K')
            temp=target.with_suffix('.temporary.npz')
            # Components are exactly reconstructible; avoid a second9000x64array per run.
            np.savez_compressed(temp,signed_basis=basis,ica_rotation=rotation,source_std=std,
                signed_native_response=sn,signed_dense_response=sd,relu_native_response=rn,relu_dense_response=rd,metadata=np.array(json.dumps(info)))
            temp.replace(target);print('ICA',key,run+1,flush=True)
            (OUT/'STATUS.json').write_text(json.dumps(dict(state='ICA fits',model=key,run=run+1)))
    (OUT/'ICA_COMPLETE.json').write_text(json.dumps(dict(new_runs=42,reused_Noise_runs=14,algorithms=['signed mixing','positive-part mixing'])))

def diagnostic_figures():
    base=ROOT/'model_geometry_diagnostics_combined_20261126'
    for stem,source in [('mt_calibration_and_training_speed_coverage',base/'06_summary_for_Xuexin/figures/mt_calibration/with_training_speed_coverage/mt_calibration_and_centroid_distances_relative'),
                        ('normalization_methods_matched_prior_control',base/'07_training_speed_0p5_8_mps/05_prior_normalization_depth_speed_interactions/figures/matched_prior_normalization_baseline_comparison_14runs')]:
        for ext in ['pdf','svg','png']:shutil.copy2(source.with_suffix('.'+ext),OUT/'diagnostics'/(stem+'.'+ext))
    fig,axes=plt.subplots(2,2,figsize=(19,12),layout='constrained')
    for row,prior in enumerate(['uniform','macaque']):
        for kind,color,label,offset in [('narrow','#666666','Training: linear3–6m/s',-.18),('log','#d95f02','Training: log-uniform0.125–8m/s',.18)]:
            source=(base/'07_training_speed_0p5_8_mps/04_matched_prior_normalization'/prior/'source_data/MT_utilization_narrow.npz') if kind=='narrow' else (LOG/'04_matched_prior_normalization'/prior/'source_data/MT_utilization_log_speed.npz')
            with np.load(source) as z:
                edges=z['speed_histogram_edges'];counts=z['speed_histogram_counts'];centers=np.sqrt(edges[:-1]*edges[1:])
                axes[row,0].plot(centers,counts/counts.sum(),color=color,lw=3,label=label)
                axes[row,1].bar(np.arange(5)+offset,z['speed_channel_power_fraction'],width=.34,color=color,label=label)
            link(source,OUT/'source_data'/f'MT_coverage_{prior}_{kind}.npz')
        axes[row,0].set(xscale='log',xlim=(.1,200),xlabel='Retinal speed (deg/s)',ylabel='Fraction per log-speed bin',title='Macaque-statistics' if prior=='macaque' else 'Uniform heading prior')
        axes[row,1].set(xticks=np.arange(5),xticklabels=[2,4,8,16,32],xlabel='MT preferred speed (deg/s)',ylabel='Fraction of squared MT activity',title='MT speed-channel recruitment')
    axes[0,0].legend(frameon=False,fontsize=12)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'diagnostics'/('MT_training_coverage_original_vs_logspeed.'+ext),dpi=150,bbox_inches='tight')
    plt.close(fig)

def finish():
    rows=[]
    for stem in STEMS:
        for ext in ['pdf','svg','png']:assert (OUT/'figures'/(stem+'.'+ext)).is_file(),stem
        rows.append(dict(figure=stem,status='complete',formats='PDF SVG PNG'))
    assert {p.stem for p in (OUT/'figures').glob('*.pdf')}==set(STEMS)
    pd.DataFrame(rows).to_csv(OUT/'FIGURE_MANIFEST.csv',index=False)
    (OUT/'METHODS_AND_CAPTIONS_NOTES.txt').write_text(
        'FOCUSED PAPER SET:10requested unique figures plus3selected diagnostics.\n'
        'Calibrated90degree pinhole,15x15rays; full9000dimMT; same2,4,8,16,32m axial-depth average.\n'
        'Three flow-trained NMF/ICAvariants use6000samples,log-uniform translation0.125–8m/s,14runs x64units.\n'
        'Macaque-statistics uses the BOTTOM33%behavioral-speed azimuth distribution(2096observations),wrapped GaussianKDEsigma10deg;\n'
        'both priors share uniform-solid-angle elevation and speed/rotation draws. Behavior speed selects the prior;\n'
        'it is distinct from simulated translation speed. Uniform-normalized and uniform-unnormalized differ only in MT L2.\n'
        'Noise Gaussian-field NMF/ICA controls are reused because their training distribution is unaffected by translation-speed sampling.\n'
        'ICA: exact full-SVD64whitening; FastICA whiten=False,max_iter800,tol1e-4; scaled3mixing projections.\n'
        'ICA-ReLU rectifies the MIXING BASIS,then projects MT; signed variant retains signed mixing weights.\n'
        'Convergence warnings are retained and iteration-limit populations are marked in the figures.\n'
        'Native26activity-weighted vector-sum preferences; circular FWHM and7.5degGaussian tuning smoothing for FI.\n'
        'Figure7uses485Gu2010vision-only neurons,cardinal-stimulus interpolation and independent-Poisson FI;\n'
        'model FI retains the original constant-variance metric,with named assumptions in source/statistics tables.\n'
        'Optic-flow MDS,MT vector length and independent movie-front-end figure are unchanged calibrated-camera outputs,\n'
        'copied from the latest bottom33azimuthPDFset. Movie readouts retain their own original movie-training protocol;\n'
        'they are NOT claimed to be retrained under the analytic log-speed distribution.\n'
        'Toy latent results remain cached; its empirical bottom row uses current flow geometry and new macaque NMFresponses.\n'
        'CosineRDMs are non-zscored distances(0identical),with shared0/45scales within models.\n'
        'Only uniform-normalized is used in Figure4. All instances of fore-aft are changed to forward/backward.\n'
        'Diagnostics: MT coverage for original vs primary log-speed training; calibration and raw/L2centroid changes;\n'
        '9normalization-method exploratory comparison trained with LINEAR0.5–8m/s,explicitly a separate control.\n'
        'Original figures and weights are untouched. Run folders are archived with hidden compatibility paths.\n')
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(primary_figures=10,diagnostic_figures=3,ICA_matched=True,macaque_bottom_percent=33),indent=2))
    (OUT/'STATUS.json').write_text(json.dumps(dict(state='complete')))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['all','main','ica'],default='all');args=parser.parse_args()
    with threadpool_limits(2):
        prepare()
        try:
            if args.stage in ['all','main']:
                (OUT/'STATUS.json').write_text(json.dumps(dict(state='rendering primary NMF figures')));main_figures()
            if args.stage in ['all','ica']:
                train_ICA();setup();r.ica_figures()
                for method in ['ica_relu','ica_signed']:
                    for label,key,color in r.b.SPECS:
                        count=sum(json.loads(str(np.load(p)['metadata']))['iterations']>=800 for p in (MODELS/key).glob('ica_run_[0-9][0-9].npz'))
                        if count:print('ICA ITERATION LIMIT',method,key,count,flush=True)
            if args.stage=='all':finish()
        except Exception as error:
            (OUT/'ERROR.json').write_text(json.dumps(dict(error_type=type(error).__name__,message=str(error))));raise

if __name__=='__main__':main()
