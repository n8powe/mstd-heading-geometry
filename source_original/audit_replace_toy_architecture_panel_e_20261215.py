"""Audit coefficient versus projection tuning and update architecture panel e.

All learned responses come from existing saved fits. No models are retrained.
The primary replacement uses all 64 units in the first retained high-aspect
ellipse run; this selection is fixed before measuring its widths.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-mt16-paper')
import hashlib,json,pickle,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from threadpoolctl import threadpool_limits
from export_three_model_figures_large_text_20261201 import arrays

ROOT=Path(__file__).resolve().parents[1]
PUB=ROOT/'final_figures_common_run_20260818/publication_quality_recent'
SOURCE=ROOT/'paper_figures_MT16_three_models_large_text_20261201/source_data/toy_model_architecture_pyvista.pickle'
OUT=ROOT/'paper_figures_MT16_layout_updates_20261203_v2'
AUDIT=OUT/'diagnostics/toy_model_panel_e_tuning_20261215'
STEM='toy_model_architecture_pyvista'


def unit_max(R):
    return R/(R.max(axis=0,keepdims=True)+1e-12)


def preferred_order(R,theta):
    # Same baseline-subtracted circular vector sum used in the toy analyses.
    z=np.einsum('a,au->u',np.exp(1j*np.deg2rad(theta)),R-R.min(axis=0,keepdims=True),optimize=False)
    pref=np.degrees(np.angle(z))%360
    return np.argsort(pref,kind='stable'),pref


def capture_unchanged(fig):
    class AxesOnly:pass
    proxy=AxesOnly();proxy.axes=fig.axes[:4]
    return arrays(proxy)


def save(fig,folder,stem):
    folder.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:fig.savefig(folder/(stem+'.'+ext),dpi=180,bbox_inches='tight',pad_inches=.3)
    fig.savefig(AUDIT/'review'/(stem+'.png'),dpi=65,bbox_inches='tight',pad_inches=.3)


def replace_panel(R,theta,stem,folder):
    with SOURCE.open('rb') as f:fig=pickle.load(f)
    FigureCanvasAgg(fig);unchanged=capture_unchanged(fig)
    order,pref=preferred_order(R,theta)
    image=fig.axes[4].images[0]
    image.set_data(unit_max(R)[:,order].T)
    image.set_extent([0,360,0,R.shape[1]]);image.set_clim(0,1)
    image.set_interpolation('nearest')
    fig.axes[4].set_ylim(0,R.shape[1])
    fig.axes[4].set_yticks(np.linspace(0,R.shape[1],5,dtype=int))
    image.colorbar.set_label('Activity / unit max',fontsize=image.colorbar.ax.xaxis.label.get_fontsize(),labelpad=12)
    assert capture_unchanged(fig)==unchanged
    np.testing.assert_allclose(image.get_array(),unit_max(R)[:,order].T)
    save(fig,folder,stem)
    if folder==OUT/'figures':
        with (OUT/'source_data'/(stem+'.pickle')).open('wb') as f:pickle.dump(fig,f,pickle.HIGHEST_PROTOCOL)
    plt.close(fig)
    return order,pref


def main():
    for p in [AUDIT,AUDIT/'figures',AUDIT/'review',AUDIT/'source_data',OUT/'figures',OUT/'source_data']:
        p.mkdir(parents=True,exist_ok=True)
    # Import the existing FWHM implementation without passing wrapper arguments
    # to legacy modules that parse command-line options during import.
    argv=sys.argv;sys.argv=sys.argv[:1]
    try:import simple_model_additional_diagnostics_20260917 as toy
    finally:sys.argv=argv
    architecture_path=PUB/'toy_model_architecture_pyvista.npz'
    high_path=PUB/'toy_model_1d_ellipse_high_aspect_14stable__nmf_fro.npz'
    regular_path=PUB/'toy_model_1d_ellipse_uniform_angle_14stable__nmf_fro.npz'
    with np.load(architecture_path) as z:legacy={k:z[k] for k in z.files}
    with np.load(high_path) as z:high={k:z[k] for k in z.files}
    with np.load(regular_path) as z:regular={k:z[k] for k in z.files}
    source_path=ROOT/str(high['source_cache'])
    with np.load(source_path) as z:
        a=float(z['ellipse_a']);b=float(z['ellipse_b']);original_pool=z['R_pool']
    theta=legacy['theta_deg'];coeff=legacy['responses']
    projected=np.einsum('ad,ud->au',legacy['embedded'],legacy['bases'],optimize=False)
    reconstructed=np.einsum('au,ud->ad',coeff,legacy['bases'],optimize=False)
    relative_error=float(np.linalg.norm(legacy['embedded']-reconstructed)/np.linalg.norm(legacy['embedded']))
    assert np.isfinite(projected).all()
    # Trace and verify the exact matrix displayed by the manuscript version.
    with SOURCE.open('rb') as f:fig=pickle.load(f)
    old_image=np.asarray(fig.axes[4].images[0].get_array())
    expected=unit_max(coeff[:,legacy['unit_order']]).T
    np.testing.assert_allclose(old_image,expected,rtol=1e-12,atol=1e-12)
    plt.close(fig)
    K=int(high['K']);runs=high['selected_run_indices_1based'].astype(int)
    expected_pool=np.hstack([original_pool[:,(r-1)*K:r*K] for r in runs])
    np.testing.assert_array_equal(expected_pool,high['R_pool'])
    selected=high['R_pool'][:,:K]
    assert K==64 and selected.shape==(360,64)
    groups=[('Original schematic: NMF coefficients',coeff),
            ('Original schematic: same-fit basis projections',projected),
            ('Regular ellipse: all retained projection units',regular['R_pool']),
            ('High-aspect ellipse: all retained projection units',high['R_pool']),
            ('High-aspect ellipse: first retained run',selected)]
    summaries=[];units=[];width_arrays={}
    for name,R in groups:
        pref,width=toy.compute_widths(R)
        good=np.isfinite(width);lo,hi=np.nanpercentile(width,[25,75])
        summaries.append(dict(response=name,n_units=R.shape[1],n_valid_widths=int(good.sum()),
            median_FWHM_deg=float(np.nanmedian(width)),q25_FWHM_deg=float(lo),q75_FWHM_deg=float(hi)))
        units.extend(dict(response=name,unit=i,preferred_for_width_deg=p,FWHM_deg=w) for i,(p,w) in enumerate(zip(pref,width)))
        width_arrays[name]=width
    summary=pd.DataFrame(summaries)
    summary.to_csv(AUDIT/'tuning_width_summary.csv',index=False)
    pd.DataFrame(units).to_csv(AUDIT/'per_unit_tuning_widths.csv',index=False)
    # Isolate amplitude normalization: sanitize ONCE, then compare each curve
    # before/after multiplying it by a constant. This avoids changing the global
    # clipping thresholds while testing the heatmap's per-unit max normalization.
    cfg=toy.BASE.WidthCfg(baseline_mode='tailmean',baseline_q=.1,tail_frac=.2,smooth_sigma=1.,upsample=4)
    S=toy.sanitize_response(coeff)
    _,_,w0=toy.BASE.compute_tuning(np.deg2rad(theta),S,cfg)
    _,_,w1=toy.BASE.compute_tuning(np.deg2rad(theta),unit_max(S),cfg)
    difference=np.abs(np.rad2deg(w0-w1));normalization_difference=float(np.nanmax(difference))
    assert normalization_difference<1e-6
    order,pref=replace_panel(selected,theta,STEM,OUT/'figures')
    replace_panel(selected,theta,STEM+'_high_aspect_projection_tunings',AUDIT/'figures')
    replace_panel(projected,theta,STEM+'_same_fit_projection_tunings',AUDIT/'figures')
    np.savez_compressed(AUDIT/'source_data/panel_e_response_comparison.npz',
        theta_deg=theta,original_coefficients=coeff,same_fit_projections=projected,
        high_aspect_first_run_raw=selected,high_aspect_first_run_display=unit_max(selected)[:,order].T,
        high_aspect_first_run_order=order,high_aspect_first_run_vector_sum_preferences=pref,
        high_aspect_all_896_raw=high['R_pool'],selected_run_indices_1based=runs,
        high_aspect_ellipse_a=a,high_aspect_ellipse_b=b,
        first_selected_source_run=runs[0],first_selected_seed=int(high['seed'])+runs[0]-1)
    # A matched-display audit: identical color scale, normalization and angular
    # grid in all panels. Only the supplied learned response matrix differs.
    plt.rcParams.update({'font.family':'Helvetica','font.size':20,'axes.titleweight':'normal',
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(1,3,figsize=(22,7))
    fig.subplots_adjust(left=.07,right=.92,bottom=.19,top=.78,wspace=.45)
    labels=['Original panel e\nNMF coefficients','Same trained fit\nBasis projections','Existing high-aspect ellipse\nBasis projections (first run)']
    diagnostic=[coeff,projected,selected]
    for i,(ax,R,title) in enumerate(zip(axes,diagnostic,labels)):
        o,_=preferred_order(R,theta)
        im=ax.imshow(unit_max(R)[:,o].T,origin='lower',aspect='auto',extent=[0,360,0,64],
            cmap='viridis',vmin=0,vmax=1,interpolation='nearest')
        ax.set(title=title,xlabel='Latent angle (deg)',ylabel='Model unit' if i==0 else '',xticks=[0,90,180,270,360],yticks=[0,16,32,48,64])
        median=float(np.nanmedian(width_arrays[groups[[0,1,4][i]][0]]))
        ax.text(.5,-.23,f'Median FWHM: {median:.1f}°',transform=ax.transAxes,ha='center',fontsize=21)
        ax.text(-.13,1.14,chr(97+i),transform=ax.transAxes,fontsize=27)
    bar=fig.colorbar(im,cax=fig.add_axes([.945,.20,.015,.56]),ticks=[0,1]);bar.set_label('Activity / unit max');bar.outline.set_visible(False)
    save(fig,AUDIT/'figures','toy_model_panel_e_coefficient_projection_comparison');plt.close(fig)
    provenance=dict(original_generator=str(ROOT/'common_run_scripts/toy_model_architecture_pyvista.py'),
        original_fit=dict(seed=int(legacy['seed']),input_dimensions=int(legacy['dimensions']),units=int(legacy['units']),
            aspect_ratio=float(legacy['aspect_ratio']),relative_reconstruction_error=relative_error,
            displayed_quantity='NMF fit_transform reconstruction coefficients, not basis projections',
            displayed_coefficients_verified_against_cached_manuscript_heatmap=True),
        primary_replacement=dict(source=str(high_path),source_sha256=hashlib.sha256(high_path.read_bytes()).hexdigest(),
            response_quantity='cached nonnegative basis projections, exactly the response matrix used by the later high-aspect toy-result row',
            ellipse_a=a,ellipse_b=b,ellipse_aspect_ratio=a/b,n_units=K,selected_run_1based=int(runs[0]),
            selected_seed=int(high['seed'])+int(runs[0])-1,selection='All64units in first already-retained run; no unit or run selection based on widths.',
            parent_population=dict(runs=len(runs),units=int(high['R_pool'].shape[1]),existing_stable_run_selection_preserved=True),
            sorting='Baseline-subtracted circular vector sum on native1degree angle grid.',
            display='Per-unit maximum normalization only; native angle samples; no extra smoothing or interpolation.',
            panels_A_D='Original schematic illustrations retained. They are not claimed to depict the exact selected high-aspect run.'),
        normalization_max_FWHM_change_deg=normalization_difference,retrained=False)
    (AUDIT/'PROVENANCE.json').write_text(json.dumps(provenance,indent=2))
    caption=(
        'Simplified latent-manifold model architecture. A latent angle defines a circular stimulus variable, which is mapped to an ellipse, embedded in a higher-dimensional nonnegative representation and decomposed by NMF (a–d, schematic geometric stages). '
        f'Panel e shows actual basis-projection responses from all64units of the first retained trained high-aspect ellipse instance (semi-axes{a:g}and{b:g}; aspect ratio{a/b:.2f}), using the same cached response definition as the subsequent toy-model results. '
        'Units are ordered by their circular vector-sum preferred latent angle. Color denotes activity divided by each unit’s maximum over angle; no additional smoothing or interpolation is applied. '
        'Panels a–d retain the original architectural illustrations and need not correspond to the exact instance displayed in e.\n')
    (AUDIT/'CAPTION.txt').write_text(caption)
    report=(
        'PANEL E TUNING AUDIT — 2026-12-15\n\n'
        'Finding: the original heatmap is trained model output, not arbitrary synthetic tuning curves. It displays the NMF reconstruction coefficients returned by fit_transform. The following toy-result panels instead use activity from projecting input features onto the learned basis vectors.\n\n'
        'For X with angles as rows and input features as columns, the original factorization is X≈C B. The old heatmap displayed C; the manuscript readout is X B^T. The same saved fit produces much broader projection tuning, isolating this response-definition difference without changing geometry, training, initialization or unit count.\n\n'
        +summary.to_string(index=False)+'\n\n'
        f'Per-unit maximum normalization changes FWHM by at most{normalization_difference:.3g}degrees when the preprocessing is held fixed. It does not account for the narrow bands.\n\n'
        'Widths use the existing toy analysis: global0.1/99.9percentile sanitization, per-unit minimum subtraction, tailmean20%baseline, circular smoothing sigma1sample, and4xupsampling. The heatmaps themselves use native unsmoothed response arrays and a unit-max color scale.\n\n'
        'The primary manuscript replacement shows the first retained high-aspect run, with all64units and no newly selected cells or seeds. Its responses are verified against the corresponding block of the saved100-run cache and the pooled14-run result. All896pooled units are included in the summary and source archive.\n\n'
        'A second architecture version uses projections from the original schematic fit, which is the strictly matched-instance alternative for panels a–d. Both alternatives and a three-panel diagnostic are saved in figures/. The preferred high-aspect version is also saved under the original architecture filename in the current manuscript figure folder.\n')
    (AUDIT/'REPORT.txt').write_text(report)
    manifest_path=OUT/'FIGURE_MANIFEST.json';manifest=json.loads(manifest_path.read_text())
    manifest[STEM]=dict(source=str(SOURCE),panel_e_replaced_with_cached_trained_projections=True,
                       panels_a_through_d_unchanged=True,provenance=str(AUDIT/'PROVENANCE.json'))
    manifest_path.write_text(json.dumps(manifest,indent=2))
    status_path=OUT/'COMPLETE.json';status=json.loads(status_path.read_text())
    status.update(figures=len(list((OUT/'figures').glob('*.pdf'))),architecture_panel_e_updated=True,
        scientific_arrays_unchanged=False,intentional_data_change='Architecture panel e now displays cached high-aspect NMF projection tuning; other figure data unchanged.')
    status_path.write_text(json.dumps(status,indent=2))
    print(summary.to_string(index=False),flush=True)
    print('COMPLETE',OUT/'figures'/(STEM+'.pdf'),AUDIT,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):main()
