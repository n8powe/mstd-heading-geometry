"""Restore native-grid preferences and both poles in centroid/density figures.

Only new exports are written. No fitting, FI, RDM, or historical files change.
"""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/mstd-all26-fonts')
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from scipy.spatial.transform import Rotation
from scipy.integrate import quad
from threadpoolctl import threadpool_limits
import update_toy_bottom_row_calibrated_models_20261125 as toy

OUT = toy.ROOT / 'centroid_density_figures_all26_20261125'
NROT, NBOOT = 20000, 2000
CACHE = {}
# Integral over the sphere divided by 4*pi. Density is relative to uniform.
KERNEL_MEAN = quad(lambda u: np.exp(4*u*u), 0, 1)[0]


def directions(R, T):
    V = np.einsum('sn,sd->nd', R, T, optimize=True)
    lengths = np.linalg.norm(V, axis=1)
    assert np.isfinite(V).all() and np.all(lengths > 1e-12)
    return V / lengths[:, None]


def frame_from_vectors(P):
    return pd.DataFrame(dict(PD_az_plot_deg=np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360,
                             PD_el_plot_deg=np.degrees(np.arcsin(np.clip(P[:, 2], -1, 1)))))


def neural_population():
    path = toy.rw.PUB / 'centroid_source_data_exports/neural_responses/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz'
    with np.load(path, allow_pickle=True) as z:
        grid = np.column_stack([z['stim_azimuth_deg'], z['stim_elevation_deg']])
        R, ids = z['response_hz'], z['neuron_ids'].astype(str)
    T = toy.training.base.headings(grid[:, 0], grid[:, 1])
    P = directions(R - R.min(0), T)
    # On this balanced grid baseline subtraction does not change direction.
    np.testing.assert_allclose(P, directions(R, T), atol=1e-12)
    frame = toy.rw.load_frames(['RealMSTd'])['RealMSTd'].set_index('NeuronID')
    old = frame.loc[ids]
    np.testing.assert_allclose(P, toy.training.base.headings(old.PD_az_deg.to_numpy(), old.PD_el_deg.to_numpy()), atol=1e-12)
    return grid, P, ids, frame


def model_population(camera, key, T):
    runs = sorted(toy.folder(camera, key).glob('nmf_run_[0-9][0-9].npz'))
    assert len(runs) == 14
    responses = []
    for path in runs:
        with np.load(path) as z:
            responses.append(z['native_response'])
    R = np.hstack(responses)
    assert R.shape == (26, 896) and np.isfinite(R).all()
    return directions(R, T)


def ranked_correlations(x, values):
    x = rankdata(np.round(x, 10)); x -= x.mean(); x /= np.linalg.norm(x)
    y = rankdata(np.round(values, 10), axis=1); y -= y.mean(axis=1, keepdims=True)
    return np.einsum('bi,i->b', y, x) / np.linalg.norm(y, axis=1)


def density_samples(P, T, identity):
    if identity in CACHE:
        return CACHE[identity]
    kernels = np.exp(4*np.einsum('sd,nd->sn', T, P)**2) / KERNEL_MEAN
    density = kernels.mean(1)
    rotations = Rotation.random(NROT, random_state=20261125).as_matrix()
    null = np.empty((NROT, 26))
    for start in range(0, NROT, 100):
        targets = np.einsum('sd,rkd->rsk', T, rotations[start:start+100], optimize=True)
        dots = np.einsum('rsd,nd->rsn', targets, P, optimize=True)
        null[start:start+100] = np.exp(4*dots*dots).mean(2) / KERNEL_MEAN
    rng = np.random.default_rng(20261125)
    counts = rng.multinomial(len(P), np.full(len(P), 1/len(P)), size=NBOOT)
    boot = np.einsum('bn,sn->bs', counts, kernels, optimize=True) / len(P)
    CACHE[identity] = density, boot, null
    return CACHE[identity]


def statistics(P, geom, identity):
    density, boot, null = density_samples(P, geom['T'], identity)
    rows = []
    for scope, mask in [('all26', np.ones(26, bool)), ('nonpolar24', abs(geom['grid'][:, 1]) < 90)]:
        x = geom['r'][mask]
        rho = float(ranked_correlations(x, density[None, mask])[0])
        bs = ranked_correlations(x, boot[:, mask]); ns = ranked_correlations(x, null[:, mask])
        inference = OUT/'inference_distributions'; inference.mkdir(exist_ok=True)
        np.savez_compressed(inference/f'{geom["camera"]}_{identity}_{scope}.npz',
                            bootstrap_rho=bs, rotation_null_rho=ns)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = (1 + np.count_nonzero(abs(ns) >= abs(rho) - 1e-12)) / (NROT + 1)
        rows.append(dict(scope=scope, n_bins=int(mask.sum()), n_units=len(P), rho=rho,
                         ci_low=lo, ci_high=hi, rotation_p_two_sided=p,
                         rotation_p_one_sided=(1+np.count_nonzero(ns >= rho-1e-12))/(NROT+1),
                         bootstrap_units=NBOOT, rotations=NROT, kappa=4))
    return density, rows


def save_summary(camera, geom, neural, records):
    fig, axs = plt.subplots(1, 2, figsize=(20, 8))
    fig.subplots_adjust(left=.08, right=.97, bottom=.20, top=.88, wspace=.40)
    groups = records
    for ax, letter in zip(axs, 'ab'):
        rng = np.random.default_rng(20261125)
        for P, d, stats, name, color in groups:
            x = geom['r']; jit = rng.uniform(-.005, .005, 26)*np.ptp(x)
            ax.scatter(x+jit, d, color=color, s=110, alpha=.6, label=name)
        ax.set(xlabel='Optic flow centroid distance', ylabel='Preferred-direction density\n(relative to uniform)')
        ax.text(-.16, 1.07, letter, transform=ax.transAxes, fontsize=32)
        toy.rw.style_axis(ax)
        ax.tick_params(labelsize=22)
        ax.xaxis.label.set_size(23); ax.yaxis.label.set_size(23)
    # Left neural-only; right displays models against the same neural reference.
    for artist in list(axs[0].collections)[1:]: artist.remove()
    axs[0].set_title('MSTd population', fontsize=27, pad=18)
    axs[1].set_title('Model populations', fontsize=27, pad=18)
    for ax, selected in [(axs[0], groups[:1]), (axs[1], groups[1:])]:
        top = max(d.max() for _, d, _, _, _ in (selected if ax is axs[0] else groups))
        ax.set_ylim(0, top*(1.35 if ax is axs[0] else 1.95))
        for i, (_, d, stats, name, color) in enumerate(selected):
            s = stats[0]
            ax.text(.025, .98-.085*i, f'{name}: '+r'$\rho$'+f' = {s["rho"]:.2f}, '+toy.ptext(s['rotation_p_two_sided']),
                    transform=ax.transAxes, va='top', fontsize=17, color=color)
    axs[1].text(.025, .54, 'MSTd reference', transform=axs[1].transAxes,
                va='top', fontsize=17, color='#4c78a8')
    target=OUT/camera; target.mkdir(parents=True, exist_ok=True)
    stem='centroid_density_relationship_all26_native_vector_sum'
    for ext in ['pdf','svg','png']:fig.savefig(target/f'{stem}.{ext}', dpi=150, bbox_inches='tight')
    fig.savefig(target/'review'/f'{stem}.png', dpi=60, bbox_inches='tight')
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True); toy.OUT = OUT; toy.names.install()
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','DejaVu Sans'],
                         'axes.titleweight':'normal','svg.fonttype':'none','pdf.fonttype':42})
    grid, neural, ids, oldframe = neural_population()
    pd.DataFrame(dict(neuron_id=ids, **frame_from_vectors(neural).to_dict('list'))).to_csv(OUT/'MSTd246_native_preferred_directions.csv', index=False)
    original_clean = toy.clean_template
    current = {}
    def matched_heatmap():
        fig, top, schematic, ax, bar, snapshot = original_clean()
        ax.clear(); bar.clear()
        geom = current['geom']
        A, E = np.meshgrid(geom['az'], geom['el'])
        targets = toy.training.base.headings(A, E)
        dots = np.einsum('...d,nd->...n', targets, neural, optimize=True)
        image = np.exp(4*dots*dots).mean(-1)/KERNEL_MEAN
        mesh=ax.pcolormesh(np.r_[geom['az'],360],geom['el'],np.column_stack([image,image[:,0]]),shading='nearest',cmap='viridis')
        ax.set(title='MSTd preferred-direction\ndensity', xlabel='Azimuth (deg)',ylabel='Elevation (deg)',
               xticks=[0,90,180,270,360],yticks=[-90,0,90],xlim=(0,360),ylim=(-90,90))
        ax.title.set_size(25);ax.xaxis.label.set_size(23);ax.yaxis.label.set_size(23);ax.tick_params(labelsize=21,width=2,length=7)
        for side in ['top','right']:ax.spines[side].set_visible(False)
        cb=fig.colorbar(mesh,cax=bar,ticks=[image.min(),image.max()]);cb.ax.set_yticklabels([f'{image.min():.1f}',f'{image.max():.1f}'])
        cb.ax.tick_params(labelsize=19);cb.outline.set_visible(False)
        return fig,top,schematic,ax,bar,snapshot
    toy.clean_template = matched_heatmap
    manifest=[]; allstats=[]
    for camera in ['pinhole90','spherical90']:
        geom=toy.camera_geometry(camera);geom['camera']=camera;np.testing.assert_array_equal(geom['grid'],grid)
        # Existing plotting helper uses mask for display/primary annotations.
        geom['mask']=np.ones(26,bool);current['geom']=geom
        nd,ns=statistics(neural,geom,'neural246')
        allstats.extend(dict(camera=camera,population='MSTd population',**s) for s in ns)
        native255=toy.training.base.headings(oldframe.PD_az_deg.to_numpy(),oldframe.PD_el_deg.to_numpy())
        _,s255=statistics(native255,geom,'neural255_sensitivity')
        allstats.extend(dict(camera=camera,population='MSTd255 sensitivity',**s) for s in s255)
        records=[(neural,nd,ns,'MSTd population','#4c78a8')]
        for key,label,color in toy.SPECS:
            P=model_population(camera,key,geom['T']);md,ms=statistics(P,geom,camera+'_'+key)
            allstats.extend(dict(camera=camera,population=label,**s) for s in ms)
            target=OUT/camera;target.mkdir(exist_ok=True)
            frame_from_vectors(P).to_csv(target/f'{key}_native_preferred_directions.csv',index=False)
            row=toy.make(camera,key,label,color,geom,nd,ns,md,ms);row['n_bins']=26
            manifest.append(row);records.append((P,md,ms,label,color))
            pd.DataFrame(manifest).to_csv(OUT/'FIGURE_MANIFEST.csv',index=False)
            pd.DataFrame(allstats).to_csv(OUT/'ALL_STATISTICS.csv',index=False)
            print('UPDATED',camera,key,ms[0],flush=True)
        save_summary(camera,geom,neural,records)
    (OUT/'METHODS_AND_CAPTION.txt').write_text('Primary correlations include all 26 native headings, including both poles. Gu2006 visual responses: N=246 publication-kept neurons. All model populations: 14 x 64 = 896 units. Preferred directions are activity-weighted vector sums on the native 26-heading sphere for BOTH neurons and models; no duplicated poles or dense-grid reweighting. The native estimator reproduces the original neural analysis. N=255 native-vector results and correlations excluding the two pole targets are saved as sensitivity analyses.\n\nDensity is a rotationally isotropic axial spherical kernel exp(4*(T dot P)^2), integrated and normalized over solid angle, displayed relative to a uniform spherical density. There is no division by cos(elevation) at the poles and no duplicated pole bins. This axial estimator combines antipodal preferences and is not a test of forward/backward preference asymmetry. The same estimator supplies the empirical heatmap and scatter.\n\nFlow radii are original 450-dimensional calibrated retinal-velocity distances to the centroid of all 26 headings. Fine maps use the independently verified linear translation map. Spearman rho uses consistent rounding of radius and density to 10 decimals to preserve exact symmetries. Confidence intervals: 2,000 unit bootstraps. P values: two-sided 20,000 global SO(3) rotations shared across populations and cameras; spatial bins are not independent observations. Neuron count, heading-bin count, confidence intervals, and both null tails are exported. Plot jitter is display-only; no fit line. No z scoring. Unit bootstrap uncertainty for models is conditional on the fitted ensemble.\n\nNew exports preserve all prior files. The four toy-result rows and conceptual schematic are unchanged; bottom panels k, l and m now use the calibrated camera, consistent native preferences, and all 26 headings. The l heatmap was regenerated to match the scatter estimator. Figure letters retain the lowercase manuscript convention.\n')
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(toy_figures=len(manifest),summary_figures=2,primary_bins=26,
                  neurons=246,models=896,rotations=NROT,bootstrap=NBOOT,training_modified=False,original_figures_modified=False),indent=2))


def refresh_summaries():
    """Rerender summaries from saved inference; no statistics are rerun."""
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','DejaVu Sans'],
                         'axes.titleweight':'normal','svg.fonttype':'none','pdf.fonttype':42})
    table=pd.read_csv(OUT/'ALL_STATISTICS.csv')
    for camera in ['pinhole90','spherical90']:
        geom=toy.camera_geometry(camera);records=[]
        for i,(key,label,color) in enumerate(toy.SPECS):
            stem=toy.STEM+'_'+camera+'_'+key
            points=pd.read_csv(OUT/camera/f'{stem}_headingwise.csv')
            if i==0:
                stats=table[(table.camera==camera)&(table.population=='MSTd population')].to_dict('records')
                records.append((None,points.mstd_density.to_numpy(),stats,'MSTd population','#4c78a8'))
            stats=table[(table.camera==camera)&(table.population==label)].to_dict('records')
            records.append((None,points.model_density.to_numpy(),stats,label,color))
        save_summary(camera,geom,None,records)


if __name__ == '__main__':
    import sys
    with threadpool_limits(2):
        refresh_summaries() if '--summaries-only' in sys.argv else main()
