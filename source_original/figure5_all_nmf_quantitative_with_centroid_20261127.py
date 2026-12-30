"""Four fixed NMF populations vs MSTd, including centroid shape."""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/mstd-mt16-paper')
from pathlib import Path
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from threadpoolctl import threadpool_limits
import figure5_MT16_quantitative_a_d_e_and_ICA_20261126 as q

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'paper_figures_uncalibrated_MT16_matched_dataset_20261127'
WORK = OUT / 'diagnostics' / 'all_four_nmf_quantitative_with_centroid'
STEM = 'figure5_model_data_quantitative_comparisons_a_d_e_MT16_nmf_all_four_with_centroid'
SPECS = [('Macaque-statistics', 'MacaqueFlow', '#d95f02'),
         ('uniform-normalized', 'NormUniformFlow', '#1b9e77'),
         ('uniform-unnormalized', 'UnnormUniformFlow', '#7570b3'),
         ('Noise', 'NoiseFlow', '#555555')]


def design(az):
    t = np.deg2rad(az)
    return np.column_stack([np.ones(len(t)), np.cos(t), np.sin(t), np.cos(2*t), np.sin(2*t)])


def centroid_metrics(name, R, grid, seed, shared_angles=None):
    """Full-26 centroid; circular first/second-harmonic fit to horizontal r²."""
    assert R.shape[0] == 26 and np.isfinite(R).all()
    ring = grid[:, 1] == 0
    az = grid[ring, 0]
    assert len(az) == 8
    # Center over unique sphere headings, then resample neurons, preserving the
    # exact additive decomposition of squared distances across feature axes.
    unitsq = (R - R.mean(axis=0))[ring] ** 2
    rng = np.random.default_rng(seed)
    counts = np.vstack([np.ones(R.shape[1]), rng.multinomial(R.shape[1],
                            np.full(R.shape[1], 1/R.shape[1]), size=2000)])
    native_sq = np.einsum('an,bn->ba', unitsq, counts, optimize=False)
    coef = np.einsum('ka,ba->bk', np.linalg.pinv(design(az)), native_sq, optimize=False)
    dense = np.arange(0, 360, .5)
    fitted_sq = np.einsum('ak,bk->ba', design(dense), coef, optimize=False)
    assert np.min(fitted_sq) > 0, (name, np.min(fitted_sq))
    radius = np.sqrt(fitted_sq)
    if shared_angles is None:
        selected = []
        for center in [90, 270]:
            mask = abs((dense-center+180) % 360 - 180) <= 45
            selected.append(dense[mask][radius[:, mask].argmin(1)])
        shared_angles = np.column_stack(selected)
    # Identical neural-selected directions for every population; each bootstrap
    # draw propagates both neural-location and model-unit uncertainty.
    t = np.deg2rad(shared_angles)
    basis = np.stack([np.ones_like(t), np.cos(t), np.sin(t), np.cos(2*t), np.sin(2*t)], axis=-1)
    at_neural_minima = np.sqrt(np.einsum('bak,bk->ba', basis, coef, optimize=False))
    lateral = np.sqrt(np.einsum('ak,bk->ba', design(np.array([0.,180.])), coef, optimize=False))
    numerator = at_neural_minima.mean(axis=1)
    denominator = lateral.mean(axis=1)
    ratio = numerator / denominator
    nr = np.sqrt(native_sq)
    def at(a):
        return nr[:, np.flatnonzero(np.isclose(az, a))[0]]
    exact = (at(90)+at(270))/(at(0)+at(180))
    lo, hi = np.percentile(ratio[1:], [2.5, 97.5])
    point = dict(population=name, estimate=ratio[0], ci_low=lo, ci_high=hi,
                 n_units=R.shape[1], forward_comparison_deg=shared_angles[0,0], backward_comparison_deg=shared_angles[0,1],
                 right_comparison_deg=0., left_comparison_deg=180.,
                 mean_forward_backward_minimum_distance=numerator[0],
                 mean_lateral_distance=denominator[0], exact_cardinal_ratio=exact[0],
                 exact_cardinal_ci_low=np.percentile(exact[1:],2.5),
                 exact_cardinal_ci_high=np.percentile(exact[1:],97.5))
    pd.DataFrame(dict(azimuth_deg=dense, fitted_centroid_distance=radius[0],
                      normalized_to_horizontal_mean=radius[0]/radius[0].mean())).to_csv(
                          WORK / 'source_data' / (name + '_centroid_fit.csv'), index=False)
    np.savez_compressed(WORK / 'source_data' / (name + '_centroid_bootstrap.npz'),
                        native_azimuth_deg=az, native_distance=nr[0],
                        centroid_ratio_bootstrap=ratio[1:], exact_cardinal_bootstrap=exact[1:],
                        squared_distance_fit_coefficients=coef[0], native_headings=grid,
                        shared_neural_minimum_angles_deg=shared_angles,
                        comparison_distances=np.column_stack([at_neural_minima,lateral]),
                        comparison_labels=np.array(['Forward region','Backward region','Right','Left']),
                        fitted_azimuth_deg=dense, fitted_distance=radius[0],
                        fitted_distance_ci=np.percentile(radius[1:], [2.5,97.5],axis=0))
    return point, shared_angles


def plot(table, reference, centroids):
    plt.rcParams.update({'font.family':'Helvetica', 'font.size':20,
                         'axes.titleweight':'normal', 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.linewidth':1.8,
                         'pdf.fonttype':42, 'svg.fonttype':'none'})
    fig, axes = plt.subplots(2, 2, figsize=(23, 14))
    fig.subplots_adjust(left=.24, right=.97, bottom=.15, top=.92, hspace=.65, wspace=.65)
    metrics = ['width_curve_spearman', 'peak_FI_0_over_45', 'forward_backward_FI_window45', 'centroid']
    titles = ['Tuning-width pattern', 'Peak FI: 0° / 45°',
              'FI: forward / backward', 'Centroid distance: forward/backward / lateral']
    for j, (ax, metric, title) in enumerate(zip(axes.flat, metrics, titles)):
        if metric == 'centroid':
            values = pd.DataFrame(centroids).iloc[1:].copy()
            values['model'] = [s[0] for s in SPECS]
            ref = centroids[0]
            estimate, lo, hi = ref['estimate'], ref['ci_low'], ref['ci_high']
        else:
            values = table[(table.metric==metric)&(table.uncertainty=='unit_bootstrap')]
            if j:
                values = values[values.noise_model=='const']
                rv = reference['reference']['peak_const' if j==1 else 'fb_poisson']
                estimate = rv[0]
                lo, hi = q.ci(rv[1:])
        for i, (label, key, color) in enumerate(SPECS):
            item = values[values.model==label].iloc[0]
            ax.errorbar(item.estimate, 3-i,
                        xerr=[[max(0,item.estimate-item.ci_low)], [max(0,item.ci_high-item.estimate)]],
                        fmt='o', ms=12, color=color, lw=3, capsize=6)
        if j:
            ax.axvspan(lo, hi, color='black', alpha=.1, lw=0)
            ax.axvline(estimate, color='black', lw=2.5, ls='--')
            ax.set_xlim(0, max(float(values.ci_high.max()), hi)*1.15)
            n = 485 if j==2 else 246
            ax.text(.5, -.31, f'MSTd n = {n}', transform=ax.transAxes, ha='center', fontsize=19)
        else:
            ax.set_xlim(min(0,float(values.ci_low.min()))-.05, 1.02)
            ax.text(.5, -.31, 'MSTd n = 246', transform=ax.transAxes, ha='center', fontsize=19)
        ax.set(title=title, yticks=[3,2,1,0], yticklabels=[s[0] for s in SPECS],
               ylim=(-.5,3.5), xlabel='Spearman correlation' if j==0 else 'Ratio')
        ax.tick_params(labelsize=20, width=1.8, length=6)
        ax.title.set_size(23)
        ax.text(-.13,1.15,chr(97+j), transform=ax.transAxes, fontsize=29)
    fig.legend([Line2D([0],[0],color='black',lw=2.5,ls='--'), Patch(facecolor='black',alpha=.1)],
               ['MSTd ratio estimate','95% neural bootstrap CI'], loc='lower center',
               bbox_to_anchor=(.59,.01), ncol=2, frameon=False, fontsize=20)
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/'figures'/(STEM+'.'+ext), dpi=150, bbox_inches='tight', pad_inches=.22)
    fig.savefig(OUT/'review'/(STEM+'.png'), dpi=50, bbox_inches='tight')
    plt.close(fig)


def main():
    global OUT, WORK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibrated', action='store_true', help='Use calibrated MT16 paper models.')
    args = parser.parse_args()
    if args.calibrated:
        OUT = ROOT / 'paper_figures_MT16_native26_4mps_bottom33_pinhole90_20261126'
        WORK = OUT / 'diagnostics' / 'all_four_nmf_quantitative_with_centroid'
    model_family = 'calibrated' if args.calibrated else 'uncalibrated'
    for path in [WORK/'source_data', WORK/'tables']:
        path.mkdir(parents=True, exist_ok=True)
    q.OUT=OUT; q.CACHE=WORK/'source_data'; q.TABLE=WORK/'tables'; q.SPECS=SPECS
    reference=q.refs()
    table, models=q.quantify('nmf', reference)
    path=q.ex.b.PUB/'centroid_source_data_exports/neural_responses/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz'
    with np.load(path,allow_pickle=True) as z:
        real=z['response_hz']; grid=np.column_stack([z['stim_azimuth_deg'],z['stim_elevation_deg']])
    neural_point, shared_angles = centroid_metrics('MSTd population',real,grid,20261127)
    centroids=[neural_point]
    for i,(label,key,color) in enumerate(SPECS):
        z,frame=models[key]
        point, _ = centroid_metrics(label,z['native_response'],z['native_headings'],20261128+i,shared_angles)
        centroids.append(point)
    pd.DataFrame(centroids).to_csv(WORK/'tables/centroid_distance_ratios.csv',index=False)
    plot(table, reference, centroids)
    (WORK/'METHODS.txt').write_text(
        f'All four {model_family} MT16 NMF models; fixed weights, 14 runs x 64 units, evaluated at 4m/s.\n'
        'Panels a-c use existing comparison definitions, with 2000 neuron/unit-bootstrap CIs and run-bootstrap sensitivity.\n'
        'Width-pattern and elevation-FI references: Gu2006 n246; forward/backward FI: Gu2010 n485 visual-only.\n'
        'Model FI uses fixed variance; the forward/backward neural reference uses independent Poisson noise, as in the original figure.\n'
        'Panel d: centroid computed from all26 unique sphere headings, no z-scoring or per-neuron rescaling.\n'
        'Fit r² at eight 0-elevation headings with constant plus first and second Fourier harmonics.\n'
        'Find neural minima within ±45deg of90/270. Evaluate EVERY population at these SAME two neural-selected angles; divide their mean distance by the mean fitted distance at0/180.\n'
        'Bootstrap neurons/units2000times, recomputing distances, fits and neural minima on every draw. Propagate each neural-bootstrap pair of angles into the corresponding independent model bootstrap. Descriptive ratio; no test that an observed offset is noise.\n'
        'Exact-cardinal ratios, fit locations, unscaled distances and bootstrap samples are saved as sensitivity checks.\n'
        'A ratio below1 indicates smaller forward/backward than lateral centroid excursions.\n')
    (WORK/'PROVENANCE.json').write_text(json.dumps(dict(
        model_family=model_family, source_population_folder=str(OUT/'source_data/nmf'),
        output_folder=str(OUT/'figures'), test_speed_m_s=4,
        neural_reference_unchanged=True, bootstrap_draws=2000), indent=2)+'\n')
    print(pd.DataFrame(centroids).to_string(index=False),flush=True)
    print(OUT/'figures'/(STEM+'.pdf'),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        main()
