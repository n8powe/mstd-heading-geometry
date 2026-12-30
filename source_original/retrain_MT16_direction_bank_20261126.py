"""Matched 8->16 MT direction-bank retraining, resumable and disk-conscious.

No old basis is applied to the changed feature dimension. Training stays float64;
only saved basis/response arrays use float32, with direction-error validation.
"""
import os
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/mstd-mt16-retraining')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')
from pathlib import Path
import argparse, json, time, warnings, shutil, traceback
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import linalg
from sklearn.decomposition import NMF, FastICA
from threadpoolctl import threadpool_limits
import preferred_heading_grid_resolution_diagnostic_20261126 as probe

ROOT = probe.ROOT
SOURCE = probe.PAPER
OUT = ROOT / 'MT16_direction_bank_retraining_20261126'
SPECS = probe.SPECS
NDIR = 16
NFEATURES = 225 * NDIR * 5


def atomic_json(path, value):
    temp = path.with_suffix('.temporary.json')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def mt_batch(flow, n_dirs=NDIR):
    mag = np.linalg.norm(flow, axis=-1)
    angle = np.arctan2(flow[..., 1], flow[..., 0])
    preferred = np.linspace(-np.pi, np.pi, n_dirs, endpoint=False)
    direction = np.exp(4.5 * np.cos(angle[..., None] - preferred) - 1)
    speed = np.exp(-np.log2((mag[..., None] + .33) /
                   (np.array([2., 4., 8., 16., 32.]) + .33))**2 / (2 * 1.16**2))
    return (direction[..., None] * speed[..., None, :]).reshape(len(flow), -1)


def normalize(X, key):
    if key != 'UnnormUniformFlow':
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X


def prepare():
    for p in [OUT, OUT/'models', OUT/'source_data', OUT/'figures', OUT/'review']:
        p.mkdir(parents=True, exist_ok=True)
    camera = probe.c.CalibratedCamera('pinhole90')
    flow = np.array([camera(a, 0) for a in [0., 45., 90., 180., 270.]])
    np.testing.assert_allclose(mt_batch(flow, 8),
        probe.c.calibration.mt_batch(flow).reshape(len(flow), 9000), rtol=1e-12, atol=1e-12)
    # Every second 16-bank channel must be exactly the original 8-bank channel.
    expanded = mt_batch(flow).reshape(len(flow), 225, 16, 5)
    np.testing.assert_allclose(expanded[:, :, ::2],
        probe.c.calibration.mt_batch(flow).reshape(len(flow), 225, 8, 5), rtol=1e-12, atol=1e-12)
    f = camera(90, 0)
    assert np.mean(f[..., 0] * camera.lam) > 0
    assert np.mean(-f[..., 1] * camera.phi) > 0
    np.testing.assert_allclose(f, -camera(270, 0), atol=1e-12)
    u = np.load(SOURCE/'models/NormUniformFlow/training_headings.npy')
    m = np.load(SOURCE/'models/MacaqueFlow/training_headings.npy')
    np.testing.assert_array_equal(u[:, 1:], m[:, 1:])
    for key, _ in SPECS:
        folder = OUT/'models'/key
        folder.mkdir(exist_ok=True)
        path = folder/'training_headings.npy'
        if not path.exists(): shutil.copy2(SOURCE/'models'/key/'training_headings.npy', path)
    config = dict(MT_shape=[15, 15, 16, 5], n_features=NFEATURES,
        old_MT_shape=[15, 15, 8, 5], direction_kappa=4.5,
        direction_expression='exp(4.5*cos(delta)-1)', direction_spacing_deg=22.5,
        speed_preferences_deg_s=[2, 4, 8, 16, 32], speed_s0=.33, speed_sigma_log2=1.16,
        camera='calibrated 90-degree pinhole, unchanged', depths_m=[2, 4, 8, 16, 32],
        heading_convention='90 forward, 270 backward, 0 right, 180 left; +elevation up',
        training_samples=6000, runs=14, components=64,
        priors='same saved draws: uniform and bottom33% macaque azimuth KDE sigma10deg; uniform-solid-angle elevation',
        translation_speed_m_s='matched loguniform 0.125..8, saved rotations unchanged',
        noise='same independent tangent Gaussian field seed20261128, sd180/pi deg/s',
        NMF='MU/random seeds12..25 max_iter1400 tol1e-4; basis projection',
        ICA='exact full-SVD64 whitening; FastICA max_iter800 tol1e-4; signed and positive-part mixing basis',
        training_dtype='float64', saved_basis_dtype='float32; direction error verified <0.001deg',
        evaluation='native26 plus direct 15deg and 7.5deg sphere; dense vector sums solid-angle weighted',
        original_models_unchanged=True, source=str(SOURCE), total_new_fits=112)
    atomic_json(OUT/'CONFIGURATION.json', config)
    atomic_json(OUT/'INPUT_VALIDATION.json', dict(original_8_channel_reproduced=True,
        original_channels_nested_exactly_in_16=True, forward_expansion_verified=True,
        matched_elevation_speed_rotation_draws=True))
    (OUT/'README.txt').write_text(
        'MT DIRECTION-BANK RETRAINING: 8 -> 16 directions\n\n'
        'Four matched model variants,14 runs x64 units each,for NMF and ICA.\n'
        'ICA fits supply signed and ICA-ReLU mixing-basis readouts.\n'
        'All weights are retrained in18000-feature MT space; no old weights reused.\n'
        'Same stimuli, camera, speed channels, direction tuning width, priors and seeds.\n'
        'Original8-direction fits retained. Only new compact models/diagnostics here.\n'
        'Training uses float64; saved weights use float32 with measured direction-error checks.\n'
        'No raw MT training cache written. STATUS.json and training.log report progress.\n'
        'Resume: /usr/bin/python3 common_run_scripts/retrain_MT16_direction_bank_20261126.py\n'
        'Final comparisons use direct15deg and7.5deg probes with sphere-area weighting.\n'
        'Native26 estimates are also saved for matched neural comparisons.\n')


def training_matrix(key):
    meta = np.load(OUT/'models'/key/'training_headings.npy')
    assert meta.shape == (6000, 6)
    camera = probe.c.CalibratedCamera('pinhole90')
    rng = np.random.default_rng(20261128)
    X = np.empty((6000, NFEATURES), dtype=np.float64)
    for start in range(0, 6000, 100):
        batch = meta[start:start+100]
        if key == 'NoiseFlow':
            flow = rng.standard_normal((len(batch), 15, 15, 2)) * (180 / np.pi)
        else:
            flow = np.array([camera(a, e, m, w) for a, e, m, *w in batch])
        X[start:start+len(batch)] = normalize(mt_batch(flow), key)
    assert np.isfinite(X).all() and X.min() >= 0
    if key != 'UnnormUniformFlow':
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), 1, atol=1e-10)
    return X


def evaluation(key):
    camera = probe.c.CalibratedCamera('pinhole90')
    with np.load(SOURCE/'models'/key/'evaluation.npz') as z:
        grids = {'native26': z['native_headings'], 'legacy120': z['dense_headings']}
    grids.update(dense15=probe.dense_grid(15.), dense7p5=probe.dense_grid(7.5))
    arrays = {}
    for name, grid in grids.items():
        flow = np.array([camera(a, e, 4., (0, 0, 0)) for a, e in grid])
        arrays[name] = normalize(mt_batch(flow), key)
        target = OUT/'source_data'/(name+'_grid.npz')
        if not target.exists():
            np.savez_compressed(target, headings_deg=grid, solid_angle_weights=probe.area_weights(grid))
    return grids, arrays


def compact_basis(basis, N, grid, relu=False):
    small = basis.astype(np.float32)
    raw = np.maximum(basis, 0) if relu else basis
    saved = np.maximum(small.astype(float), 0) if relu else small.astype(float)
    a = np.einsum('sd,ud->su', N, raw, optimize=True)
    b = np.einsum('sd,ud->su', N, saved, optimize=True)
    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6 * max(1, np.max(abs(a))))
    weights = np.ones(len(grid)) / len(grid)
    d = probe.angle(probe.estimate(a, grid, weights)['directions'],
                    probe.estimate(b, grid, weights)['directions'])
    error = float(np.nanmax(d))
    assert error < .001, error
    return small, error


def projection(X, W):
    R = np.einsum('sd,ud->su', X, W, optimize=True)
    assert np.isfinite(R).all()
    # Independent non-BLAS check of a representative block.
    np.testing.assert_allclose(R[:3, :3],
        np.einsum('sd,ud->su', X[:3], W[:3], optimize=False), rtol=1e-10, atol=1e-8)
    return R


def counts():
    return {alg: len(list((OUT/'models').glob('*/'+alg+'_run_[0-9][0-9].npz')))
            for alg in ['nmf', 'ica']}


def status(state, **extra):
    value = dict(state=state, completed=counts(), total=dict(nmf=56, ica=56), **extra)
    atomic_json(OUT/'STATUS.json', value)
    print(json.dumps(value), flush=True)


def train_nmf(key, X, grids, E):
    folder = OUT/'models'/key
    for run in range(14):
        target = folder/f'nmf_run_{run+1:02d}.npz'
        if target.exists(): continue
        status('training NMF', model=key, run=run+1)
        start = time.monotonic()
        model = NMF(n_components=64, init='random', random_state=12+run,
                    solver='mu', max_iter=1400, tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            H = model.fit_transform(X)
        assert np.isfinite(H).all()
        W = model.components_
        assert W.shape == (64, NFEATURES) and np.isfinite(W).all()
        small, error = compact_basis(W, E['native26'], grids['native26'])
        nr = projection(E['native26'], W)
        dr = projection(E['legacy120'], W)
        info = dict(run=run+1, seed=12+run, iterations=int(model.n_iter_),
            iteration_limit=bool(model.n_iter_ >= 1400), seconds=time.monotonic()-start,
            relative_reconstruction_error=float(model.reconstruction_err_/np.linalg.norm(X)),
            precision_PD_max_error_deg=error, warnings=sorted(set(str(w.message) for w in caught)))
        temp = target.with_suffix('.temporary.npz')
        np.savez_compressed(temp, W=small, native_response=nr.astype(np.float32),
            dense_response=dr.astype(np.float32), metadata=np.array(json.dumps(info)))
        temp.replace(target)
        status('NMF fit complete', model=key, run=run+1, last=info)


def train_ica(key, X, grids, E):
    folder = OUT/'models'/key
    path = folder/'ica_whitening.npz'
    if not path.exists():
        status('ICA full-SVD whitening', model=key)
        start = time.monotonic()
        mean = X.mean(axis=0)
        XT = np.array((X - mean).T, order='F')
        U, S, Vt = linalg.svd(XT, full_matrices=False, check_finite=False)
        U *= np.sign(U[0])
        K = (U[:, :64] / S[:64]).T.copy()
        del U, S, Vt
        X1 = np.einsum('kd,dn->kn', K, XT, optimize=True) * np.sqrt(6000)
        del XT
        np.testing.assert_allclose(np.einsum('kn,jn->kj', X1, X1, optimize=False)/6000,
                                   np.eye(64), atol=1e-7)
        temp = path.with_suffix('.temporary.npz')
        np.savez_compressed(temp, K=K, mean=mean, X1=X1, n_samples=6000,
                            seconds=time.monotonic()-start)
        temp.replace(path)
    with np.load(path) as z:
        K, X1 = z['K'], z['X1']
    index = {'NormUniformFlow': 0, 'UnnormUniformFlow': 1, 'MacaqueFlow': 2, 'NoiseFlow': 3}[key]
    for run in range(14):
        target = folder/f'ica_run_{run+1:02d}.npz'
        if target.exists(): continue
        status('training ICA', model=key, run=run+1)
        start = time.monotonic()
        seed = 1729 + 1000*index + 10000*run + 37
        model = FastICA(n_components=None, whiten=False, random_state=seed, max_iter=800, tol=1e-4)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always'); model.fit(X1.T)
        rotation = model.components_
        sources = np.einsum('ij,jn->ni', rotation, X1, optimize=True)/np.sqrt(6000)
        std = sources.std(axis=0)
        components = np.einsum('ij,jd->id', rotation/std[:, None], K, optimize=True)
        W = linalg.pinv(components, check_finite=False).T
        assert np.isfinite(W).all()
        small, error = compact_basis(W, E['native26'], grids['native26'])
        _, relu_error = compact_basis(W, E['native26'], grids['native26'], relu=True)
        responses = {}
        for name, basis in [('signed', W), ('relu', np.maximum(W, 0))]:
            responses[name+'_native_response'] = projection(E['native26'], basis).astype(np.float32)
            responses[name+'_dense_response'] = projection(E['legacy120'], basis).astype(np.float32)
        info = dict(run=run+1, seed=seed, iterations=int(model.n_iter_),
            iteration_limit=bool(model.n_iter_ >= 800), seconds=time.monotonic()-start,
            precision_PD_max_error_deg=error, precision_relu_PD_max_error_deg=relu_error,
            warnings=sorted(set(str(w.message) for w in caught)))
        temp = target.with_suffix('.temporary.npz')
        np.savez_compressed(temp, signed_basis=small, ica_rotation=rotation, source_std=std,
                            metadata=np.array(json.dumps(info)), **responses)
        temp.replace(target)
        status('ICA fit complete', model=key, run=run+1, last=info)


def render(key, grids, E):
    label = dict(SPECS)[key]
    old = pd.read_csv(probe.OUT/'source_data/unit_preferred_directions.csv')
    unitrows, summary = [], []
    rng = np.random.default_rng(20261126)
    indices = (rng.integers(0, 14, (2000, 14))[:, :, None]*64 + np.arange(64)).reshape(2000, -1)
    plt.rcParams.update({'font.family':'Helvetica', 'font.size':17, 'axes.titleweight':'normal',
        'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':1.6, 'svg.fonttype':'none'})
    for alg in ['nmf', 'ica_signed', 'ica_relu']:
        files = sorted((OUT/'models'/key).glob(('nmf' if alg=='nmf' else 'ica')+'_run_[0-9][0-9].npz'))
        if len(files) != 14: continue
        bases = []
        for f in files:
            with np.load(f) as z: bases.append(z['W' if alg=='nmf' else 'signed_basis'].astype(float))
        W = np.vstack(bases)
        if alg=='ica_relu': W = np.maximum(W, 0)
        estimates = {}
        for name in ['native26', 'dense15', 'dense7p5']:
            R = projection(E[name], W)
            weights = np.full(len(R), 1/len(R)) if name=='native26' else probe.area_weights(grids[name])
            estimates[name] = probe.estimate(R, grids[name], weights)
            e = estimates[name]
            unitrows.extend(dict(algorithm=alg, model=label, grid=name, unit=i, run=i//64+1,
                preferred_azimuth_deg=a, preferred_elevation_deg=b, resultant=r)
                for i, (a, b, r) in enumerate(zip(e['azimuth'], e['elevation'], e['resultant'])))
            clump = np.min(abs(e['elevation'][:, None]-np.array([-45, 0, 45])), axis=1)<=3
            low, high = np.percentile(clump[indices].mean(axis=1), [2.5, 97.5])
            summary.append(dict(algorithm=alg, model=label, n_MT_directions=16, grid=name, n_units=896,
                fraction_within_3deg_of_minus45_0_plus45=clump.mean(), ci_low=low, ci_high=high,
                median_resultant=np.nanmedian(e['resultant']), n_resultant_below_0p01=int(np.sum(e['resultant']<.01))))
        convergence = probe.angle(estimates['dense15']['directions'], estimates['dense7p5']['directions'])
        for row in summary:
            if row['algorithm']==alg: row['median_15_vs_7p5_angle_deg']=float(np.nanmedian(convergence))
        fig, axes = plt.subplots(1, 3, figsize=(23, 7), layout='constrained')
        ref = old[(old.algorithm==alg)&(old.model==label)&(old.estimator=='dense7p5_area')]
        panels = [(ref.preferred_azimuth_deg, ref.preferred_elevation_deg, 'Original: 8 MT directions'),
                  (estimates['dense15']['azimuth'], estimates['dense15']['elevation'], 'Retrained: 16 directions; 15° probe'),
                  (estimates['dense7p5']['azimuth'], estimates['dense7p5']['elevation'], 'Retrained: 16 directions; 7.5° probe')]
        for ax, (az, el, title) in zip(axes, panels):
            ax.scatter(az, el, s=28, alpha=.4, color='#2878a0', edgecolors='none')
            ax.set(xlim=(0,360), ylim=(-90,90), xticks=[0,90,180,270,360], yticks=[-90,-45,0,45,90],
                   title=title, xlabel='Preferred azimuth (deg)', ylabel='Preferred elevation (deg)')
        fig.suptitle(label+' | '+alg.replace('_', ' '), fontsize=23)
        for ext in ['pdf','svg','png']:
            fig.savefig(OUT/'figures'/(alg+'_'+key+'_MT8_vs_MT16.'+ext), dpi=130, bbox_inches='tight')
        fig.savefig(OUT/'review'/(alg+'_'+key+'_MT8_vs_MT16.png'), dpi=45, bbox_inches='tight')
        plt.close(fig)
    pd.DataFrame(unitrows).to_csv(OUT/'source_data'/(key+'_preferred_directions.csv'), index=False)
    pd.DataFrame(summary).to_csv(OUT/'source_data'/(key+'_grid_summary.csv'), index=False)
    frames = [pd.read_csv(p) for p in (OUT/'source_data').glob('*_grid_summary.csv')]
    pd.concat(frames, ignore_index=True).to_csv(OUT/'grid_resolution_summary.csv', index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    prepare()
    if args.validate_only:
        print('Input/channel/convention checks passed.', flush=True); return
    try:
        status('starting')
        for key, _ in SPECS:
            if shutil.disk_usage(OUT).free < 90*1024**2:
                raise RuntimeError('Less than90MiB free; existing fits retained. Free space then resume.')
            folder = OUT/'models'/key
            missing = any(not (folder/f'{alg}_run_{i:02d}.npz').exists()
                          for alg in ['nmf','ica'] for i in range(1,15))
            grids, E = evaluation(key)
            if missing:
                status('generating matched MT training inputs', model=key)
                X = training_matrix(key)
                train_nmf(key, X, grids, E)
                # Export NMF comparisons before slower whitening/ICA finishes.
                render(key, grids, E)
                train_ica(key, X, grids, E)
                del X
            render(key, grids, E)
            del E
        status('complete')
        atomic_json(OUT/'COMPLETE.json', dict(fits=112, NMF_populations=4, ICA_populations=4,
                                            units_per_population=896, MT_directions=16))
    except Exception as error:
        status('error', error_type=type(error).__name__, message=str(error))
        atomic_json(OUT/'ERROR.json', dict(message=str(error), traceback=traceback.format_exc()))
        raise


if __name__=='__main__':
    with threadpool_limits(2): main()
