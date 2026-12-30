#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

BASE_PATH = Path(__file__).with_name('ellipse_conic_methods_compare3_pubfig_v1_rdm_mds_manifolds_mds_pooled_with_fi_col_sweep.py')
import sys
spec = importlib.util.spec_from_file_location('ellipse_base_mod', str(BASE_PATH))
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


def rotx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1,0,0],[0,c,-s],[0,s,c]], float)


def roty(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,0,s],[0,1,0],[-s,0,c]], float)


def rotz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]], float)


def latent_ellipsoid(az: np.ndarray, el: np.ndarray, a: float, b: float, c: float,
                     rot_x_deg: float = 0.0, rot_y_deg: float = 0.0, rot_z_deg: float = 0.0) -> np.ndarray:
    azr = np.deg2rad(np.asarray(az, float))
    elr = np.deg2rad(np.asarray(el, float))
    x = a * np.cos(elr) * np.cos(azr)
    y = b * np.cos(elr) * np.sin(azr)
    z = c * np.sin(elr)
    Z = np.stack([x, y, z], axis=-1)
    R = rotz(np.deg2rad(rot_z_deg)) @ roty(np.deg2rad(rot_y_deg)) @ rotx(np.deg2rad(rot_x_deg))
    return Z @ R.T


def build_az_el_grid(n_az: int, n_el: int, el_min: float = -90.0, el_max: float = 90.0):
    az = np.linspace(0.0, 360.0, int(n_az), endpoint=False)
    el = np.linspace(float(el_min), float(el_max), int(n_el))
    AZ, EL = np.meshgrid(az, el)
    return az, el, AZ, EL


def induced_metric_2d_grid(Xgrid: np.ndarray, az_deg: np.ndarray, el_deg: np.ndarray):
    """Return scalar field sqrt(det(g)) for a grid-valued representation X(el,az,D)."""
    Xgrid = np.asarray(Xgrid, float)
    azr = np.deg2rad(np.asarray(az_deg, float))
    elr = np.deg2rad(np.asarray(el_deg, float))
    da = float(azr[1] - azr[0]) if len(azr) > 1 else 1.0
    de = float(elr[1] - elr[0]) if len(elr) > 1 else 1.0

    dX_da = (np.roll(Xgrid, -1, axis=1) - np.roll(Xgrid, 1, axis=1)) / (2.0 * da)
    if Xgrid.shape[0] > 1:
        dX_de = np.empty_like(Xgrid)
        dX_de[1:-1] = (Xgrid[2:] - Xgrid[:-2]) / (2.0 * de)
        dX_de[0] = (Xgrid[1] - Xgrid[0]) / de
        dX_de[-1] = (Xgrid[-1] - Xgrid[-2]) / de
    else:
        dX_de = np.zeros_like(Xgrid)

    g_aa = np.sum(dX_da * dX_da, axis=2)
    g_ee = np.sum(dX_de * dX_de, axis=2)
    g_ae = np.sum(dX_da * dX_de, axis=2)
    detg = np.maximum(g_aa * g_ee - g_ae * g_ae, 0.0)
    area = np.sqrt(detg)
    return area, g_aa, g_ee, g_ae


def compute_preferred_direction_2d(az_deg: np.ndarray, el_deg: np.ndarray, R: np.ndarray,
                                   baseline_mode: str = 'min'):
    """Vector-sum preferred direction on the sphere for responses R(S,K)."""
    azr = np.deg2rad(np.asarray(az_deg, float))
    elr = np.deg2rad(np.asarray(el_deg, float))
    R = np.asarray(R, float)
    x = np.cos(elr) * np.cos(azr)
    y = np.cos(elr) * np.sin(azr)
    z = np.sin(elr)
    U = np.stack([x, y, z], axis=1)

    if baseline_mode == 'min':
        Rb = R - np.nanmin(R, axis=0, keepdims=True)
    elif baseline_mode == 'none':
        Rb = R.copy()
    else:
        q = float(baseline_mode)
        Rb = R - np.nanquantile(R, q, axis=0, keepdims=True)
    Rb = np.maximum(Rb, 0.0)

    V = U.T @ Rb
    norms = np.linalg.norm(V, axis=0)
    pref_az = np.full(R.shape[1], np.nan)
    pref_el = np.full(R.shape[1], np.nan)
    valid = norms > 1e-12
    vv = V[:, valid] / norms[valid][None, :]
    pref_az[valid] = np.rad2deg(np.arctan2(vv[1], vv[0])) % 360.0
    pref_el[valid] = np.rad2deg(np.arcsin(np.clip(vv[2], -1.0, 1.0)))
    return pref_az, pref_el, norms




def fwhm_linear(theta: np.ndarray, r: np.ndarray, cfg) -> float:
    r = np.asarray(r, float)
    if getattr(cfg, 'smooth_sigma', 0) and cfg.smooth_sigma > 0:
        r = base.smooth_gauss_linear(r, cfg.smooth_sigma)

    theta = np.asarray(theta, float)
    if getattr(cfg, 'upsample', 1) > 1 and len(theta) > 1:
        theta_hi = np.linspace(float(theta[0]), float(theta[-1]), len(theta) * int(cfg.upsample))
        r_hi = np.interp(theta_hi, theta, r)
    else:
        theta_hi, r_hi = theta, r

    if cfg.baseline_mode == "min":
        b = float(np.min(r_hi))
    elif cfg.baseline_mode == "percentile":
        b = float(np.quantile(r_hi, cfg.baseline_q))
    elif cfg.baseline_mode == "tailmean":
        m = max(1, int(np.floor(cfg.tail_frac * len(r_hi))))
        b = float(np.mean(np.sort(r_hi)[:m]))
    else:
        raise ValueError("baseline_mode must be min|percentile|tailmean")

    t = r_hi - b
    peak = float(np.max(t))
    if peak <= 1e-12:
        return float('nan')
    pk = int(np.argmax(t))
    half = 0.5 * peak

    left = pk
    while left > 0 and t[left] >= half:
        left -= 1
    right = pk
    while right < len(t) - 1 and t[right] >= half:
        right += 1

    if t[pk] < half:
        return float('nan')

    l_in = min(left + 1, len(t)-1)
    r_in = max(right - 1, 0)
    if r_in <= l_in:
        return 0.0
    return float(theta_hi[r_in] - theta_hi[l_in])


def compute_conditional_widths_2d(az_vals: np.ndarray, el_vals: np.ndarray, R: np.ndarray,
                                  pref_az: np.ndarray, pref_el: np.ndarray, width_cfg):
    """Compute conditional widths on the 2D manifold.

    Returns per-unit widths: azimuth width at preferred elevation, and elevation width at preferred azimuth.
    """
    az_vals = np.asarray(az_vals, float)
    el_vals = np.asarray(el_vals, float)
    R = np.asarray(R, float)
    n_el = len(el_vals)
    n_az = len(az_vals)
    if R.shape[0] != n_el * n_az:
        raise ValueError('R first dimension does not match n_el * n_az')
    K = R.shape[1]
    Rgrid = R.reshape(n_el, n_az, K)

    theta_az = np.deg2rad(az_vals)
    theta_el = np.deg2rad(el_vals)

    width_az_prefel = np.full(K, np.nan)
    width_el_prefaz = np.full(K, np.nan)
    pref_el_idx = np.full(K, -1, int)
    pref_az_idx = np.full(K, -1, int)

    for k in range(K):
        paz = pref_az[k]
        pel = pref_el[k]
        if not (np.isfinite(paz) and np.isfinite(pel)):
            continue
        iaz = int(np.argmin(np.abs(((az_vals - paz + 180.0) % 360.0) - 180.0)))
        iel = int(np.argmin(np.abs(el_vals - pel)))
        pref_az_idx[k] = iaz
        pref_el_idx[k] = iel
        width_az_prefel[k] = base.fwhm_circular(theta_az, Rgrid[iel, :, k], width_cfg)
        width_el_prefaz[k] = fwhm_linear(theta_el, Rgrid[:, iaz, k], width_cfg)

    return {
        'width_az_prefel': width_az_prefel,
        'width_el_prefaz': width_el_prefaz,
        'pref_az_idx': pref_az_idx,
        'pref_el_idx': pref_el_idx,
    }


def plot_width_hist_2d(width_rad: np.ndarray, out_path: Path, title: str, xlabel: str):
    wd = np.rad2deg(np.asarray(width_rad, float))
    ok = np.isfinite(wd)
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    ax.hist(wd[ok], bins=36)
    ax.set_xlabel(xlabel)
    ax.set_ylabel('# units')
    ax.set_title(title, fontweight='bold')
    ax.grid(alpha=0.2, linestyle=':')
    fig.tight_layout()
    base.savefig(fig, out_path)
    plt.close(fig)

def plot_metric_map(AZ: np.ndarray, EL: np.ndarray, M: np.ndarray, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    im = ax.imshow(M, origin='lower', aspect='auto',
                   extent=[AZ.min(), AZ.max() + (AZ[0,1]-AZ[0,0] if AZ.shape[1] > 1 else 0), EL.min(), EL.max()])
    ax.set_xlabel('azimuth (deg)')
    ax.set_ylabel('elevation (deg)')
    ax.set_title(title, fontweight='bold')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='sqrt(det g)')
    fig.tight_layout()
    base.savefig(fig, out_path)
    plt.close(fig)


def plot_pref_scatter_marginals(pref_az: np.ndarray, pref_el: np.ndarray, out_path: Path, title: str,
                                az_bins: int = 17, el_bins: int = 9,
                                color: Optional[np.ndarray] = None, color_label: str = '',
                                cmap: str = 'viridis'):
    pref_az = np.asarray(pref_az, float) % 360.0
    pref_el = np.asarray(pref_el, float)
    ok = np.isfinite(pref_az) & np.isfinite(pref_el)
    if color is not None:
        color = np.asarray(color, float)
        ok = ok & np.isfinite(color)
    pref_az = pref_az[ok]
    pref_el = pref_el[ok]
    if color is not None:
        color = color[ok]

    fig = plt.figure(figsize=(8.4, 7.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[4.6, 1.2], height_ratios=[1.2, 4.6], wspace=0.05, hspace=0.05)
    ax_top = fig.add_subplot(gs[0, 0])
    ax = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax)

    if color is None:
        sc = ax.scatter(pref_az, pref_el, s=14, alpha=0.65)
    else:
        sc = ax.scatter(pref_az, pref_el, c=color, cmap=cmap, s=18, alpha=0.8, linewidths=0)
        cb = fig.colorbar(sc, ax=[ax, ax_right], fraction=0.035, pad=0.02)
        cb.set_label(color_label if color_label else 'value')
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('preferred azimuth (deg)')
    ax.set_ylabel('preferred elevation (deg)')
    ax.set_xlim(0, 360)
    ax.set_ylim(-90, 90)
    ax.set_xticks([0, 90, 180, 270, 360])
    ax.set_yticks([-90, -45, 0, 45, 90])
    ax.grid(True, alpha=0.25)

    ax_top.hist(pref_az, bins=np.linspace(0, 360, az_bins + 1))
    ax_top.set_ylabel('count')
    ax_top.grid(True, alpha=0.2)
    ax_top.tick_params(axis='x', labelbottom=False)

    ax_right.hist(pref_el, bins=np.linspace(-90, 90, el_bins + 1), orientation='horizontal')
    ax_right.set_xlabel('count')
    ax_right.grid(True, alpha=0.2)
    ax_right.tick_params(axis='y', labelleft=False)

    ax_top.spines['right'].set_visible(False)
    ax_top.spines['top'].set_visible(False)
    ax_right.spines['right'].set_visible(False)
    ax_right.spines['top'].set_visible(False)

    base.savefig(fig, out_path)
    plt.close(fig)


def plot_mds2_labeled(Y: np.ndarray, az_deg: np.ndarray, el_deg: np.ndarray, out_path: Path, title: str,
                      max_labels: int = 120):
    fig, ax = plt.subplots(figsize=(5.8, 5.2), constrained_layout=True)
    sc = ax.scatter(Y[:, 0], Y[:, 1], c=az_deg % 360.0, cmap='twilight', s=14, alpha=0.85, linewidths=0)
    ax.set_title(title)
    ax.set_xlabel('MDS1')
    ax.set_ylabel('MDS2')
    ax.set_aspect('equal', adjustable='box')
    ax.grid(alpha=0.2, linestyle=':')
    if len(Y) <= max_labels:
        for i in range(len(Y)):
            ax.text(Y[i, 0], Y[i, 1], f"{az_deg[i]:.0f},{el_deg[i]:.0f}", fontsize=5.5, alpha=0.7)
    fig.colorbar(sc, ax=ax, shrink=0.9, pad=0.03, label='azimuth (deg)')
    base.savefig(fig, out_path)
    plt.close(fig)


def make_dataset_2d(Zflat: np.ndarray, AZ: np.ndarray, EL: np.ndarray, args, seed: int):
    D = int(args.D)
    emb = str(getattr(args, 'embedding', 'isonormal')).lower()

    if emb == 'isonormal':
        X0, _, _ = base.embed_to_D(Zflat, D=D, seed=seed, ambient_rot=bool(args.ambient_rot))
        X1, _ = base.rectify(X0, mode=args.rectify, shift_eps=float(args.shift_eps))
        X2, _ = base.normalize_rows(X1, mode=args.norm, eps=float(args.norm_eps), alpha=float(args.alpha))
        Xflat = np.maximum(0.0, X2)
    elif emb == 'rbf':
        Xflat = base.embed_rbf(Zflat, D, seed,
                               sigma=(float(args.rbf_sigma) if getattr(args, 'rbf_sigma', None) is not None else None),
                               center_std_scale=float(getattr(args, 'rbf_center_std_scale', 1.0)))
    elif emb == 'cosine_tuning':
        Xflat = base.embed_cosine_tuning(Zflat, D, seed, power=float(getattr(args, 'cosine_power', 1.0)))
    elif emb == 'softmax':
        Xflat = base.embed_softmax(Zflat, D, seed, beta=float(getattr(args, 'softmax_beta', 10.0)))
    elif emb == 'log_linear':
        Xflat = base.embed_log_linear(Zflat, D, seed,
                                      scale=float(getattr(args, 'log_linear_scale', 1.0)),
                                      baseline=float(getattr(args, 'log_linear_baseline', 0.1)))
    else:
        raise ValueError(f'Unknown embedding {emb!r}')

    Xgrid = Xflat.reshape(AZ.shape[0], AZ.shape[1], -1)
    area, g_aa, g_ee, g_ae = induced_metric_2d_grid(Xgrid, AZ[:, 0], EL[:, 0])
    D_input = base.compute_rdm(Xflat, metric=str(getattr(args, 'rdm_metric', 'correlation')))
    Y_input_mds = base.run_mds_2d(D_input)
    return Xflat, Xgrid, area, g_aa, g_ee, g_ae, D_input, Y_input_mds


def run_all(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    az_vals, el_vals, AZ, EL = build_az_el_grid(args.n_az, args.n_el, args.el_min, args.el_max)
    Zgrid = latent_ellipsoid(AZ, EL, float(args.a), float(args.b), float(args.c),
                             float(args.rot_x_deg), float(args.rot_y_deg), float(args.rot_z_deg))
    Zflat = Zgrid.reshape(-1, 3)
    az_flat = AZ.ravel()
    el_flat = EL.ravel()

    Xflat, Xgrid, area_in, *_rest, D_input, Y_input_mds = make_dataset_2d(Zflat, AZ, EL, args, int(args.seed))
    plot_metric_map(AZ, EL, area_in, out_dir / 'input_metric_area.png', 'Input metric area element')
    base.plot_rdm(D_input, out_dir / 'highD_input_rdm.png', title=f'High-D input RDM ({args.rdm_metric})')
    plot_mds2_labeled(Y_input_mds, az_flat, el_flat, out_dir / 'highD_input_mds2d.png',
                      title=f'High-D input MDS ({args.rdm_metric})', max_labels=int(args.max_mds_labels))

    np.savez(out_dir / 'ellipsoid_viewpoint_global.npz',
             az=az_flat, el=el_flat, Z=Zflat, X2pos=Xflat, area_in=area_in,
             D_input=D_input, Y_input_mds=Y_input_mds, cfg_json=json.dumps(vars(args)))

    methods = [m.strip() for m in str(args.methods).split(',') if m.strip()] or ['nmf_fro']
    n_runs = int(args.n_runs)
    base_seed = int(args.seed)

    width_cfg = base.WidthCfg(
        baseline_mode=str(getattr(args, 'width_baseline_mode', 'min')),
        baseline_q=float(getattr(args, 'width_baseline_q', 0.10)),
        tail_frac=float(getattr(args, 'width_tail_frac', 0.10)),
        smooth_sigma=float(getattr(args, 'width_smooth_sigma', 0.0)),
        upsample=int(getattr(args, 'width_upsample', 1)),
    )

    summary_rows = []
    for m_idx, m in enumerate(methods):
        method_dir = out_dir / f'method_{m}'
        method_dir.mkdir(parents=True, exist_ok=True)
        all_pref_az, all_pref_el = [], []
        all_width_az, all_width_el = [], []
        area_out_runs = []
        rep_R = None

        for run_idx in range(n_runs):
            run_seed = base_seed + run_idx
            run_rng = np.random.default_rng([base_seed + 12345, m_idx * 100_000, run_idx * 1000])
            rdir = method_dir / f'run_{run_idx:02d}'
            rdir.mkdir(parents=True, exist_ok=True)

            Xflat_run, Xgrid_run, area_in_run, *_rest2, D_input_run, Y_input_mds_run = make_dataset_2d(Zflat, AZ, EL, args, run_seed)
            res = base._dispatch_method(m, Xflat_run, args, run_seed=run_seed, run_rng=run_rng)
            R = base.choose_method_response(res, response_space=str(getattr(args, 'response_space', 'auto')),
                                            coef_infer_loss=str(getattr(args, 'coef_infer_loss', 'frob_nnls')))
            if rep_R is None:
                rep_R = R.copy()
            Rgrid = R.reshape(AZ.shape[0], AZ.shape[1], -1)
            area_out, *_ = induced_metric_2d_grid(Rgrid, az_vals, el_vals)
            area_out_runs.append(area_out)

            pref_az, pref_el, pref_norm = compute_preferred_direction_2d(az_flat, el_flat, R,
                                                                         baseline_mode=str(getattr(args, 'pref_baseline_mode', 'min')))
            widths = compute_conditional_widths_2d(az_vals, el_vals, R, pref_az, pref_el, width_cfg)
            width_az_prefel = widths['width_az_prefel']
            width_el_prefaz = widths['width_el_prefaz']
            all_pref_az.append(pref_az)
            all_pref_el.append(pref_el)
            all_width_az.append(width_az_prefel)
            all_width_el.append(width_el_prefaz)

            plot_pref_scatter_marginals(pref_az, pref_el, rdir / 'pref_scatter_run.png',
                                        title=f'{m} run {run_idx:02d}: preferred directions')
            plot_pref_scatter_marginals(pref_az, pref_el, rdir / 'pref_scatter_width_az_run.png',
                                        title=f'{m} run {run_idx:02d}: pref dir colored by az width',
                                        color=np.rad2deg(width_az_prefel), color_label='az width @ pref el (deg)')
            plot_pref_scatter_marginals(pref_az, pref_el, rdir / 'pref_scatter_width_el_run.png',
                                        title=f'{m} run {run_idx:02d}: pref dir colored by el width',
                                        color=np.rad2deg(width_el_prefaz), color_label='el width @ pref az (deg)')
            plot_width_hist_2d(width_az_prefel, rdir / 'width_az_at_prefel_hist.png',
                               title=f'{m} run {run_idx:02d}: azimuth width at preferred elevation',
                               xlabel='azimuth FWHM (deg)')
            plot_width_hist_2d(width_el_prefaz, rdir / 'width_el_at_prefaz_hist.png',
                               title=f'{m} run {run_idx:02d}: elevation width at preferred azimuth',
                               xlabel='elevation FWHM (deg)')
            plot_metric_map(AZ, EL, area_out, rdir / 'output_metric_area.png', f'{m} run {run_idx:02d}: output metric area')
            np.savez(rdir / 'method_outputs.npz', pref_az=pref_az, pref_el=pref_el,
                     width_az_prefel=width_az_prefel, width_el_prefaz=width_el_prefaz,
                     area_out=area_out, area_in=area_in_run, cfg_json=json.dumps(vars(args)))

        pref_az_all = np.concatenate(all_pref_az) if all_pref_az else np.array([])
        pref_el_all = np.concatenate(all_pref_el) if all_pref_el else np.array([])
        width_az_all = np.concatenate(all_width_az) if all_width_az else np.array([])
        width_el_all = np.concatenate(all_width_el) if all_width_el else np.array([])
        area_out_mean = np.mean(np.stack(area_out_runs, axis=0), axis=0) if area_out_runs else np.zeros_like(area_in)

        plot_pref_scatter_marginals(pref_az_all, pref_el_all, method_dir / 'pref_scatter_pooled.png',
                                    title=f'{m} pooled preferred directions')
        plot_pref_scatter_marginals(pref_az_all, pref_el_all, method_dir / 'pref_scatter_width_az_pooled.png',
                                    title=f'{m} pooled: pref dir colored by az width',
                                    color=np.rad2deg(width_az_all), color_label='az width @ pref el (deg)')
        plot_pref_scatter_marginals(pref_az_all, pref_el_all, method_dir / 'pref_scatter_width_el_pooled.png',
                                    title=f'{m} pooled: pref dir colored by el width',
                                    color=np.rad2deg(width_el_all), color_label='el width @ pref az (deg)')
        plot_width_hist_2d(width_az_all, method_dir / 'width_az_at_prefel_hist_pooled.png',
                           title=f'{m} pooled: azimuth width at preferred elevation',
                           xlabel='azimuth FWHM (deg)')
        plot_width_hist_2d(width_el_all, method_dir / 'width_el_at_prefaz_hist_pooled.png',
                           title=f'{m} pooled: elevation width at preferred azimuth',
                           xlabel='elevation FWHM (deg)')
        plot_metric_map(AZ, EL, area_out_mean, method_dir / 'output_metric_area_mean.png', f'{m}: mean output metric area')

        if rep_R is not None:
            D_resp = base.compute_rdm(rep_R, metric=str(getattr(args, 'rdm_metric', 'correlation')))
            Y_resp = base.run_mds_2d(D_resp)
            base.plot_rdm(D_resp, method_dir / 'response_rdm.png', title=f'{m} response RDM ({args.rdm_metric})')
            plot_mds2_labeled(Y_resp, az_flat, el_flat, method_dir / 'response_mds2d.png',
                              title=f'{m} response MDS', max_labels=int(args.max_mds_labels))

        summary_rows.append({'method': m, 'pref_az_all': pref_az_all, 'pref_el_all': pref_el_all, 'width_az_all': width_az_all, 'width_el_all': width_el_all, 'area_out_mean': area_out_mean})

    if len(summary_rows) > 0:
        n_methods = len(summary_rows)
        fig = plt.figure(figsize=(8.2 * n_methods, 11.2), constrained_layout=True)
        outer = fig.add_gridspec(3, n_methods, height_ratios=[6.0, 2.2, 2.2], wspace=0.18, hspace=0.18)
        for i, row in enumerate(summary_rows):
            sub = outer[0, i].subgridspec(2, 2, width_ratios=[4.6, 1.2], height_ratios=[1.2, 4.6], wspace=0.05, hspace=0.05)
            ax_top = fig.add_subplot(sub[0, 0])
            ax = fig.add_subplot(sub[1, 0], sharex=ax_top)
            ax_r = fig.add_subplot(sub[1, 1], sharey=ax)
            paz = row['pref_az_all']; pel = row['pref_el_all']
            waz = np.rad2deg(np.asarray(row['width_az_all'], float))
            wel = np.rad2deg(np.asarray(row['width_el_all'], float))
            ok = np.isfinite(paz) & np.isfinite(pel)
            paz = paz[ok] % 360.0; pel = pel[ok]
            ax.scatter(paz, pel, s=10, alpha=0.5)
            ax.set_title(row['method'], fontweight='bold')
            ax.set_xlabel('pref az (deg)')
            if i == 0:
                ax.set_ylabel('pref el (deg)')
            ax.set_xlim(0, 360); ax.set_ylim(-90, 90)
            ax.set_xticks([0, 90, 180, 270, 360]); ax.set_yticks([-90, -45, 0, 45, 90])
            ax.grid(alpha=0.25)
            ax_top.hist(paz, bins=np.linspace(0, 360, 17))
            if i == 0:
                ax_top.set_ylabel('count')
            ax_top.tick_params(axis='x', labelbottom=False)
            ax_r.hist(pel, bins=np.linspace(-90, 90, 9), orientation='horizontal')
            ax_r.tick_params(axis='y', labelleft=False)
            ax_r.set_xlabel('count')

            axw1 = fig.add_subplot(outer[1, i])
            axw1.hist(waz[np.isfinite(waz)], bins=36)
            axw1.set_title('az width @ pref el', fontsize=11)
            axw1.set_xlabel('deg')
            if i == 0:
                axw1.set_ylabel('# units')
            axw1.grid(alpha=0.2, linestyle=':')

            axw2 = fig.add_subplot(outer[2, i])
            axw2.hist(wel[np.isfinite(wel)], bins=36)
            axw2.set_title('el width @ pref az', fontsize=11)
            axw2.set_xlabel('deg')
            if i == 0:
                axw2.set_ylabel('# units')
            axw2.grid(alpha=0.2, linestyle=':')

        fig.suptitle('Preferred directions and conditional widths across methods on 2D ellipsoid manifold', y=1.01, fontsize=14, fontweight='bold')
        #base.savefig(fig, out_dir / 'FIG_pref_scatter_summary.png')
        base.savefig(fig, out_dir / 'FIG_pref_scatter_summary.svg')
        plt.close(fig)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--n_az', type=int, default=40)
    ap.add_argument('--n_el', type=int, default=40)
    ap.add_argument('--el_min', type=float, default=-90.0)
    ap.add_argument('--el_max', type=float, default=90.0)
    ap.add_argument('--a', type=float, default=1.2)
    ap.add_argument('--b', type=float, default=0.9)
    ap.add_argument('--c', type=float, default=0.6)
    ap.add_argument('--rot_x_deg', type=float, default=0.0)
    ap.add_argument('--rot_y_deg', type=float, default=0.0)
    ap.add_argument('--rot_z_deg', type=float, default=0.0)
    ap.add_argument('--D', type=int, default=1048)
    ap.add_argument('--seed', type=int, default=374)
    ap.add_argument('--n_runs', type=int, default=5)
    ap.add_argument('--ambient_rot', action='store_true')
    ap.add_argument('--embedding', type=str, default='isonormal', choices=['isonormal','rbf','cosine_tuning','softmax','log_linear'])
    ap.add_argument('--rectify', type=str, default='relu', choices=['none','shift','relu','softplus'])
    ap.add_argument('--shift_eps', type=float, default=1e-3)
    ap.add_argument('--norm', type=str, default='row_l2', choices=['none','row_l2','row_l1','divisive_mean','divisive_sum'])
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--norm_eps', type=float, default=1e-6)
    ap.add_argument('--rbf_center_std_scale', type=float, default=1.0)
    ap.add_argument('--cosine_power', type=float, default=1.0)
    ap.add_argument('--softmax_beta', type=float, default=10.0)
    ap.add_argument('--log_linear_scale', type=float, default=1.0)
    ap.add_argument('--log_linear_baseline', type=float, default=0.1)
    ap.add_argument('--methods', type=str, default='nmf_fro,nmf_sparse,nnls_random,nn_pca')
    ap.add_argument('--K', type=int, default=64)
    ap.add_argument('--max_iter', type=int, default=1000)
    ap.add_argument('--l1_ratio', type=float, default=0.2)
    ap.add_argument('--alpha_W', type=float, default=0.0)
    ap.add_argument('--alpha_H', type=str, default='same')
    ap.add_argument('--n_random_rays', type=int, default=5000)
    ap.add_argument('--random_ray_kind', type=str, default='absnormal', choices=['absnormal','uniform','dirichlet'])
    ap.add_argument('--dirichlet_alpha', type=float, default=1.0)
    ap.add_argument('--rbf_sigma', type=float, default=None)
    ap.add_argument('--response_space', type=str, default='auto', choices=['auto','coef','proj','infer'])
    ap.add_argument('--coef_infer_loss', type=str, default='frob_nnls', choices=['frob_nnls','kl_mu','is_mu'])
    ap.add_argument('--coef_infer_mu_iters', type=int, default=200)
    ap.add_argument('--coef_infer_eps', type=float, default=1e-9)
    ap.add_argument('--save_all_inferred', action='store_true')
    ap.add_argument('--infer_methods_scope', type=str, default='nnls', choices=['nnls','all'])
    ap.add_argument('--rdm_metric', type=str, default='euclidean', choices=['euclidean','cosine','correlation'])
    ap.add_argument('--ica_var_threshold', type=float, default=0.99)
    ap.add_argument('--ica_n_components', type=int, default=None)
    ap.add_argument('--ica_fill_mode', type=str, default='subspace_random', choices=['subspace_random','pca_subspace','zeros'])
    ap.add_argument('--width_baseline_mode', type=str, default='min', choices=['min','percentile','tailmean'])
    ap.add_argument('--width_baseline_q', type=float, default=0.10)
    ap.add_argument('--width_tail_frac', type=float, default=0.10)
    ap.add_argument('--width_smooth_sigma', type=float, default=0.0)
    ap.add_argument('--width_upsample', type=int, default=1)
    ap.add_argument('--pref_baseline_mode', type=str, default='min')
    ap.add_argument('--max_mds_labels', type=int, default=0)
    args = ap.parse_args()
    if str(args.alpha_H).lower() == 'same':
        args.alpha_H = float(args.alpha_W)
    return args


def main():
    args = parse_args()
    run_all(args)


if __name__ == '__main__':
    main()
