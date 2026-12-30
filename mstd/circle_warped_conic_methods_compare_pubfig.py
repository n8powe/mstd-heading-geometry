#!/usr/bin/env python3
"""ellipse_conic_methods_compare.py

Ellipse or warped-circle conic/orthant geometry + tuning-space analysis.

What this adds vs the earlier ellipse script
-------------------------------------------
In addition to the cone/angle diagnostics, this script compares "NMF-like" methods
that can yield different tuning spaces:

  - NMF (Frobenius), NMF (KL), NMF (Itakura–Saito)
  - Sparse NMF (L1 regularization via sklearn's alpha/l1_ratio)
  - NNLS with a *random* nonnegative dictionary (geometry-only control)
  - NNLS + row-sum=1 normalization (convex-code cousin)
  - KMeans prototypes + RBF responses (prototype/clustering cousin)
  - ICA (signed) + ReLU (nonnegative-code cousin)

It also makes it easy to test "shift-to-first-quadrant" vs ReLU, and different
normalizations before factorization.

Outputs
-------
Writes global diagnostics into --out_dir, and per-method subfolders:
  out_dir/
    conic_stats_vs_theta.png
    mt_metric_pre_post.png
    argmax_dimension_hist.png
    argmax_vs_theta.png
    manifolds_rdm_mds.(png/pdf/svg)
    compare_pref_hist.png
    manifold_conic_viewpoint_global.npz
    method_<name>/...

Example
-------
python ellipse_conic_methods_compare3_pubfig_v1.py --out_dir manifold_methods_embeddings_pub ^
  --rectify relu --norm divisive_mean --embedding isonormal ^
  --methods nmf_fro,nmf_sparse,nnls_random,nn_pca ^
  --K 64 --n_runs 10 --n_random_rays 5000
"""

from __future__ import annotations

import argparse
import json
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import NMF, FastICA
from sklearn.cluster import KMeans

from scipy.optimize import nnls, lsq_linear
from scipy.stats import spearmanr, pearsonr

# ----------------------------- small utilities -----------------------------

def rot2(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]], float)


def qr_orthonormal_columns(rng: np.random.Generator, D: int, d: int) -> np.ndarray:
    M = rng.normal(size=(D, d))
    Q, _ = np.linalg.qr(M)
    return Q[:, :d]


def random_orthogonal(rng: np.random.Generator, D: int) -> np.ndarray:
    M = rng.normal(size=(D, D))
    Q, _ = np.linalg.qr(M)
    return Q


def finite_diff_periodic(arr: np.ndarray, step: float, axis: int = 0) -> np.ndarray:
    return (np.roll(arr, -1, axis=axis) - np.roll(arr, 1, axis=axis)) / (2.0 * step)


def pca2_with_basis(X: np.ndarray, components: Optional[np.ndarray] = None,
                   mean: Optional[np.ndarray] = None,
                   center: bool = True):
    X = np.asarray(X, float)
    if components is None or mean is None:
        mu = X.mean(axis=0, keepdims=True)
        Xc = X - mu
        C = (Xc.T @ Xc) / max(1, (Xc.shape[0] - 1))
        evals, evecs = np.linalg.eigh(C)
        order = np.argsort(evals)[::-1]
        V2 = evecs[:, order[:2]]
        Y = Xc @ V2
        return Y, V2, mu.squeeze(0)

    V2 = np.asarray(components)
    mu = np.asarray(mean)
    if mu.ndim == 1:
        mu = mu[None, :]
    if center:
        return (X - mu) @ V2
    return X @ V2


# ----------------------------- manifold + preprocessing -----------------------------

def latent_ellipse(theta: np.ndarray, a: float, b: float, rot_deg: float) -> np.ndarray:
    Z = np.stack([a * np.cos(theta), b * np.sin(theta)], axis=1)
    R = rot2(np.deg2rad(rot_deg))
    return Z @ R.T


def warp_angle(theta_uniform: np.ndarray,
               mode: str = "sinusoid",
               warp_amp: float = 0.35,
               warp_freq: int = 2,
               warp_phase_deg: float = 0.0,
               power_compress: float = 2.0,
               density_mix: float = 0.6,
               eps: float = 1e-12) -> np.ndarray:
    """
    Build a strictly monotone periodic map from a uniform latent parameter to a
    nonuniform geometric angle on a circle.

    The circle geometry is unchanged; only the spacing of sampled points around
    the ring changes.
    """
    t = np.asarray(theta_uniform, float)
    if t.ndim != 1 or t.size < 4:
        raise ValueError("theta_uniform must be a 1D periodic grid with at least 4 points")

    mode = str(mode).lower()
    phase = np.deg2rad(float(warp_phase_deg))
    dt = float(t[1] - t[0])

    if mode == "none":
        phi = t.copy()

    elif mode == "sinusoid":
        # Local density rho(t) = 1 + a cos(k t + phase), with positivity enforced.
        a = float(warp_amp)
        k = max(1, int(warp_freq))
        max_a = 0.95
        a = float(np.clip(a, -max_a, max_a))
        rho = 1.0 + a * np.cos(k * t + phase)
        rho = np.maximum(rho, 1e-4)
        phi = np.cumsum(rho) * dt
        phi -= phi[0]
        phi *= (2.0 * np.pi) / (phi[-1] + dt * rho[-1] + eps)

    elif mode == "density":
        # Sharper density modulation than the sinusoid mode.
        a = float(np.clip(warp_amp, 0.0, 0.98))
        k = max(1, int(warp_freq))
        mix = float(np.clip(density_mix, 0.0, 1.0))
        rho = (1.0 - mix) + mix * (1.0 + a * np.cos(k * t + phase))**2
        rho = np.maximum(rho, 1e-4)
        phi = np.cumsum(rho) * dt
        phi -= phi[0]
        phi *= (2.0 * np.pi) / (phi[-1] + dt * rho[-1] + eps)

    elif mode == "power":
        # Symmetric compression around one angle and expansion opposite it.
        p = max(float(power_compress), 1e-3)
        u = ((t + phase) % (2.0 * np.pi)) / (2.0 * np.pi)
        rho = (u * (1.0 - u) + 0.08)**(-0.5 * (p - 1.0))
        rho = np.maximum(rho, 1e-4)
        phi = np.cumsum(rho) * dt
        phi -= phi[0]
        phi *= (2.0 * np.pi) / (phi[-1] + dt * rho[-1] + eps)

    else:
        raise ValueError("warp_mode must be none|sinusoid|density|power")

    phi = np.unwrap(phi)
    phi -= phi[0]
    phi = np.mod(phi, 2.0 * np.pi)
    return phi


def latent_circle_warped(theta_uniform: np.ndarray,
                         radius: float = 1.0,
                         circle_rot_deg: float = 0.0,
                         warp_mode: str = "sinusoid",
                         warp_amp: float = 0.35,
                         warp_freq: int = 2,
                         warp_phase_deg: float = 0.0,
                         power_compress: float = 2.0,
                         density_mix: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
    """
    Geometric circle with nonuniform point spacing around the ring.

    Returns
    -------
    Z : (A, 2)
        Points lying exactly on a circle in latent space.
    phi : (A,)
        Geometric angle corresponding to each sample.
    """
    phi = warp_angle(
        theta_uniform,
        mode=warp_mode,
        warp_amp=warp_amp,
        warp_freq=warp_freq,
        warp_phase_deg=warp_phase_deg,
        power_compress=power_compress,
        density_mix=density_mix,
    )
    Z = np.stack([radius * np.cos(phi), radius * np.sin(phi)], axis=1)
    R = rot2(np.deg2rad(circle_rot_deg))
    return Z @ R.T, phi


def embed_to_D(Z: np.ndarray, D: int, seed: int, ambient_rot: bool) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    rng = np.random.default_rng(seed)
    Q = qr_orthonormal_columns(rng, D, Z.shape[1])
    X0 = Z @ Q.T
    O = None
    if ambient_rot:
        O = random_orthogonal(rng, D)
        X0 = X0 @ O.T
    return X0, Q, O


def rectify(X: np.ndarray, mode: str, shift_eps: float = 1e-3) -> Tuple[np.ndarray, Dict]:
    mode = str(mode).lower()
    X = np.asarray(X, float)
    if mode == "none":
        return X, {"rectify": mode, "shift": 0.0}
    if mode == "shift":
        s = float(-X.min() + shift_eps)
        return X + s, {"rectify": mode, "shift": s}
    if mode == "relu":
        return np.maximum(0.0, X), {"rectify": mode, "shift": 0.0}
    if mode == "softplus":
        Y = np.log1p(np.exp(-np.abs(X))) + np.maximum(X, 0.0)
        return Y, {"rectify": mode, "shift": 0.0}
    raise ValueError("rectify must be none|shift|relu|softplus")


def normalize_rows(X: np.ndarray, mode: str, eps: float = 1e-6, alpha: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    mode = str(mode).lower()
    X = np.asarray(X, float)
    if mode in ("none", ""):
        return X, np.ones(X.shape[0], float)
    if mode == "row_l2":
        denom = np.sqrt(np.sum(X * X, axis=1)) + eps
        return X / denom[:, None], denom
    if mode == "row_l1":
        denom = np.sum(np.abs(X), axis=1) + eps
        return X / denom[:, None], denom
    if mode == "divisive_mean":
        denom = eps + alpha * np.mean(X, axis=1)
        return X / denom[:, None], denom
    if mode == "divisive_sum":
        denom = eps + alpha * np.sum(X, axis=1)
        return X / denom[:, None], denom
    raise ValueError("norm must be none|row_l2|row_l1|divisive_mean|divisive_sum")


def induced_metric_1d(X: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Periodic central-difference metric supporting nonuniform theta spacing."""
    X = np.asarray(X, float)
    theta = np.asarray(theta, float)
    if X.shape[0] != theta.shape[0]:
        raise ValueError("X and theta must agree along axis 0")
    if theta.ndim != 1 or theta.size < 4:
        raise ValueError("theta must be a 1D periodic grid with at least 4 samples")

    th = np.unwrap(theta)
    Xp = np.roll(X, -1, axis=0)
    Xm = np.roll(X,  1, axis=0)
    th_p = np.roll(th, -1)
    th_m = np.roll(th,  1)

    th_p[-1] += 2.0 * np.pi
    th_m[0]  -= 2.0 * np.pi

    dth = (th_p - th_m)[:, None]
    dX = (Xp - Xm) / np.maximum(dth, 1e-12)
    return np.sum(dX * dX, axis=1)


# ----------------------------- alternative embeddings -----------------------------
# These functions take Z (A,2), D, seed plus kwargs and return X2pos (A,D)
# nonneg directly -- no further rectify/norm is applied.
# The original isonormal pipeline remains the default (--embedding isonormal).

def embed_rbf(Z, D, seed, sigma=None, center_std_scale=1.0):
    """RBF embedding: D Gaussian bumps centred at random latent-space points.

    Centers ~ N(0, center_std_scale * std(Z)).  sigma defaults to the median
    inter-centre distance.

    Geometric properties
    - Always nonneg; amplitude encodes proximity to centre, not just direction
    - Sparsity set by sigma: small sigma -> sparse; large sigma -> dense
    - Per-row amplitude variation is genuine signal (no baseline offset problem)
    - Compatible with KL and Frobenius losses without mismatch
    """
    rng = np.random.default_rng(seed)
    z_std = float(np.std(Z)) * float(center_std_scale)
    centers = rng.normal(0.0, z_std, size=(D, Z.shape[1]))
    diff = Z[:, None, :] - centers[None, :, :]
    d2 = np.sum(diff * diff, axis=2)
    if sigma is None:
        dd = centers[:, None, :] - centers[None, :, :]
        pd2 = np.sum(dd * dd, axis=2)
        pos = pd2[pd2 > 0]
        sigma = float(np.sqrt(np.median(pos))) if pos.size > 0 else 1.0
        sigma = max(sigma, 1e-6)
    return np.exp(-d2 / (2.0 * sigma * sigma))


def embed_cosine_tuning(Z, D, seed, power=1.0):
    """Half-rectified cosine tuning to random preferred directions in Z-space.

    Response_d(i) = max(0, Z_i dot phi_d)^power  where phi_d is a random
    unit vector in 2D.

    Geometric properties
    - power=1: 50% sparsity, cosine-shaped tuning curves
    - power>1: sharpened narrower tuning, higher sparsity
    - Amplitude reflects direction AND magnitude of Z (aspect ratio matters)
    - No row normalisation: preserves per-row amplitude as signal
    - Direct analogue of isonormal+relu but without the near-uniform baseline
    """
    rng = np.random.default_rng(seed)
    phi_a = rng.uniform(0.0, 2.0 * np.pi, size=D)
    phi = np.stack([np.cos(phi_a), np.sin(phi_a)], axis=1)
    proj = Z @ phi.T
    return np.maximum(0.0, proj) ** float(power)


def embed_softmax(Z, D, seed, beta=10.0):
    """Linear projection followed by softmax normalisation (rows sum to 1).

    beta is the inverse temperature controlling sparsity: high beta -> peaked
    single-mode tuning; low beta -> near-uniform (no signal).

    Geometric properties
    - Rows sum to 1 (compositional/simplex representation)
    - Exact assumed generative model for NMF-KL reconstruction loss
    - Breaks the isonormal near-constant baseline: softmax amplifies the
      dominant dimension and suppresses others even for small projections
    - Not appropriate for Frobenius/IS losses which assume additive noise
    """
    rng = np.random.default_rng(seed)
    Q = qr_orthonormal_columns(rng, D, Z.shape[1])
    X0 = Z @ Q.T
    Xs = float(beta) * X0
    Xs -= Xs.max(axis=1, keepdims=True)
    E = np.exp(Xs)
    return E / (E.sum(axis=1, keepdims=True) + 1e-30)


def embed_log_linear(Z, D, seed, scale=1.0, baseline=0.1):
    """Log-linear embedding: X[i,d] = baseline + exp(W_d dot z_i).

    W_d ~ N(0, scale/sqrt(2)).  baseline prevents exact zeros.

    Geometric properties
    - Always strictly positive
    - log(X - baseline) recovers the linear projection: isometric in log-space
    - Exact generative model for which KL is the correct loss (Poisson LL)
    - scale controls dynamic range: large scale -> high response contrast
    - Per-row amplitude varies (unlike softmax, no sum-to-1 constraint)
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, float(scale) / np.sqrt(float(Z.shape[1])),
                   size=(D, Z.shape[1]))
    return float(baseline) + np.exp(Z @ W.T)


# ----------------------------- conic stats -----------------------------

def hoyer_sparsity(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, float)
    D = len(x)
    l1 = float(np.sum(np.abs(x)))
    l2 = float(np.sqrt(np.sum(x * x)) + eps)
    return (np.sqrt(D) - (l1 / l2)) / (np.sqrt(D) - 1.0 + eps)


def entropy_simplex(x: np.ndarray, eps: float = 1e-12) -> float:
    x = np.maximum(np.asarray(x, float), 0.0)
    p = x / (float(np.sum(x)) + eps)
    H = float(-np.sum(p * np.log(p + eps)))
    return H / (np.log(len(p)) + eps)


def conic_stats(X: np.ndarray, tau_rel: float = 0.05, eps: float = 1e-12) -> Dict[str, np.ndarray]:
    X = np.asarray(X, float)
    N, D = X.shape
    u = np.ones(D, float)
    u /= (np.linalg.norm(u) + eps)

    l2 = np.sqrt(np.sum(X * X, axis=1)) + eps
    Xhat = X / l2[:, None]

    cos_diag = np.clip(np.sum(Xhat * u[None, :], axis=1), -1.0, 1.0)
    ang_diag = np.arccos(cos_diag)

    s = np.sum(X, axis=1) + eps
    max_over_sum = np.max(X, axis=1) / s
    mean = np.mean(X, axis=1) + eps
    min_over_mean = np.min(X, axis=1) / mean

    thresh = tau_rel * mean
    support_frac = np.mean(X > thresh[:, None], axis=1)

    hoy = np.array([hoyer_sparsity(X[i], eps=eps) for i in range(N)])
    ent = np.array([entropy_simplex(X[i], eps=eps) for i in range(N)])
    argm = np.argmax(X, axis=1).astype(int)

    return {
        "angle_to_diag": ang_diag,
        "cos_to_diag": cos_diag,
        "hoyer": hoy,
        "entropy": ent,
        "max_over_sum": max_over_sum,
        "min_over_mean": min_over_mean,
        "support_frac": support_frac,
        "argmax": argm,
        "tau_rel": np.array([tau_rel], float),
    }


# ----------------------------- tuning metrics -----------------------------

@dataclass
class WidthCfg:
    baseline_mode: str = "tailmean"
    baseline_q: float = 0.1
    tail_frac: float = 0.2
    smooth_sigma: float = 1.0
    upsample: int = 4


def circular_pref(theta: np.ndarray, r: np.ndarray, eps: float = 1e-12) -> float:
    w = np.maximum(np.asarray(r, float), 0.0)
    if float(np.sum(w)) <= eps:
        return float("nan")
    z = np.sum(w * np.exp(1j * theta)) / (np.sum(w) + eps)
    return float(np.angle(z) % (2 * np.pi))


def circular_hti(theta: np.ndarray, r: np.ndarray, eps: float = 1e-12) -> float:
    w = np.maximum(np.asarray(r, float), 0.0)
    if float(np.sum(w)) <= eps:
        return float("nan")
    z = np.sum(w * np.exp(1j * theta)) / (np.sum(w) + eps)
    return float(1.0 - np.abs(z))


def gaussian_kernel_1d(sigma: float, radius: Optional[int] = None) -> np.ndarray:
    if sigma <= 0:
        return np.array([1.0])
    if radius is None:
        radius = int(np.ceil(3.0 * sigma))
    x = np.arange(-radius, radius + 1)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    k /= np.sum(k)
    return k


def smooth_circular_gauss(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.asarray(x, float)
    k = gaussian_kernel_1d(sigma)
    pad = len(k) // 2
    x = np.asarray(x, float)
    x_ext = np.concatenate([x[-pad:], x, x[:pad]])
    y = np.convolve(x_ext, k, mode="valid")
    return y[: len(x)]


def periodic_upsample(theta: np.ndarray, r: np.ndarray, upsample: int) -> Tuple[np.ndarray, np.ndarray]:
    if upsample <= 1:
        return theta, r
    T = len(theta)
    period = 2 * np.pi
    theta_ext = np.concatenate([theta, theta[:1] + period])
    theta_hi = np.linspace(0, period, T * upsample, endpoint=False)
    if r.ndim == 1:
        r_ext = np.concatenate([r, r[:1]])
        r_hi = np.interp(theta_hi, theta_ext, r_ext)
        return theta_hi, r_hi
    out = np.zeros((len(theta_hi), r.shape[1]), float)
    for k in range(r.shape[1]):
        r_ext = np.concatenate([r[:, k], r[:1, k]])
        out[:, k] = np.interp(theta_hi, theta_ext, r_ext)
    return theta_hi, out


def fwhm_circular(theta: np.ndarray, r: np.ndarray, cfg: WidthCfg) -> float:
    r = np.asarray(r, float)
    if cfg.smooth_sigma and cfg.smooth_sigma > 0:
        r = smooth_circular_gauss(r, cfg.smooth_sigma)
    theta_hi, r_hi = periodic_upsample(theta, r, upsample=max(1, int(cfg.upsample)))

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
        return float("nan")

    half = 0.5 * peak
    T = len(t)
    pk = int(np.argmax(t))

    left = pk
    while t[left] >= half:
        left = (left - 1) % T
        if left == pk:
            return 2 * np.pi

    right = pk
    while t[right] >= half:
        right = (right + 1) % T
        if right == pk:
            return 2 * np.pi

    l = (left + 1) % T
    rix = (right - 1) % T
    if rix >= l:
        width_idx = rix - l
    else:
        width_idx = (T - l) + rix

    dth = float(theta_hi[1] - theta_hi[0])
    return float(width_idx * dth)


def compute_tuning(theta: np.ndarray, R: np.ndarray, width_cfg: WidthCfg) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    A, K = R.shape
    pref = np.zeros(K, float)
    hti = np.zeros(K, float)
    width = np.zeros(K, float)
    for k in range(K):
        r = R[:, k]
        pref[k] = circular_pref(theta, r)
        hti[k] = circular_hti(theta, r)
        width[k] = fwhm_circular(theta, r, width_cfg)
        
    return pref, hti, width


# ----------------------------- rays & random controls -----------------------------

def l2_normalize_rows(M: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    M = np.asarray(M, float)
    return M / (np.linalg.norm(M, axis=1, keepdims=True) + eps)


def cosine_proximity_curves(X: np.ndarray, rays: np.ndarray, eps: float = 1e-12):
    Xh = l2_normalize_rows(X, eps=eps)
    Rh = l2_normalize_rows(rays, eps=eps)
    cos = np.clip(Xh @ Rh.T, -1.0, 1.0)
    pref_idx = np.argmax(cos, axis=0).astype(int)
    max_cos = np.max(cos, axis=0)
    return cos, pref_idx, max_cos


def sample_random_rays(rng: np.random.Generator, M: int, D: int, kind: str = "absnormal", dirichlet_alpha: float = 1.0):
    kind = str(kind).lower()
    if kind == "absnormal":
        V = np.abs(rng.normal(size=(M, D)))
    elif kind == "uniform":
        V = rng.random(size=(M, D))
    elif kind == "dirichlet":
        a = max(float(dirichlet_alpha), 1e-6)
        V = rng.dirichlet(alpha=np.full(D, a, float), size=M)
    else:
        raise ValueError("random_ray_kind must be absnormal|uniform|dirichlet")
    return l2_normalize_rows(V)


from pathlib import Path
import matplotlib.pyplot as plt

def savefig(fig, path: Path, dpi: int = 300, bbox_inches: str = "tight"):
    """
    Save a figure. If `path` has a suffix, save exactly that file.
    If `path` has no suffix, save .png + .pdf + .svg using the base name.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.suffix.lower() in {".png", ".pdf", ".svg"}:
        if path.suffix.lower() == ".png":
            fig.savefig(path, dpi=dpi, bbox_inches=bbox_inches)
        else:
            fig.savefig(path, bbox_inches=bbox_inches)
        return

    # no suffix -> save 3 formats
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches=bbox_inches)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches=bbox_inches)
    fig.savefig(path.with_suffix(".svg"), bbox_inches=bbox_inches)


def plot_conic_stats(theta: np.ndarray, stats: Dict[str, np.ndarray], out_path: Path, title: str = ""):
    th_deg = np.rad2deg(theta) % 360.0
    fig, axes = plt.subplots(3, 2, figsize=(12, 10))
    axes = axes.ravel()

    axes[0].plot(th_deg, np.rad2deg(stats["angle_to_diag"]))
    axes[0].set_title("Angle to diagonal (deg)")
    axes[1].plot(th_deg, stats["cos_to_diag"])
    axes[1].set_title("Cosine to diagonal")
    axes[2].plot(th_deg, stats["hoyer"])
    axes[2].set_title("Hoyer sparsity")
    axes[3].plot(th_deg, stats["entropy"])
    axes[3].set_title("Simplex entropy (normalized)")
    axes[4].plot(th_deg, stats["max_over_sum"])
    axes[4].set_title("max(x)/sum(x)")
    axes[5].plot(th_deg, stats["support_frac"])
    axes[5].set_title(f"Support frac > tau*mean (tau={float(stats['tau_rel'][0]):.2f})")

    for ax in axes:
        ax.set_xlabel("θ (deg)")
        ax.grid(alpha=0.2, linestyle=":")

    if title:
        fig.suptitle(title, y=0.995)
    fig.tight_layout()
    savefig(fig, out_path)


def plot_metric(theta: np.ndarray, G_pre: np.ndarray, G_post: np.ndarray, out_path: Path, title: str = ""):
    th_deg = np.rad2deg(theta) % 360.0
    fig, ax = plt.subplots(1, 1, figsize=(10, 4.0))
    ax.plot(th_deg, G_pre, label="pre")
    ax.plot(th_deg, G_post, label="post")
    ax.set_xlabel("θ (deg)")
    ax.set_ylabel(r"$||dX/d\theta||^2$")
    ax.set_title(title if title else "Induced MT metric")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")


def plot_manifold_metric_comparison(
    theta: np.ndarray,
    G_in: np.ndarray,
    G_out: np.ndarray,
    out_path: Path,
    title: str = "",
    pref: Optional[np.ndarray] = None,
    width: Optional[np.ndarray] = None,
    n_bins: int = 18,
) -> None:
    """
    Six-panel figure showing how a map transforms manifold metric and Fisher-style quantities.

    Panels 1–3: existing metric/ratio/arc-length plots.
    Panels 4–6 (if pref & width are provided):
      4) Fisher-style FI along theta (proportional to G_out under constant noise)
      5) Reparameterized FI using two Jacobians:
           - from fisher metric (G_out)
           - from input manifold metric (G_in)
      6) Widths re-expressed in those reparameterized coordinates (binned mean vs preferred coord)
    """
    th_deg = np.rad2deg(theta) % 360.0
    theta = np.asarray(theta, float)
    G_in  = np.asarray(G_in,  float)
    G_out = np.asarray(G_out, float)

    eps = 1e-30
    dth = float(theta[1] - theta[0])

    # ---------- existing quantities ----------
    G_in_n  = G_in  / (np.nanmax(G_in)  + eps)
    G_out_n = G_out / (np.nanmax(G_out) + eps)
    ratio   = G_out / (G_in + eps)

    # Cumulative arc-length maps (use sqrt(metric))
    al_in  = np.cumsum(np.sqrt(np.maximum(G_in,  0.0))) * dth
    al_out = np.cumsum(np.sqrt(np.maximum(G_out, 0.0))) * dth
    al_in  = al_in  / (al_in[-1]  + eps)
    al_out = al_out / (al_out[-1] + eps)

    # ---------- helpers: reparameterizations ----------
    def _reparam_from_metric(G: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build a new coordinate phi(theta) with uniform arc-length under metric G:
          dphi/dtheta ∝ sqrt(G)
        Returns:
          phi (same length as theta), and dphi_dtheta (same length).
        """
        s = np.sqrt(np.maximum(G, 0.0))  # ds/dtheta
        total = float(np.sum(s) * dth) + eps
        scale = (2.0 * np.pi) / total
        dphi_dtheta = scale * s
        phi = np.cumsum(dphi_dtheta) * dth
        # shift to start at 0 and wrap to [0,2pi)
        phi = (phi - phi[0]) % (2.0 * np.pi)
        return phi, dphi_dtheta

    # Fisher-style FI curve in theta (constant-noise proxy)
    FI_theta = np.maximum(G_out, 0.0)

    # Reparameterizations:
    phi_fi,  dphi_dth  = _reparam_from_metric(FI_theta)        # Fisher-metric coordinate
    psi_in,  dpsi_dth  = _reparam_from_metric(np.maximum(G_in, 0.0))  # input-manifold coordinate

    # Reparameterized FI:
    # If coordinate is u(theta), then FI_u(u) = FI_theta(theta) * (dtheta/du)^2
    FI_phi = FI_theta / (dphi_dth**2 + eps)
    FI_psi = FI_theta / (dpsi_dth**2 + eps)

    # ---------- figure layout ----------
    want_extra = (pref is not None) and (width is not None)

    if want_extra:
        fig, axes = plt.subplots(1, 6, figsize=(27.0, 4.2))
    else:
        fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.0))
    axes = np.atleast_1d(axes)

    # Panel 1 — metric shapes
    axes[0].plot(th_deg, G_in_n,  label=r"$G_{in}$ (norm)", linewidth=1.8)
    axes[0].plot(th_deg, G_out_n, label=r"$G_{out}$ (norm)", linewidth=1.8, linestyle="--")
    axes[0].set_xlabel("θ (deg)")
    axes[0].set_ylabel("normalised metric")
    axes[0].set_title("Metric shape: in vs out")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].grid(alpha=0.2, linestyle=":")

    # Panel 2 — ratio
    axes[1].plot(th_deg, ratio, linewidth=1.8)
    axes[1].axhline(float(np.nanmean(ratio)), color="0.5", linestyle=":", linewidth=1.0,
                    label=f"mean = {np.nanmean(ratio):.2f}")
    axes[1].set_xlabel("θ (deg)")
    axes[1].set_ylabel(r"$G_{out}(\theta)\,/\,G_{in}(\theta)$")
    axes[1].set_title("Local magnification ratio")
    axes[1].legend(frameon=False, fontsize=9)
    axes[1].grid(alpha=0.2, linestyle=":")

    # Panel 3 — cumulative arc-length comparison
    axes[2].plot(al_in, al_out, linewidth=1.8)
    axes[2].plot([0, 1], [0, 1], "k--", linewidth=1.0, alpha=0.5, label="identity")
    axes[2].set_xlabel("cumulative arc-length in")
    axes[2].set_ylabel("cumulative arc-length out")
    axes[2].set_title("Arc-length preservation")
    axes[2].set_aspect("equal", "box")
    axes[2].legend(frameon=False, fontsize=9)
    axes[2].grid(alpha=0.2, linestyle=":")

    if want_extra:
        # Panel 4 — FI across theta (proxy)
        axes[3].plot(th_deg, FI_theta, linewidth=1.8)
        axes[3].set_xlabel("θ (deg)")
        axes[3].set_ylabel("FI (arb.)")
        axes[3].set_title("Fisher-style FI in θ")
        axes[3].grid(alpha=0.2, linestyle=":")

        # Panel 5 — reparameterized FI (two Jacobians)
        axes[4].plot(th_deg, FI_phi / (np.nanmax(FI_phi) + eps), linewidth=1.8, label="reparam by FI metric")
        axes[4].plot(th_deg, FI_psi / (np.nanmax(FI_psi) + eps), linewidth=1.8, linestyle="--", label="reparam by input metric")
        axes[4].set_xlabel("θ (deg) (shown in original order)")
        axes[4].set_ylabel("reparam FI (norm)")
        axes[4].set_title("Reparameterized FI")
        axes[4].legend(frameon=False, fontsize=8)
        axes[4].grid(alpha=0.2, linestyle=":")

        # Panel 6 — widths in reparameterized coordinates (binned mean)
        pref = (np.asarray(pref, float) % (2.0*np.pi))
        width = np.asarray(width, float)

        # nearest index for each pref on theta grid
        # (theta is uniform grid, so nearest is fine)
        pref_idx = np.array([int(np.argmin(np.abs(np.angle(np.exp(1j*(theta - p)))))) for p in pref], dtype=int)

        # width transforms: width_u ≈ width_theta * (du/dtheta) at the preferred angle
        width_phi = width * dphi_dth[pref_idx]
        width_psi = width * dpsi_dth[pref_idx]

        pref_phi = phi_fi[pref_idx]
        pref_psi = psi_in[pref_idx]

        # convert to degrees for readability
        pref_phi_deg = np.rad2deg(pref_phi) % 360.0
        pref_psi_deg = np.rad2deg(pref_psi) % 360.0
        width_phi_deg = np.rad2deg(width_phi)
        width_psi_deg = np.rad2deg(width_psi)

        def _bin_mean(x_deg, y_deg, n_bins):
            edges = np.linspace(0, 360, n_bins + 1)
            centers = 0.5*(edges[:-1] + edges[1:])
            mean = np.full(n_bins, np.nan)
            for i in range(n_bins):
                m = (x_deg >= edges[i]) & (x_deg < edges[i+1]) & np.isfinite(y_deg) & np.isfinite(x_deg)
                if np.sum(m) >= 2:
                    mean[i] = float(np.mean(y_deg[m]))
            return centers, mean

        c1, m1 = _bin_mean(pref_phi_deg, width_phi_deg, n_bins)
        c2, m2 = _bin_mean(pref_psi_deg, width_psi_deg, n_bins)

        axes[5].plot(c1, m1, linewidth=2.0, label="width in FI-reparam coord")
        axes[5].plot(c2, m2, linewidth=2.0, linestyle="--", label="width in input-reparam coord")
        axes[5].set_xlabel("preferred coordinate (deg)")
        axes[5].set_ylabel("FWHM width (deg in new coord)")
        axes[5].set_title("Widths in reparameterized spaces")
        axes[5].legend(frameon=False, fontsize=8)
        axes[5].grid(alpha=0.2, linestyle=":")

    if title:
        fig.suptitle(title, y=1.05, fontsize=10)

    fig.tight_layout()
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)



def plot_manifolds(theta: np.ndarray,
                   Z: np.ndarray,
                   X: np.ndarray,
                   R: np.ndarray,
                   out_path: Path,
                   title: str = "",
                   rdm_metric: str = "correlation",
                   mds_seed: int = 0,
                   mds_n_init: int = 8,
                   mds_max_iter: int = 3000,
                   rdm_vmax_percentile: float = 99.5):
    """
    RDM + 2D MDS panels.

    Layout (2 x 3):
      Top row:  RDMs for (Z latent), (X input), (R code/response)
      Bottom:   Metric MDS embeddings of those same RDMs (sklearn if available; else classical)
    """
    th_deg = np.rad2deg(theta) % 360.0

    # RDMs (A x A)
    Dz = compute_rdm(Z, metric=rdm_metric)
    Dx = compute_rdm(X, metric=rdm_metric)
    Dr = compute_rdm(R, metric=rdm_metric)

    # MDS (A x 2) — match your “trusted” method
    Yz = run_mds_2d(Dz, seed=mds_seed, n_init=mds_n_init, max_iter=mds_max_iter)
    Yx = run_mds_2d(Dx, seed=mds_seed, n_init=mds_n_init, max_iter=mds_max_iter)
    Yr = run_mds_2d(Dr, seed=mds_seed, n_init=mds_n_init, max_iter=mds_max_iter)

    fig = plt.figure(figsize=(14.6, 9.0), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], wspace=0.18, hspace=0.18)

    def _robust_vmax(D: np.ndarray) -> float:
        D = np.asarray(D, float)
        vmax_local = float(np.nanpercentile(D, rdm_vmax_percentile))
        if (not np.isfinite(vmax_local)) or (vmax_local <= 0):
            vmax_local = float(np.nanmax(D)) if np.isfinite(np.nanmax(D)) else 1.0
        return max(vmax_local, 1e-12)

    # --- Row 1: RDMs (each with its own scale/colorbar) ---
    for j, (D, ttl) in enumerate([
        (Dz, f"Latent Z RDM ({rdm_metric})"),
        (Dx, f"High-D input X RDM ({rdm_metric})"),
        (Dr, f"Model RDM ({rdm_metric})"),
    ]):
        ax = fig.add_subplot(gs[0, j])
        vmax_local = _robust_vmax(D)
        im = ax.imshow(D, origin="lower", aspect="auto", vmin=0.0, vmax=vmax_local)
        ax.set_title(ttl, fontweight="bold")
        ax.set_xlabel("θ index")
        ax.set_ylabel("θ index")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=8)

    # --- Row 2: 2D MDS ---
    mds_axes = []
    sc_last = None
    for j, (Y, ttl) in enumerate([
        (Yz, "Latent Z MDS (2D)"),
        (Yx, "High-D input X MDS (2D)"),
        (Yr, "Model MDS (2D)"),
    ]):
        ax = fig.add_subplot(gs[1, j])
        sc = ax.scatter(
            Y[:, 0], Y[:, 1],
            c=th_deg, cmap="twilight",
            s=14, alpha=0.9, linewidths=0
        )
        ax.plot(Y[:, 0], Y[:, 1], alpha=0.35, linewidth=0.8)
        ax.set_title(ttl, fontweight="bold")
        ax.set_xlabel("MDS1")
        ax.set_ylabel("MDS2")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.2, linestyle=":")
        mds_axes.append(ax)
        sc_last = sc

    # One shared colorbar for θ across the bottom row
    if sc_last is not None:
        cbar = fig.colorbar(sc_last, ax=mds_axes, fraction=0.02, pad=0.02)
        cbar.set_label(r"$\theta$ (deg)")

    if title:
        fig.suptitle(title, y=1.01)

    savefig(fig, out_path)
    plt.close(fig)


def plot_argmax(theta: np.ndarray, X: np.ndarray, out_dir: Path):
    """
    Diagnostics for 'which dimension dominates' along the ellipse parameterized by theta.

    theta: (T,) radians
    X:     (T, D) features (e.g., MT layer output along the ellipse)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    argm = np.argmax(X, axis=1)
    th_deg = np.rad2deg(theta) % 360.0

    # 1) Histogram of argmax dimensions
    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    ax.hist(argm, bins=min(80, max(10, int(np.sqrt(X.shape[1]) * 10))))
    ax.set_xlabel("argmax dim")
    ax.set_ylabel("count")
    ax.set_title("Which dimension dominates along the manifold?")
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()

    # Use basepath so your savefig helper emits png/pdf/svg (if that's how it's written)
    savefig(fig, out_dir / "argmax_dimension_hist")
    plt.close(fig)

    # 2) Argmax vs theta + margin (top-2 gap / sum)
    Xs = np.sort(X, axis=1)
    top = Xs[:, -1]
    sec = Xs[:, -2] if X.shape[1] >= 2 else np.zeros_like(top)
    margin = (top - sec) / (np.sum(X, axis=1) + 1e-12)

    fig, ax1 = plt.subplots(1, 1, figsize=(12, 4.2))
    ax1.step(th_deg, argm, where="mid", linewidth=1.0)
    ax1.set_xlabel("θ (deg)")
    ax1.set_ylabel("argmax dim")
    ax1.set_title("Dominant dimension vs θ")
    ax1.grid(alpha=0.2, linestyle=":")

    ax2 = ax1.twinx()
    ax2.plot(th_deg, margin, alpha=0.55)
    ax2.set_ylabel("top2 margin / sum")

    fig.tight_layout()
    savefig(fig, out_dir / "argmax_vs_theta")
    plt.close(fig)


def plot_pref_hist(pref: np.ndarray, out_path: Path, title: str = ""):
    th = np.rad2deg(pref) % 360.0
    bins = np.linspace(0, 360, 37)
    fig, ax = plt.subplots(1, 1, figsize=(10, 4.2))
    ax.hist(th[~np.isnan(th)], bins=bins)
    ax.set_xlabel("preferred θ (deg)")
    ax.set_ylabel("# units")
    ax.set_title(title if title else "Preferred-angle distribution")
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")


def plot_width_hist(width: np.ndarray, out_path: Path, title: str = ""):
    wd = np.rad2deg(width)
    fig, ax = plt.subplots(1, 1, figsize=(8.6, 4.2))
    ax.hist(wd[~np.isnan(wd)], bins=40)
    ax.set_xlabel("FWHM width (deg)")
    ax.set_ylabel("# units")
    ax.set_title(title if title else "Width distribution")
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")


def plot_width_by_pref(pref: np.ndarray, width: np.ndarray, out_path: Path,
                       title: str = "", n_bins: int = 18,
                       theta_grid: Optional[np.ndarray] = None,
                       inv_sqrt_G_in: Optional[np.ndarray] = None,
                       inv_sqrt_scale: str = "right_axis") -> None:
    """Scatter of tuning width vs preferred θ, with a binned mean overlaid.

    Parameters
    ----------
    pref   : (K,) preferred angle in radians [0, 2π)
    width  : (K,) FWHM width in radians
    n_bins : number of equal-width angular bins for the mean line (default 18 → 20° bins)
    """
    pref_deg  = np.rad2deg(np.asarray(pref,  float)) % 360.0
    width_deg = np.rad2deg(np.asarray(width, float))

    # Mask out NaN units
    ok = np.isfinite(pref_deg) & np.isfinite(width_deg)
    pd = pref_deg[ok]
    wd = width_deg[ok]

    fig, ax = plt.subplots(1, 1, figsize=(9.5, 4.4))
    ax.scatter(pd, wd, s=10, alpha=0.35, linewidths=0, label="units")

    # Binned mean ± std
    edges = np.linspace(0, 360, n_bins + 1)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])
    bin_mean = np.full(n_bins, np.nan)
    bin_std  = np.full(n_bins, np.nan)
    for i in range(n_bins):
        mask = (pd >= edges[i]) & (pd < edges[i + 1])
        if mask.sum() >= 2:
            bin_mean[i] = float(np.mean(wd[mask]))
            bin_std[i]  = float(np.std(wd[mask]))

    valid = np.isfinite(bin_mean)
    ax.plot(bin_centers[valid], bin_mean[valid], color="tab:red",
            linewidth=2.0, label=f"bin mean ({360//n_bins}°/bin)")
    ax.fill_between(bin_centers[valid],
                    bin_mean[valid] - bin_std[valid],
                    bin_mean[valid] + bin_std[valid],
                    color="tab:red", alpha=0.18, label="±1 SD")

    ax.set_xlabel("preferred θ (deg)")
    ax.set_ylabel("FWHM width (deg)")
    ax.set_xlim(0, 360)
    ax.set_xticks(np.arange(0, 361, 45))
    ax.legend(frameon=False, fontsize=9)
    # Optional overlay: 1/sqrt(G_in) along the input manifold (Jacobian magnitude proxy)
    if (theta_grid is not None) and (inv_sqrt_G_in is not None):
        th_deg_grid = np.rad2deg(np.asarray(theta_grid, float)) % 360.0
        invv = np.asarray(inv_sqrt_G_in, float)
        ok2 = np.isfinite(th_deg_grid) & np.isfinite(invv)
        if np.any(ok2):
            order = np.argsort(th_deg_grid[ok2])
            xg = th_deg_grid[ok2][order]
            yg = invv[ok2][order]
            if inv_sqrt_scale == "match_width":
                wmin, wmax = float(np.nanmin(wd)), float(np.nanmax(wd))
                ymin, ymax = float(np.nanmin(yg)), float(np.nanmax(yg))
                if np.isfinite(wmin) and np.isfinite(wmax) and (wmax > wmin) and np.isfinite(ymin) and np.isfinite(ymax) and (ymax > ymin):
                    yg2 = (yg - ymin) / (ymax - ymin)
                    yg2 = wmin + yg2 * (wmax - wmin)
                    ax.plot(xg, yg2, color="k", linewidth=1.6, alpha=0.75, label=r"$1/\sqrt{G_{in}}$ (scaled)")
            else:
                axr = ax.twinx()
                axr.plot(xg, yg, color="k", linewidth=1.6, alpha=0.75, label=r"$1/\sqrt{G_{in}}$")
                axr.set_ylabel(r"$1/\sqrt{G_{in}}$  (arb. units)")
                axr.grid(False)
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = axr.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=9)
                fig.tight_layout()
                savefig(fig, out_path)
                return

    ax.grid(alpha=0.2, linestyle=":")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")



def plot_width_vs_inv_sqrtGin(pref: np.ndarray, width: np.ndarray,
                             theta_grid: np.ndarray, G_in: np.ndarray,
                             out_path: Path, title: str = "") -> None:
    """
    Scatter of unit widths vs input-manifold metric proxy 1/sqrt(G_in) evaluated at each unit's preferred theta.

    pref: preferred theta in radians (N,)
    width: widths in degrees (N,)
    theta_grid: theta samples for G_in (T,) radians
    G_in: induced metric values (T,)
    """
    pref = np.asarray(pref, float) % (2*np.pi)
    width = np.asarray(width, float)
    th = np.asarray(theta_grid, float) % (2*np.pi)
    Gin = np.asarray(G_in, float)

    ok = np.isfinite(pref) & np.isfinite(width)
    if ok.sum() < 5:
        return

    invg = 1.0 / np.sqrt(np.maximum(Gin, 1e-30))

    inv_at_pref = np.full_like(width, np.nan, dtype=float)
    # nearest neighbor on circular domain
    for i in np.where(ok)[0]:
        d = np.angle(np.exp(1j*(th - pref[i])))
        j = int(np.argmin(np.abs(d)))
        inv_at_pref[i] = float(invg[j])

    ok2 = ok & np.isfinite(inv_at_pref)
    if ok2.sum() < 5:
        return

    x = inv_at_pref[ok2]
    y = width[ok2]
    r = float(np.corrcoef(x, y)[0,1]) if ok2.sum() >= 5 else np.nan

    fig = plt.figure(figsize=(7.8, 5.6))
    plt.scatter(x, y, s=14, alpha=0.65)
    plt.xlabel(r"$1/\sqrt{G_{in}(\theta_{pref})}$ (arb. units)")
    plt.ylabel("FWHM width (deg)")
    ttl = title if title else "width vs 1/sqrt(G_in) @ preferred θ"
    if np.isfinite(r):
        ttl += f"  •  r={r:.3f}"
    plt.title(ttl, fontweight="bold")
    plt.grid(True, alpha=0.25)
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")

def plot_ray_vs_random(theta: np.ndarray, X: np.ndarray, rays: np.ndarray, rng: np.random.Generator,
                       n_random: int, random_kind: str, out_dir: Path, tag: str, dirichlet_alpha: float):
    th_deg = np.rad2deg(theta) % 360.0
    Xpos = np.maximum(0.0, X)
    rays_pos = np.maximum(0.0, rays)

    _, pref_idx_rays, max_cos_rays = cosine_proximity_curves(Xpos, rays_pos)
    pref_deg_rays = th_deg[pref_idx_rays]

    V = sample_random_rays(rng, n_random, X.shape[1], kind=random_kind, dirichlet_alpha=dirichlet_alpha)
    _, pref_idx_rand, max_cos_rand = cosine_proximity_curves(Xpos, V)
    pref_deg_rand = th_deg[pref_idx_rand]

    fig, ax = plt.subplots(1, 1, figsize=(9.5, 4.2))
    ax.hist(max_cos_rand, bins=40, alpha=0.6, label="random rays")
    ax.hist(max_cos_rays, bins=40, alpha=0.7, label="method rays")
    ax.set_xlabel("max cosine to manifold")
    ax.set_ylabel("count")
    ax.set_title(f"{tag}: max cosine")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    savefig(fig, out_dir / f"{tag}_rays_vs_random_maxcos.png")

    bins = np.linspace(0, 360, 37)
    fig, ax = plt.subplots(1, 1, figsize=(10.5, 4.2))
    ax.hist(pref_deg_rand, bins=bins, alpha=0.55, label="random rays")
    ax.hist(pref_deg_rays, bins=bins, alpha=0.70, label="method rays")
    ax.set_xlabel("preferred θ (deg)")
    ax.set_ylabel("count")
    ax.set_title(f"{tag}: preferred θ")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    savefig(fig, out_dir / f"{tag}_rays_vs_random_pref_theta.png")
    savefig(fig, out_dir / f"{tag}_rays_vs_random_pref_theta.svg", bbox_inches="tight")

    return {
        "ray_pref_idx": pref_idx_rays,
        "ray_max_cos": max_cos_rays,
        "rand_pref_idx": pref_idx_rand,
        "rand_max_cos": max_cos_rand,
        "rand_pref_deg": pref_deg_rand,
    }




# ----------------------------- RDM / MDS utilities -----------------------------

def compute_rdm(X: np.ndarray, metric: str = "correlation", eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X, float)
    metric = str(metric).lower()
    if X.ndim != 2:
        raise ValueError("X must be 2D")
    if metric == "euclidean":
        s = np.sum(X * X, axis=1, keepdims=True)
        D2 = np.maximum(0.0, s + s.T - 2.0 * (X @ X.T))
        return np.sqrt(D2)
    if metric == "cosine":
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + eps)
        S = np.clip(Xn @ Xn.T, -1.0, 1.0)
        return 1.0 - S
    if metric == "correlation":
        Xc = X - X.mean(axis=1, keepdims=True)
        Xn = Xc / (np.linalg.norm(Xc, axis=1, keepdims=True) + eps)
        S = np.clip(Xn @ Xn.T, -1.0, 1.0)
        return 1.0 - S
    raise ValueError("rdm metric must be euclidean|cosine|correlation")


def classical_mds_2d(D: np.ndarray) -> np.ndarray:
    """Classical MDS (Torgerson) 2D embedding from a distance matrix."""
    D = np.asarray(D, float)
    n = D.shape[0]
    if D.shape != (n, n):
        raise ValueError("D must be square")
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ (D * D) @ J
    B = (B + B.T) / 2.0  # symmetrize
    evals, evecs = np.linalg.eigh(B)
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    evecs = evecs[:, order]
    pos = np.maximum(evals[:2], 0.0)
    Y = evecs[:, :2] * np.sqrt(pos)[None, :]
    if Y.shape[1] < 2:
        Y = np.pad(Y, ((0, 0), (0, 2 - Y.shape[1])))
    return Y


def run_mds_2d(D: np.ndarray, seed: int = 0, n_init: int = 8, max_iter: int = 3000) -> np.ndarray:
    """Metric MDS on a precomputed distance matrix (sklearn) with classical fallback."""
    D = np.asarray(D, float)
    n = D.shape[0]
    if D.shape != (n, n):
        raise ValueError("D must be square")
    try:
        from sklearn.manifold import MDS as _SklearnMDS
        mds = _SklearnMDS(
            n_components=2,
            dissimilarity="precomputed",
            metric=True,
            random_state=int(seed),
            n_init=int(n_init),
            max_iter=int(max_iter),
            normalized_stress="auto",
        )
        Y = mds.fit_transform(D)
        return np.nan_to_num(Y, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return classical_mds_2d(D)


def plot_rdm(D_in: np.ndarray, out_path: Path, title: str):
    fig, ax = plt.subplots(1, 1, figsize=(5.3, 4.6), constrained_layout=True)
    im = ax.imshow(D_in, origin='lower', aspect='auto')
    ax.set_title(title)
    ax.set_xlabel('θ index')
    ax.set_ylabel('θ index')
    fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02)
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")


def plot_rdm_pair(D_left: np.ndarray, D_right: np.ndarray, out_path: Path, title_left: str, title_right: str):
    fig = plt.figure(figsize=(10.8, 4.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 0.04, 1, 0.04])
    ax1 = fig.add_subplot(gs[0, 0]); cax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2]); cax2 = fig.add_subplot(gs[0, 3])
    im1 = ax1.imshow(D_left, origin='lower', aspect='auto')
    im2 = ax2.imshow(D_right, origin='lower', aspect='auto')
    ax1.set_title(title_left); ax2.set_title(title_right)
    for ax in (ax1, ax2):
        ax.set_xlabel('θ index'); ax.set_ylabel('θ index')
    fig.colorbar(im1, cax=cax1)
    fig.colorbar(im2, cax=cax2)
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")


def plot_mds2(Y: np.ndarray, theta: np.ndarray, out_path: Path, title: str):
    th_deg = np.rad2deg(theta) % 360.0
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.8), constrained_layout=True)
    sc = ax.scatter(Y[:, 0], Y[:, 1], c=th_deg, s=14, alpha=0.9, cmap='twilight', linewidths=0)
    ax.plot(Y[:, 0], Y[:, 1], alpha=0.35, linewidth=0.8)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('MDS1'); ax.set_ylabel('MDS2'); ax.set_title(title)
    fig.colorbar(sc, ax=ax, shrink=0.9, pad=0.03, label='θ (deg)')
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")


def plot_mds_pair(Y_left: np.ndarray, Y_right: np.ndarray, theta: np.ndarray, out_path: Path, title_left: str, title_right: str):
    th_deg = np.rad2deg(theta) % 360.0
    fig = plt.figure(figsize=(10.8, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.05])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    sc1 = ax1.scatter(Y_left[:, 0], Y_left[:, 1], c=th_deg, s=14, alpha=0.9, cmap='twilight', linewidths=0)
    ax1.plot(Y_left[:, 0], Y_left[:, 1], alpha=0.35, linewidth=0.8)
    sc2 = ax2.scatter(Y_right[:, 0], Y_right[:, 1], c=th_deg, s=14, alpha=0.9, cmap='twilight', linewidths=0)
    ax2.plot(Y_right[:, 0], Y_right[:, 1], alpha=0.35, linewidth=0.8)
    for ax, title in ((ax1, title_left), (ax2, title_right)):
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('MDS1'); ax.set_ylabel('MDS2'); ax.set_title(title)
    fig.colorbar(sc2, cax=cax, label='θ (deg)')
    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")

# ----------------------------- methods -----------------------------

def method_nmf(X: np.ndarray, K: int, seed: int, max_iter: int,
               beta_loss: str = "frobenius",
               l1_ratio: float = 0.0,
               alpha_W: float = 0.0,
               alpha_H: float = 0.0) -> Dict:
    X = np.asarray(X, float)
    if np.min(X) < -1e-10:
        raise ValueError("NMF requires nonnegative X")

    beta_loss = str(beta_loss)
    solver = "mu" if beta_loss in ("kullback-leibler", "itakura-saito") else "cd"

    nmf = NMF(
        n_components=K,
        init="nndsvda",
        random_state=seed,
        max_iter=max_iter,
        solver=solver,
        beta_loss=beta_loss,
        l1_ratio=float(l1_ratio),
        alpha_W=float(alpha_W),
        alpha_H=float(alpha_H),
        tol=1e-4,
    )
    coef = nmf.fit_transform(X)
    rays = nmf.components_.copy()
    proj = np.maximum(0.0, X @ rays.T)
    return {"rays": rays, "coef": coef, "proj": proj, "model": nmf}


def method_nnls_random(X: np.ndarray, K: int, rng: np.random.Generator,
                       dict_kind: str, dirichlet_alpha: float, sum1: bool = False) -> Dict:
    A, D = X.shape
    rays = sample_random_rays(rng, K, D, kind=dict_kind, dirichlet_alpha=dirichlet_alpha)

    H = np.zeros((A, K), float)
    At = rays.T
    for i in range(A):
        h, _ = nnls(At, X[i])
        H[i] = h
    if sum1:
        H = H / (np.sum(H, axis=1, keepdims=True) + 1e-12)

    proj = np.maximum(0.0, X @ rays.T)
    return {"rays": rays, "coef": H, "proj": proj}


def method_kmeans_rbf(X: np.ndarray, K: int, seed: int, sigma: Optional[float] = None) -> Dict:
    km = KMeans(n_clusters=K, random_state=seed, n_init=10)
    km.fit(X)
    C = np.maximum(0.0, km.cluster_centers_.copy())

    diff = X[:, None, :] - C[None, :, :]
    d2 = np.sum(diff * diff, axis=2)

    if sigma is None:
        if K <= 128:
            dd = C[:, None, :] - C[None, :, :]
            pd2 = np.sum(dd * dd, axis=2)
            med = np.sqrt(np.median(pd2[pd2 > 0])) if np.any(pd2 > 0) else 1.0
        else:
            med = float(np.sqrt(np.median(d2)))
        sigma = max(med, 1e-6)

    coef = np.exp(-d2 / (2.0 * sigma * sigma))
    return {"rays": C, "coef": coef, "proj": coef, "sigma": float(sigma)}


def method_ica_relu(X: np.ndarray, K: int, seed: int,
                    var_threshold: float = 0.99,
                    n_ica_components: Optional[int] = None,
                    fill_mode: str = "subspace_random") -> Dict:
    """ICA with ReLU nonlinearity, preceded by PCA pre-whitening.

    Two-stage design
    ----------------
    Stage 1 — Signal subspace recovery
        PCA identifies the signal subspace: all PCs together explaining
        >= var_threshold of variance.  For a rank-2 ellipse this gives
        n_signal = 2 regardless of the ambient dimension D.

    Stage 2 — ICA within the subspace
        FastICA runs on the reduced (A x n_signal) representation, giving
        K_ica <= n_signal non-Gaussian source directions.  The mixing matrix
        is projected back to D-space.

    Filling K - K_ica remaining slots (fill_mode)
    ----------------------------------------------
    Because n_signal << K for low-dimensional manifolds, fill_mode controls
    what happens to the remaining K - K_ica output neurons:

    "subspace_random"  (default)
        Sample K - K_ica random unit vectors uniformly from the n_signal-
        dimensional ICA signal space, project to D-space, and apply ReLU.
        Every output neuron is genuinely tuned — it fires for stimuli in
        roughly half the ring.  This is what ICA would give if it continued
        finding directions beyond the maximally non-Gaussian ones.  For a
        circular ring the coverage is approximately uniform by symmetry.

    "pca_subspace"
        Fill with the PC directions themselves (rotated back to D-space).
        These are the axes ICA started from; good for seeing how much
        rotation the ICA step added.

    "zeros"
        Old behaviour: pad with all-zero neurons.  These produce NaN
        preferred directions and are invisible in histograms.  Only useful
        for debugging the K_ica < K case.

    Parameters
    ----------
    n_ica_components : int or None
        If given, caps the number of ICA components at this value
        (independently of var_threshold / n_signal).  Useful for explicitly
        controlling e.g. n_ica_components=2 on a 2D manifold.
        Defaults to min(K, n_signal).
    """
    X = np.asarray(X, float)
    A, D = X.shape
    rng_fill = np.random.default_rng(seed + 99999)

    # ── Stage 1: PCA to signal subspace ─────────────────────────────────────
    mu = X.mean(axis=0)
    Xc = X - mu[None, :]

    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var_cumsum = np.cumsum(s ** 2) / (np.sum(s ** 2) + 1e-30)
    n_signal = int(np.searchsorted(var_cumsum, var_threshold)) + 1
    n_signal = max(1, min(n_signal, A - 1, D))

    # K_ica: number of ICA directions to actually find
    if n_ica_components is not None:
        K_ica = max(1, min(int(n_ica_components), n_signal, A - 1, D))
    else:
        K_ica = max(1, min(K, n_signal, A - 1, D))

    # PCA-reduced scores: (A, K_ica)  — well-conditioned for ICA whitening
    X_pca = U[:, :K_ica] * s[:K_ica][None, :]

    # ── Stage 2: ICA on the reduced representation ───────────────────────────
    try:
        ica = FastICA(n_components=K_ica, random_state=seed,
                      max_iter=2000, whiten="unit-variance")
        S = ica.fit_transform(X_pca)                   # (A, K_ica)
    except TypeError:
        ica = FastICA(n_components=K_ica, random_state=seed,
                      max_iter=2000, whiten=True)
        S = ica.fit_transform(X_pca)

    # Project mixing matrix to D-space: each row is a source direction
    # X_pca ≈ S @ mixing_.T  =>  Xc ≈ S @ mixing_.T @ Vt[:K_ica,:]
    M_pca  = ica.mixing_                               # (K_ica, K_ica)
    rays_ica_D = M_pca.T @ Vt[:K_ica, :]              # (K_ica, D)

    # ── Fill remaining K - K_ica slots ───────────────────────────────────────
    pad = K - K_ica
    if pad <= 0 or fill_mode == "zeros":
        # No fill needed, or explicit zero-pad
        rays_fill_D = np.zeros((max(0, pad), D), float)
        coef_fill   = np.zeros((A, max(0, pad)), float)
        proj_fill   = np.zeros((A, max(0, pad)), float)

    elif fill_mode == "subspace_random":
        # Sample random unit vectors in the n_signal-PC signal space,
        # project each back to D-space via Vt, then ReLU.
        # Result: K - K_ica additional tuned neurons covering the ring.
        raw = rng_fill.normal(size=(pad, n_signal))
        norms = np.linalg.norm(raw, axis=1, keepdims=True) + 1e-12
        dirs_signal = raw / norms                           # (pad, n_signal)
        rays_fill_D = dirs_signal @ Vt[:n_signal, :]       # (pad, D)
        # Response = projection of each stimulus onto each direction, ReLU
        proj_fill = np.maximum(0.0, Xc @ rays_fill_D.T)    # (A, pad)
        # Use the NNLS of the projection onto the fill rays as coefficients
        coef_fill = proj_fill.copy()
        # Make rays nonneg (same convention as ICA rays)
        rays_fill_D = np.maximum(0.0, rays_fill_D)

    elif fill_mode == "pca_subspace":
        # Use the PCA directions themselves for the fill slots.
        n_fill_pcs = min(pad, n_signal - K_ica)
        if n_fill_pcs > 0:
            rays_fill_D  = Vt[K_ica:K_ica + n_fill_pcs, :]      # (n_fill_pcs, D)
            proj_fill_r  = np.maximum(0.0, Xc @ rays_fill_D.T)   # (A, n_fill_pcs)
            rays_fill_D  = np.maximum(0.0, rays_fill_D)
            coef_fill_r  = proj_fill_r.copy()
            extra_zeros  = pad - n_fill_pcs
            rays_fill_D  = np.vstack([rays_fill_D,
                                      np.zeros((extra_zeros, D), float)])
            coef_fill    = np.hstack([coef_fill_r,
                                      np.zeros((A, extra_zeros), float)])
            proj_fill    = np.hstack([proj_fill_r,
                                      np.zeros((A, extra_zeros), float)])
        else:
            rays_fill_D = np.zeros((pad, D), float)
            coef_fill   = np.zeros((A, pad), float)
            proj_fill   = np.zeros((A, pad), float)

    else:
        raise ValueError(f"Unknown fill_mode {fill_mode!r}. "
                         "Choose: subspace_random, pca_subspace, zeros")

    # ── Assemble final K-column arrays ───────────────────────────────────────
    coef_ica = np.maximum(0.0, S)                           # (A, K_ica)
    rays_ica = np.maximum(0.0, rays_ica_D)                  # (K_ica, D)
    proj_ica = np.maximum(0.0, Xc @ rays_ica.T)            # (A, K_ica)

    if pad > 0:
        rays = np.vstack([rays_ica, rays_fill_D])           # (K, D)
        coef = np.hstack([coef_ica, coef_fill])             # (A, K)
        proj = np.hstack([proj_ica, proj_fill])             # (A, K)
    else:
        rays, coef, proj = rays_ica, coef_ica, proj_ica

    return {
        "rays":    rays,
        "coef":    coef,
        "proj":    proj,
        "model":   ica,
        "K_ica":          K_ica,
        "K_fill":         pad,
        "fill_mode":      fill_mode,
        "n_signal_pcs":   n_signal,
        "var_explained_at_K_ica": float(var_cumsum[min(K_ica, len(var_cumsum)) - 1]),
    }


def method_nn_pca(X: np.ndarray, K: int) -> Dict:
    """Non-negative PCA (NN-PCA).

    Pipeline
    --------
    1. Mean-center X column-wise → X_centered  (this is the "new input dataset")
    2. Truncated SVD of X_centered → top-K right singular vectors (PCA components)
    3. rays = ReLU(components)   nonneg dictionary rows in the original D-dim space
    4. coef = ReLU(scores)       nonneg activations per stimulus on the ring
    5. proj = ReLU(X_centered @ rays.T)  projection response (geometry-matched)

    Why a "new input dataset"?
    --------------------------
    PCA inherently centers the data before decomposition, so the matrix that is
    actually factorised is X_centered — not X2pos.  This centered matrix is saved
    as nn_pca_input_dataset.npz alongside the method bundle so that downstream
    tools (manifold_coverage_visualizer, etc.) can correctly interpret the
    geometry of nn_pca responses relative to the true factored space.

    Notes
    -----
    * K_eff = min(K, A-1, D) — economy SVD constraint; array shapes are
      consistent regardless of requested K.
    * coef (rectified scores) are the canonical response for tuning analysis.
    * proj (ReLU projection on centered data) is the auto response_space choice.
    * rays that are all-zero post-ReLU (components pointing into the negative
      orthant) are retained so K stays uniform; they contribute zero response.
    """
    X = np.asarray(X, float)
    A, D = X.shape
    K_eff = min(int(K), A - 1, D)

    mu = X.mean(axis=0)              # (D,)   column means
    Xc = X - mu[None, :]             # (A, D) mean-centered — the new input dataset

    # Truncated SVD: Xc ≈ U * diag(s) * Vt
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    U   = U[:, :K_eff]               # (A, K_eff)
    s   = s[:K_eff]                  # (K_eff,)
    Vt  = Vt[:K_eff, :]             # (K_eff, D) PCA components

    scores = U * s[None, :]          # (A, K_eff) scaled PCA scores

    coef = np.maximum(0.0, scores)   # nonneg codes  (A, K_eff)
    rays = np.maximum(0.0, Vt)       # nonneg component rays  (K_eff, D)
    proj = np.maximum(0.0, Xc @ rays.T)  # projection response on centered X

    return {
        "rays":            rays,
        "coef":            coef,
        "proj":            proj,
        "X_centered":      Xc,        # new input dataset (saved separately)
        "pca_mean":        mu,
        "singular_values": s,
    }


def _nnls_row_solve(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Robust nonnegative least squares for one row: try scipy.nnls, fallback to bounded lsq_linear."""
    A = np.asarray(A, float); b = np.asarray(b, float)
    try:
        try:
            x, _ = nnls(A, b, maxiter=max(4000, 40 * A.shape[1]))
        except TypeError:
            x, _ = nnls(A, b)
        return np.asarray(x, float)
    except Exception:
        sol = lsq_linear(A, b, bounds=(0.0, np.inf), method="trf", lsmr_tol="auto", verbose=0)
        if not sol.success or sol.x is None:
            raise
        return np.maximum(0.0, np.asarray(sol.x, float))


def infer_coefficients_fixed_dict(X: np.ndarray, rays: np.ndarray, loss: str = "frob_nnls",
                                n_iter: int = 200, eps: float = 1e-9,
                                init: str = "proj") -> np.ndarray:
    """Infer nonnegative coefficients H for fixed nonnegative dictionary (rays).

    X: (A,D) nonnegative data, rays: (K,D) nonnegative dictionary rows, H: (A,K)
    Loss choices (fit to MT layer X):
      - frob_nnls : minimize ||X - H W||_F^2 via per-sample NNLS (exact convex solve per row)
      - kl_mu     : minimize generalized KL D(X || H W) via multiplicative updates
      - is_mu     : minimize Itakura-Saito D(X || H W) via multiplicative updates
    """
    X = np.asarray(X, float)
    W = np.asarray(rays, float)
    if X.ndim != 2 or W.ndim != 2:
        raise ValueError("X and rays must be 2D")
    if X.shape[1] != W.shape[1]:
        raise ValueError(f"dimension mismatch: X has D={X.shape[1]}, rays has D={W.shape[1]}")
    if np.min(X) < -1e-10 or np.min(W) < -1e-10:
        raise ValueError("coefficient inference expects nonnegative X and rays")

    loss = str(loss).lower()
    A, D = X.shape
    K = W.shape[0]

    if loss == "frob_nnls":
        H = np.zeros((A, K), float)
        At = W.T
        for i in range(A):
            H[i] = _nnls_row_solve(At, X[i])
        return H

    # MU initial condition: projection is a good geometry-respecting start
    if init == "proj":
        H = np.maximum(0.0, X @ W.T) + eps
    else:
        H = np.full((A, K), 1.0 / max(K, 1), float)

    WT_sum = np.sum(W, axis=1)[None, :] + eps  # (1,K), for KL denominator

    for _ in range(int(max(1, n_iter))):
        Xhat = H @ W + eps
        if loss == "kl_mu":
            numer = (X / Xhat) @ W.T
            denom = WT_sum
            H *= numer / (denom + eps)
        elif loss == "is_mu":
            numer = (X / (Xhat * Xhat)) @ W.T
            denom = (1.0 / Xhat) @ W.T
            H *= np.sqrt(np.maximum(eps, numer / (denom + eps)))
        else:
            raise ValueError("coef_infer_loss must be frob_nnls|kl_mu|is_mu")
        H = np.maximum(H, eps)
    return H


def choose_method_response(res: Dict, response_space: str = "coef", coef_infer_loss: str = "frob_nnls") -> np.ndarray:
    mode = str(response_space).lower()
    if mode == "coef":
        return np.asarray(res.get("coef"), float)
    if mode == "proj":
        return np.asarray(res.get("proj", res.get("coef")), float)
    if mode == "infer":
        key = f"coef_infer_{str(coef_infer_loss).lower()}"
        if key in res:
            return np.asarray(res[key], float)
        # graceful fallback if inference unavailable
        return np.asarray(res.get("coef", res.get("proj")), float)
    if mode == "auto":
        # For factorization-like methods, projection is often the MST-like proxy; otherwise coefficients.
        return np.asarray(res.get("proj", res.get("coef")), float)
    raise ValueError("response_space must be auto|coef|proj|infer")


# ----------------------------- per-run dataset helper -----------------------------

def make_dataset(Z: np.ndarray, theta: np.ndarray, args, seed: int
                 ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Embed ellipse Z into D-space using the selected embedding strategy.

    Each seed produces a genuinely different realisation of the same generative
    model, so across runs we average over embedding randomness as well as method
    randomness.

    Embedding choices (--embedding):
      isonormal      : linear isometric projection + rectify + row-norm  (default)
      rbf            : Gaussian bumps at random latent centres
      cosine_tuning  : half-rectified cosines to random preferred directions
      softmax        : linear projection + softmax normalisation (rows sum to 1)
      log_linear     : exp(W.z) + baseline  (Poisson-rate model)

    Returns
    -------
    X2pos       : (A, D)  nonneg input representation, ready for decomposition
    G_in        : (A,)    induced metric ||dX2pos/dtheta||^2 along the manifold
    D_input     : (A, A)  RDM of X2pos
    Y_input_mds : (A, 2)  2D MDS of X2pos
    """
    D   = int(args.D)
    emb = str(getattr(args, "embedding", "isonormal")).lower()

    if emb == "isonormal":
        X0, _, _ = embed_to_D(Z, D=D, seed=seed,
                               ambient_rot=bool(args.ambient_rot))
        X1, _ = rectify(X0, mode=args.rectify, shift_eps=float(args.shift_eps))
        X2, _ = normalize_rows(X1, mode=args.norm, eps=float(args.norm_eps),
                                alpha=float(args.alpha))
        X2pos = np.maximum(0.0, X2)

    elif emb == "rbf":
        X2pos = embed_rbf(
            Z, D, seed,
            sigma=(float(args.rbf_sigma)
                   if getattr(args, "rbf_sigma", None) is not None else None),
            center_std_scale=float(getattr(args, "rbf_center_std_scale", 1.0)),
        )

    elif emb == "cosine_tuning":
        X2pos = embed_cosine_tuning(
            Z, D, seed,
            power=float(getattr(args, "cosine_power", 1.0)),
        )

    elif emb == "softmax":
        X2pos = embed_softmax(
            Z, D, seed,
            beta=float(getattr(args, "softmax_beta", 10.0)),
        )

    elif emb == "log_linear":
        X2pos = embed_log_linear(
            Z, D, seed,
            scale=float(getattr(args, "log_linear_scale", 1.0)),
            baseline=float(getattr(args, "log_linear_baseline", 0.1)),
        )

    else:
        raise ValueError(
            f"Unknown --embedding {emb!r}. "
            "Choose: isonormal, rbf, cosine_tuning, softmax, log_linear"
        )

    G_in        = induced_metric_1d(X2pos, theta)
    rdm_metric  = str(getattr(args, "rdm_metric", "correlation"))
    D_input     = compute_rdm(X2pos, metric=rdm_metric)
    Y_input_mds = run_mds_2d(D_input)
    return X2pos, G_in, D_input, Y_input_mds


# ----------------------------- per-run method dispatch -----------------------------

def _dispatch_method(m: str, X2pos: np.ndarray, args, run_seed: int,
                     run_rng: np.random.Generator) -> Dict:
    """Run a single method for one run and return its result dict."""
    K = int(args.K)
    if m == "nmf_fro":
        return method_nmf(X2pos, K, seed=run_seed, max_iter=int(args.max_iter),
                          beta_loss="frobenius")
    elif m == "nmf_kl":
        return method_nmf(X2pos, K, seed=run_seed, max_iter=int(args.max_iter),
                          beta_loss="kullback-leibler")
    elif m == "nmf_is":
        return method_nmf(X2pos, K, seed=run_seed, max_iter=int(args.max_iter),
                          beta_loss="itakura-saito")
    elif m == "nmf_sparse":
        return method_nmf(X2pos, K, seed=run_seed, max_iter=int(args.max_iter),
                          beta_loss="frobenius",
                          l1_ratio=float(args.l1_ratio),
                          alpha_W=float(args.alpha_W),
                          alpha_H=float(args.alpha_H))
    elif m == "nnls_random":
        return method_nnls_random(X2pos, K, rng=run_rng,
                                  dict_kind=str(args.random_ray_kind),
                                  dirichlet_alpha=float(args.dirichlet_alpha),
                                  sum1=False)
    elif m == "nnls_random_sum1":
        return method_nnls_random(X2pos, K, rng=run_rng,
                                  dict_kind=str(args.random_ray_kind),
                                  dirichlet_alpha=float(args.dirichlet_alpha),
                                  sum1=True)
    elif m == "kmeans_rbf":
        return method_kmeans_rbf(X2pos, K, seed=run_seed,
                                 sigma=(float(args.rbf_sigma) if args.rbf_sigma is not None else None))
    elif m == "ica_relu":
        n_ica = getattr(args, "ica_n_components", None)
        return method_ica_relu(
            X2pos, K, seed=run_seed,
            var_threshold=float(getattr(args, "ica_var_threshold", 0.99)),
            n_ica_components=(int(n_ica) if n_ica is not None else None),
            fill_mode=str(getattr(args, "ica_fill_mode", "subspace_random")),
        )
    elif m == "nn_pca":
        return method_nn_pca(X2pos, K)
    else:
        raise ValueError(f"Unknown method '{m}'")


# ----------------------------- main pipeline -----------------------------

def run_all(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    A = int(args.A)
    theta_uniform = np.linspace(0, 2 * np.pi, A, endpoint=False)
    manifold_kind = str(getattr(args, "manifold", "ellipse")).lower()

    if manifold_kind == "ellipse":
        theta = theta_uniform.copy()
        Z = latent_ellipse(theta, a=float(args.a), b=float(args.b), rot_deg=float(args.ellipse_rot_deg))
    elif manifold_kind == "circle_warped":
        Z, theta = latent_circle_warped(
            theta_uniform,
            radius=float(args.circle_radius),
            circle_rot_deg=float(args.circle_rot_deg),
            warp_mode=str(args.warp_mode),
            warp_amp=float(args.warp_amp),
            warp_freq=int(args.warp_freq),
            warp_phase_deg=float(args.warp_phase_deg),
            power_compress=float(args.power_compress),
            density_mix=float(args.density_mix),
        )
    else:
        raise ValueError("manifold must be ellipse|circle_warped")

    # Canonical dataset: uses base_seed; all global diagnostic plots come from here.
    # make_dataset dispatches on --embedding and returns G_in = ||dX/dtheta||^2.
    X2pos, G_in, D_input, Y_input_mds = make_dataset(
        Z, theta, args, seed=int(args.seed)
    )

    stats = conic_stats(X2pos, tau_rel=float(args.tau_rel))
    emb_tag = str(getattr(args, "embedding", "isonormal"))
    plot_conic_stats(theta, stats, out_dir / "conic_stats_vs_theta.png",
                     title=f"Conic stats | embedding={emb_tag}")
    plot_argmax(theta, X2pos, out_dir)

    # For isonormal we can also show pre/post-normalisation metric; for other
    # embeddings we just show the single input metric.
    if emb_tag == "isonormal":
        X0, _, _ = embed_to_D(Z, D=int(args.D), seed=int(args.seed),
                               ambient_rot=bool(args.ambient_rot))
        X1, _ = rectify(X0, mode=args.rectify, shift_eps=float(args.shift_eps))
        G_pre = induced_metric_1d(X1, theta)
        plot_metric(theta, G_pre, G_in, out_dir / "mt_metric_pre_post.png")
    else:
        # Single-panel metric plot for non-isonormal embeddings
        fig, ax = plt.subplots(figsize=(8, 3.5))
        ax.plot(np.rad2deg(theta) % 360., G_in)
        ax.set_xlabel("theta (deg)")
        ax.set_ylabel(r"$\|dX/d	heta\|^2$")
        ax.set_title(f"Input manifold metric | embedding={emb_tag}")
        ax.grid(alpha=0.2, linestyle=":")
        fig.tight_layout()
        savefig(fig, out_dir / "mt_metric_pre_post.png")
        savefig(fig, out_dir / "mt_metric_pre_post.svg", bbox_inches="tight")

    # Input-manifold RDM/MDS
    plot_rdm(D_input, out_dir / "highD_input_rdm.png",
             title=f"High-D input RDM ({args.rdm_metric})")
    plot_mds2(Y_input_mds, theta, out_dir / "highD_input_mds2d.png",
              title=f"High-D input MDS ({args.rdm_metric})")

    np.savez(
        out_dir / "manifold_conic_viewpoint_global.npz",
        theta=theta,
        theta_uniform=theta_uniform,
        Z=Z, X2pos=X2pos,
        G_in=G_in,
        D_input=D_input, Y_input_mds=Y_input_mds,
        conic_angle_deg=np.rad2deg(stats["angle_to_diag"]),
        conic_cos_diag=stats["cos_to_diag"],
        conic_hoyer=stats["hoyer"],
        conic_entropy=stats["entropy"],
        conic_max_over_sum=stats["max_over_sum"],
        conic_support_frac=stats["support_frac"],
        conic_argmax=stats["argmax"],
        cfg_json=json.dumps(vars(args)),
    )

    width_cfg = WidthCfg(
        baseline_mode=args.width_baseline_mode,
        baseline_q=float(args.width_baseline_q),
        tail_frac=float(args.width_tail_frac),
        smooth_sigma=float(args.width_smooth_sigma),
        upsample=int(args.width_upsample),
    )

    methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    if not methods:
        methods = ["nmf_fro"]

    n_runs = int(getattr(args, "n_runs", 1))
    base_seed = int(args.seed)
    th_deg = np.rad2deg(theta) % 360.0
    rdm_metric = str(getattr(args, "rdm_metric", "correlation"))

    # The canonical dataset (base_seed) is used for global diagnostics above.
    # Each per-run dataset is a fresh independent embedding of the same Z.
    # We pre-build D_input / Y_input_mds for the canonical seed so the global
    # npz has a representative input geometry; per-run versions are recomputed.
    # (D_input / Y_input_mds already computed above from X2pos at base_seed.)

    representative_R = None  # used for the global manifolds_pca plot
    method_rows_for_pubfig = []

    # ── per-method loop ──────────────────────────────────────────────────────
    for m_idx, m in enumerate(methods):
        tag = m
        method_dir = out_dir / f"method_{tag}"
        method_dir.mkdir(parents=True, exist_ok=True)

        # Accumulators across runs
        all_pref:    list[np.ndarray] = []
        all_width:   list[np.ndarray] = []
        all_hti:     list[np.ndarray] = []
        all_rays:    list[np.ndarray] = []
        all_R:       list[np.ndarray] = []
        all_G_in:    list[np.ndarray] = []
        all_G_out:   list[np.ndarray] = []
        all_ray_pref_idx: list[np.ndarray] = []
        all_ray_max_cos:  list[np.ndarray] = []

        # ── per-run loop ─────────────────────────────────────────────────────
        for run_idx in range(n_runs):
            # Each run gets a fully independent seed and rng so results differ.
            # Scheme: run_seed = base_seed + run_idx
            #         run_rng  hashed by (base_seed, method_index, run_idx)
            run_seed = base_seed + run_idx
            run_rng  = np.random.default_rng(
                [base_seed + 12345, m_idx * 100_000, run_idx * 1_000]
            )
            rdir = method_dir / f"run_{run_idx:02d}"
            rdir.mkdir(parents=True, exist_ok=True)

            try:
                # Fresh dataset for this run: same Z, new random embedding seed.
                # run_seed for the dataset is offset from the method seed space
                # so dataset variation and method variation are independent.
                run_dataset_seed = base_seed + run_idx
                X2pos_run, G_in_run, D_input_run, Y_input_mds_run = make_dataset(
                    Z, theta, args, seed=run_dataset_seed
                )

                res = _dispatch_method(m, X2pos_run, args, run_seed=run_seed, run_rng=run_rng)

                # nn_pca: save the centered input dataset so downstream tools
                # know the space PCA actually operated in.
                if m == "nn_pca" and "X_centered" in res:
                    np.savez(
                        rdir / "nn_pca_input_dataset.npz",
                        X_centered=res["X_centered"],
                        pca_mean=res["pca_mean"],
                        singular_values=res["singular_values"],
                        theta=theta,
                    )

                rays = np.asarray(res.get("rays", np.zeros((0, X2pos_run.shape[1]))), float)

                # Optional coefficient inference on the fixed dictionary
                infer_scope = str(getattr(args, "infer_methods_scope", "nnls")).lower()
                allow_infer = (rays.size > 0) and (infer_scope == "all" or m.startswith("nnls_"))
                if allow_infer:
                    losses_to_compute = [str(args.coef_infer_loss)]
                    if bool(getattr(args, "save_all_inferred", False)):
                        losses_to_compute = ["frob_nnls", "kl_mu", "is_mu"]
                    for _loss in losses_to_compute:
                        key = f"coef_infer_{_loss}"
                        if key not in res:
                            try:
                                res[key] = infer_coefficients_fixed_dict(
                                    X2pos_run, rays, loss=_loss,
                                    n_iter=int(getattr(args, "coef_infer_mu_iters", 200)),
                                    eps=float(getattr(args, "coef_infer_eps", 1e-9)),
                                    init="proj",
                                )
                            except Exception:
                                if (str(getattr(args, "response_space", "auto")).lower() == "infer"
                                        and _loss == str(getattr(args, "coef_infer_loss", "frob_nnls"))):
                                    raise

                R = choose_method_response(
                    res,
                    response_space=str(getattr(args, "response_space", "auto")),
                    coef_infer_loss=str(getattr(args, "coef_infer_loss", "frob_nnls")),
                )

                # Capture the very first successful response for the global manifolds plot
                if representative_R is None:
                    representative_R = np.asarray(R, float).copy()

                pref, hti, width = compute_tuning(theta, R, width_cfg)

                # Output manifold metric and comparison with input metric
                G_out_run = induced_metric_1d(np.asarray(R, float), theta)
                plot_manifold_metric_comparison(
                    theta, G_in_run, G_out_run,
                    rdir / "manifold_metric_comparison.png",
                    title=f"{tag} run {run_idx}: input vs output manifold metric",
                    pref=pref,
                    width=width,
                )

                # Per-run plots
                plot_pref_hist(pref, rdir / "pref_hist.png",
                               title=f"{tag} run {run_idx}: preferred θ")
                plot_width_hist(width, rdir / "width_hist.png",
                                title=f"{tag} run {run_idx}: width")
                plot_width_by_pref(pref, width, rdir / "width_by_pref.png",
                                   title=f"{tag} run {run_idx}: width vs preferred θ",
                                   theta_grid=theta, inv_sqrt_G_in=1.0/np.sqrt(np.maximum(G_in_run, 1e-30)))

                # Scatter: width vs input metric at preferred theta
                plot_width_vs_inv_sqrtGin(pref, np.rad2deg(np.asarray(width, float)), theta, G_in_run,
                                        rdir / "width_vs_inv_sqrtGin.png",
                                        title=f"{tag} run {run_idx}: width vs 1/sqrt(G_in) @ θ_pref")

                pref_deg = np.rad2deg(pref) % 360.0
                pref_idx_arr = np.array(
                    [np.argmin(np.abs(((th_deg - p + 180) % 360) - 180)) for p in pref_deg]
                )
                G_at_pref = G_in_run[pref_idx_arr]
                fig, ax = plt.subplots(1, 1, figsize=(6.2, 4.6))
                ax.scatter(G_at_pref, np.rad2deg(width), s=12, alpha=0.35)
                ax.set_xlabel(r"input metric at pref: $||dX_{in}/d\theta||^2$")
                ax.set_ylabel("width (deg)")
                ax.set_title(f"{tag} run {run_idx}: width vs input metric at preferred θ")
                ax.grid(alpha=0.2, linestyle=":")
                fig.tight_layout()
                savefig(fig, rdir / "width_vs_metric.png")
                savefig(fig, rdir / "width_vs_metric.svg", bbox_inches="tight")

                # Per-run RDM/MDS (code space only — input RDM is per-run too)
                D_code = compute_rdm(np.asarray(R, float), metric=rdm_metric)
                Y_code_mds = run_mds_2d(D_code)
                plot_rdm(D_code, rdir / "code_rdm.png",
                         title=f"{tag} run {run_idx} code RDM ({rdm_metric})")
                plot_mds2(Y_code_mds, theta, rdir / "code_mds2d.png",
                          title=f"{tag} run {run_idx} code MDS ({rdm_metric})")
                plot_rdm_pair(D_input_run, D_code, rdir / "rdm_input_vs_code.png",
                              title_left=f"Input run {run_idx} ({rdm_metric})",
                              title_right=f"{tag} run {run_idx} code ({rdm_metric})")
                plot_mds_pair(Y_input_mds_run, Y_code_mds, theta,
                              rdir / "mds2D_input_vs_code.png",
                              title_left=f"Input run {run_idx} ({rdm_metric})",
                              title_right=f"{tag} run {run_idx} code ({rdm_metric})")

                # Per-run ray vs random diagnostics
                ray_diag: Dict = {}
                if rays.size > 0 and int(args.n_random_rays) > 0:
                    ray_diag = plot_ray_vs_random(
                        theta, X2pos_run, rays,
                        rng=np.random.default_rng([base_seed + 999, m_idx, run_idx]),
                        n_random=int(args.n_random_rays),
                        random_kind=str(args.random_ray_kind),
                        out_dir=rdir,
                        tag=tag,
                        dirichlet_alpha=float(args.dirichlet_alpha),
                    )

                # Save per-run bundle (mirrors original single-run format)
                np.savez(
                    rdir / "method_bundle.npz",
                    theta=theta,
                    pref=pref,
                    width=width,
                    hti=hti,
                    rays=rays,
                    responses=R,
                    D_input=D_input_run, Y_input_mds=Y_input_mds_run,
                    D_code=D_code,       Y_code_mds=Y_code_mds,
                    run_dataset_seed=np.array([run_dataset_seed], int),
                    coef=(res["coef"] if "coef" in res else np.zeros((0, 0))),
                    proj=(res["proj"] if "proj" in res else np.zeros((0, 0))),
                    coef_infer_frob_nnls=(res.get("coef_infer_frob_nnls", np.zeros((0, 0)))),
                    coef_infer_kl_mu   =(res.get("coef_infer_kl_mu",    np.zeros((0, 0)))),
                    coef_infer_is_mu   =(res.get("coef_infer_is_mu",    np.zeros((0, 0)))),
                    ray_pref_idx=ray_diag.get("ray_pref_idx", np.array([], int)),
                    ray_max_cos =ray_diag.get("ray_max_cos",  np.array([], float)),
                    rand_pref_idx=ray_diag.get("rand_pref_idx", np.array([], int)),
                    rand_max_cos =ray_diag.get("rand_max_cos",  np.array([], float)),
                    rand_pref_deg=ray_diag.get("rand_pref_deg", np.array([], float)),
                    extra_json=json.dumps(
                        {k: v for k, v in res.items()
                         if k not in ("coef", "proj", "rays", "model",
                                      "X_centered", "pca_mean", "singular_values")
                         and not str(k).startswith("coef_infer_")},
                        default=float,
                    ),
                    cfg_json=json.dumps(vars(args)),
                    G_in=G_in_run,
                    G_out=G_out_run,
                    run_idx=np.array([run_idx], int),
                    run_seed=np.array([run_seed], int),
                )

                # Accumulate for aggregate
                all_pref.append(pref)
                all_width.append(width)
                all_hti.append(hti)
                if rays.size > 0:
                    all_rays.append(rays)
                all_R.append(R)
                all_G_in.append(G_in_run)
                all_G_out.append(G_out_run)
                if ray_diag.get("ray_pref_idx", np.array([])).size > 0:
                    all_ray_pref_idx.append(ray_diag["ray_pref_idx"])
                    all_ray_max_cos.append(ray_diag["ray_max_cos"])

            except Exception as e:
                (rdir / "SKIPPED.txt").write_text(
                    f"Method '{m}' run {run_idx} failed.\nError: {repr(e)}\n\n"
                    f"Traceback:\n{traceback.format_exc()}\n"
                )
                continue

        # ── aggregate across runs ─────────────────────────────────────────────
        if not all_pref:
            (method_dir / "SKIPPED.txt").write_text(
                f"All {n_runs} runs of method '{m}' failed.\n"
            )
            continue

        agg_dir = method_dir / "aggregate"
        agg_dir.mkdir(parents=True, exist_ok=True)

        pref_all  = np.concatenate(all_pref)   # (n_runs*K,)
        width_all = np.concatenate(all_width)
        hti_all   = np.concatenate(all_hti)
        rays_all  = (np.vstack(all_rays)
                     if all_rays
                     else np.zeros((0, X2pos.shape[1]), float))

        # ------------------------------------------------------------------
        # Aggregate across runs: treat *all runs as one pooled population*
        # ------------------------------------------------------------------
        # all_R entries are (A, K_run). Pool units across runs by concatenating columns.
        # This is the correct way to combine populations; averaging responses or MDS
        # coordinates across runs is not meaningful for geometry.
        R_pool = np.concatenate(all_R, axis=1)  # (A, sum_k)

        # (Optional) keep the mean response across runs for legacy comparisons only.
        R_mean = np.mean(np.stack(all_R, axis=0), axis=0)  # (A, K_run)

        # Tuning metrics for the pooled population (preferred angle, HTI, width)
        pref_agg, hti_agg, width_agg = compute_tuning(theta, R_pool, width_cfg)

        # Mean input metric across runs (input manifolds can differ if embedding is stochastic)
        G_in_mean = np.mean(np.stack(all_G_in, axis=0), axis=0)  # (A,)

        # Output metric for the pooled population (sum-of-squares across all pooled units)
        G_out_pool = induced_metric_1d(R_pool, theta)

        # Legacy/diagnostic: mean of per-run output metrics, and metric from R_mean
        G_out_mean = np.mean(np.stack(all_G_out, axis=0), axis=0)   # (A,)
        G_out_from_Rmean = induced_metric_1d(R_mean, theta)

        # --- POOLED POPULATION (this is the one you care about): 6 panels ---
        plot_manifold_metric_comparison(
            theta, G_in_mean, G_out_pool,
            agg_dir / "manifold_metric_comparison_pooled.png",
            title=f"{tag} (pooled population over {len(all_R)} runs): input vs output manifold metric",
            pref=pref_agg,
            width=width_agg,
        )

        # --- DIAGNOSTIC ONLY: mean of per-run metrics (keep 3 panels; no matching pref/width) ---
        plot_manifold_metric_comparison(
            theta, G_in_mean, G_out_mean,
            agg_dir / "manifold_metric_comparison_mean.png",
            title=f"{tag} (mean of per-run metrics; diagnostic only)",
        )

        # --- MEAN RESPONSE (diagnostic but self-consistent): 6 panels if you compute pref/width from R_mean ---
        pref_meanR, hti_meanR, width_meanR = compute_tuning(theta, R_mean, width_cfg)
        plot_manifold_metric_comparison(
            theta, G_in_mean, G_out_from_Rmean,
            agg_dir / "manifold_metric_comparison_Rmean.png",
            title=f"{tag} (from mean response; diagnostic only)",
            pref=pref_meanR,
            width=width_meanR,
        )
# Aggregate plots
        plot_pref_hist(pref_all, agg_dir / "pref_hist_pooled.png",
                       title=f"{tag} (pooled {n_runs} runs): preferred θ")
        plot_width_hist(np.rad2deg(width_all), agg_dir / "width_hist_pooled.png",
                        title=f"{tag} (pooled {n_runs} runs): width")
        plot_pref_hist(pref_agg, agg_dir / "pref_hist_mean_response.png",
                       title=f"{tag} (mean response): preferred θ")

        # Width vs preferred θ — the key diagnostic requested
        plot_width_by_pref(pref_all, np.rad2deg(width_all),
                           agg_dir / "width_by_pref_pooled.png",
                           title=f"{tag} (pooled {n_runs} runs): width vs preferred θ",
                           theta_grid=theta, inv_sqrt_G_in=1.0/np.sqrt(np.maximum(G_in_mean, 1e-30)))

        # Scatter: pooled width vs input metric at preferred theta
        plot_width_vs_inv_sqrtGin(pref_all, np.rad2deg(width_all), theta, G_in_mean,
                                  agg_dir / "width_vs_inv_sqrtGin_pooled.png",
                                  title=f"{tag} (pooled {n_runs} runs): width vs 1/sqrt(G_in) @ θ_pref")

        # Collect for publication summary figure
        method_rows_for_pubfig.append({
            "tag": tag,
            "pref_all": pref_all,
            "width_all": width_all,
            "theta": theta,
            "G_in": G_in_mean,
        })
        plot_width_by_pref(pref_agg, width_agg,
                            agg_dir / "width_by_pref_mean_response.png",
                            title=f"{tag} (mean response): width vs preferred θ",
                            theta_grid=theta, inv_sqrt_G_in=1.0/np.sqrt(np.maximum(G_in_mean, 1e-30)))

        # Scatter: mean-response widths vs input metric at preferred theta
        plot_width_vs_inv_sqrtGin(pref_agg, width_agg, theta, G_in_mean,
                                  agg_dir / "width_vs_inv_sqrtGin_mean_response.png",
                                  title=f"{tag} (mean response): width vs 1/sqrt(G_in) @ θ_pref")

        # Aggregate width-vs-metric scatter (pooled)
        pref_deg_all = np.rad2deg(pref_all) % 360.0
        pref_idx_all = np.array(
            [np.argmin(np.abs(((th_deg - p + 180) % 360) - 180)) for p in pref_deg_all]
        )
        G_at_pref_all = G_in_mean[pref_idx_all]
        fig, ax = plt.subplots(1, 1, figsize=(6.2, 4.6))
        ax.scatter(G_at_pref_all, np.rad2deg(width_all), s=8, alpha=0.2)
        ax.set_xlabel(r"input metric at pref: $||dX_{in}/d\theta||^2$")
        ax.set_ylabel("width (deg)")
        ax.set_title(f"{tag} (pooled {n_runs} runs): width vs input metric")
        ax.grid(alpha=0.2, linestyle=":")
        fig.tight_layout()
        savefig(fig, agg_dir / "width_vs_metric_pooled.png")
        savefig(fig, agg_dir / "width_vs_metric_pooled.svg", bbox_inches="tight")

        # Aggregate RDM/MDS from mean response
        D_code_agg    = compute_rdm(R_pool, metric=rdm_metric)
        Y_code_mds_agg = run_mds_2d(D_code_agg)
        plot_rdm(D_code_agg, agg_dir / "code_rdm_pooled_population.png",
                 title=f"{tag} pooled-population code RDM ({rdm_metric})")
        plot_mds2(Y_code_mds_agg, theta, agg_dir / "code_mds2d_pooled_population.png",
                  title=f"{tag} pooled-population code MDS ({rdm_metric})")
        plot_rdm_pair(D_input, D_code_agg, agg_dir / "rdm_input_vs_code_pooled.png",
                      title_left=f"Input canonical ({rdm_metric})",
                      title_right=f"{tag} pooled-population code ({rdm_metric})")
        plot_mds_pair(Y_input_mds, Y_code_mds_agg, theta,
                      agg_dir / "mds2D_input_vs_code_pooled.png",
                      title_left=f"Input canonical ({rdm_metric})",
                      title_right=f"{tag} pooled-population code ({rdm_metric})")

        # Aggregate ray diagnostics (pooled rays vs random).
        # Use the canonical (base_seed) X2pos as a stable reference manifold
        # for the aggregate cosine comparison — the per-run manifolds differ
        # slightly across runs, and X2pos is the one saved in the global npz.
        ray_diag_agg: Dict = {}
        if rays_all.size > 0 and int(args.n_random_rays) > 0:
            ray_diag_agg = plot_ray_vs_random(
                theta, X2pos, rays_all,
                rng=np.random.default_rng([base_seed + 77777, m_idx]),
                n_random=int(args.n_random_rays),
                random_kind=str(args.random_ray_kind),
                out_dir=agg_dir,
                tag=f"{tag}_agg",
                dirichlet_alpha=float(args.dirichlet_alpha),
            )

        # Save aggregate summary (keys match MST visualizer's load_mst_source expectations)
        np.savez(
            agg_dir / "aggregate_summary.npz",
            # Keys expected by manifold_coverage_visualizer.load_mst_source:
            pref_all_rad=pref_all,
            # Additional aggregate arrays:
            pref_pooled_rad=pref_agg,
            width_all=width_all,
            width_pooled=width_agg,
            hti_all=hti_all,
            hti_pooled=hti_agg,
            rays_all=rays_all,
            R_pool=R_pool,
            G_in_mean=G_in_mean,
            G_out_mean=G_out_mean,
            G_out_from_Rmean=G_out_from_Rmean,
            D_code_agg=D_code_agg,
            Y_code_mds_agg=Y_code_mds_agg,
            n_runs=np.array([len(all_pref)], int),
            K_per_run=np.array([all_pref[0].size for all_pref in [all_pref]], int),
            ray_pref_idx_agg=ray_diag_agg.get("ray_pref_idx", np.array([], int)),
            ray_max_cos_agg=ray_diag_agg.get("ray_max_cos",   np.array([], float)),
            cfg_json=json.dumps(vars(args)),
            theta=theta,
        )

        # Also save a top-level method_bundle.npz from the aggregate so that
        # manifold_coverage_visualizer.load_ellipse_source (which reads
        # method_*/method_bundle.npz) still works without changes.
        np.savez(
            method_dir / "method_bundle.npz",
            theta=theta,
            pref=pref_all,          # pooled across runs
            width=width_all,
            hti=hti_all,
            rays=rays_all,
            responses=R_pool,       # pooled population responses across runs
            responses_mean=R_mean,  # diagnostic only (mean response across runs)
            D_input=D_input, Y_input_mds=Y_input_mds,
            D_code=D_code_agg,  Y_code_mds=Y_code_mds_agg,
            coef=np.zeros((0, 0)),
            proj=np.zeros((0, 0)),
            coef_infer_frob_nnls=np.zeros((0, 0)),
            coef_infer_kl_mu=np.zeros((0, 0)),
            coef_infer_is_mu=np.zeros((0, 0)),
            ray_pref_idx=ray_diag_agg.get("ray_pref_idx", np.array([], int)),
            ray_max_cos =ray_diag_agg.get("ray_max_cos",  np.array([], float)),
            rand_pref_idx=ray_diag_agg.get("rand_pref_idx", np.array([], int)),
            rand_max_cos =ray_diag_agg.get("rand_max_cos",  np.array([], float)),
            rand_pref_deg=ray_diag_agg.get("rand_pref_deg", np.array([], float)),
            G_in=G_in_mean,
            G_out=G_out_from_Rmean,
            extra_json=json.dumps({"n_runs": len(all_pref)}, default=float),
            cfg_json=json.dumps(vars(args)),
        )

    # ── global summary plots ──────────────────────────────────────────────────
    if representative_R is None:
        representative_R = X2pos[:, : min(32, X2pos.shape[1])]

    plot_manifolds(theta, Z, X2pos, representative_R, out_dir / "manifolds_rdm_mds",
                   title=f"{manifold_kind} pipeline manifolds (representative code, run 0)", rdm_metric=rdm_metric)

    # Method overlay: use pooled prefs from each method's top-level bundle (aggregate)
    bins = np.linspace(0, 360, 37)
    fig, ax = plt.subplots(1, 1, figsize=(11, 4.2))
    for m in methods:
        f = out_dir / f"method_{m}" / "method_bundle.npz"
        if not f.exists():
            continue
        dat = np.load(f)
        th = np.rad2deg(dat["pref"]) % 360.0
        ax.hist(th[~np.isnan(th)], bins=bins, histtype="step", linewidth=2.0, label=m)
    ax.set_xlabel("preferred θ (deg)")
    ax.set_ylabel("count")
    ax.set_title(f"Preferred θ comparison across methods (pooled {n_runs} runs each)")
    ax.legend(frameon=False, ncol=2)
    ax.grid(alpha=0.2, linestyle=":")
    fig.tight_layout()
    savefig(fig, out_dir / "compare_pref_hist.png")
    savefig(fig, out_dir / "compare_pref_hist.svg", bbox_inches="tight")

    # Cross-method manifold metric overlay: G_out normalised to max, plotted vs theta.
    # Flat lines = metric-preserving; peaked = manifold stretched in that region.
    th_deg_global = np.rad2deg(theta) % 360.0
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.2))
    for m in methods:
        f = out_dir / f"method_{m}" / "method_bundle.npz"
        if not f.exists():
            continue
        dat = np.load(f)
        if "G_out" not in dat or "G_in" not in dat:
            continue
        G_o = dat["G_out"]
        G_i = dat["G_in"]
        eps = 1e-30
        axes[0].plot(th_deg_global, G_o / (G_o.max() + eps), linewidth=1.5, label=m)
        axes[1].plot(th_deg_global, G_o / (G_i + eps), linewidth=1.5, label=m)
    # Add G_in reference line
    if "G_in" in np.load(out_dir / "manifold_conic_viewpoint_global.npz"):
        G_in_ref = np.load(out_dir / "manifold_conic_viewpoint_global.npz")["G_in"]
        axes[0].plot(th_deg_global, G_in_ref / (G_in_ref.max() + 1e-30),
                     "k--", linewidth=1.5, alpha=0.6, label="input (canonical)")
        axes[1].axhline(1.0, color="k", linestyle="--", linewidth=1.0, alpha=0.5,
                        label="isometric (ratio=1)")
    for i, (ax, ylabel, ttl) in enumerate(zip(
        axes,
        ["normalised $G_{out}$", r"$G_{out} / G_{in}$"],
        ["Output metric shape (normalised)", "Local magnification ratio"],
    )):
        ax.set_xlabel("θ (deg)")
        ax.set_ylabel(ylabel)
        ax.set_title(ttl)
        ax.legend(frameon=False, fontsize=8, ncol=2)
        ax.grid(alpha=0.2, linestyle=":")
    fig.suptitle("Manifold metric comparison across methods", y=1.01)
    fig.tight_layout()

    savefig(fig, out_dir / "compare_manifold_metric.png")
    savefig(fig, out_dir / "compare_manifold_metric.svg", bbox_inches="tight")
    # Publication summary figure across all methods
    if len(method_rows_for_pubfig) > 0:
        plot_pub_summary_figure(
            method_rows_for_pubfig,
            out_dir / "FIG_pub_summary.pdf",
            fig_title="Toy manifold: preferred angle, widths, and input-metric coupling",
            bins_deg=20.0,
            metric_bins=10,
        )
        plot_pub_summary_figure(
            method_rows_for_pubfig,
            out_dir / "FIG_pub_summary.png",
            fig_title="Toy manifold: preferred angle, widths, and input-metric coupling",
            bins_deg=20.0,
            metric_bins=10,
        )

# ----------------------------- argument parsing -----------------------------

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--A", "--n_theta", dest="A", type=int, default=720)
    ap.add_argument("--manifold", type=str, default="ellipse", choices=["ellipse", "circle_warped"],
                    help="Latent manifold type: ellipse (original) or circle_warped (true circle with nonuniform point spacing).")
    ap.add_argument("--a", type=float, default=1.7)
    ap.add_argument("--b", type=float, default=0.5)
    ap.add_argument("--ellipse_rot_deg", type=float, default=0.0)
    ap.add_argument("--circle_radius", type=float, default=1.0)
    ap.add_argument("--circle_rot_deg", type=float, default=0.0)
    ap.add_argument("--warp_mode", type=str, default="sinusoid", choices=["none", "sinusoid", "density", "power"])
    ap.add_argument("--warp_amp", type=float, default=0.35,
                    help="Warp strength for circle_warped. Larger values create stronger local compression/stretch.")
    ap.add_argument("--warp_freq", type=int, default=2,
                    help="Number of compression/expansion cycles around the circle for sinusoid/density warp modes.")
    ap.add_argument("--warp_phase_deg", type=float, default=0.0,
                    help="Angular phase offset controlling where compression/stretch occurs.")
    ap.add_argument("--power_compress", type=float, default=2.0,
                    help="Compression exponent for warp_mode=power.")
    ap.add_argument("--density_mix", type=float, default=0.6,
                    help="Blend factor for warp_mode=density.")

    ap.add_argument("--D", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=374)
    ap.add_argument("--n_runs", type=int, default=5,
                    help="Number of independent runs per method (different seeds). Default: 5.")
    ap.add_argument("--ica_var_threshold", type=float, default=0.99,
                    help="Cumulative variance fraction to keep in PCA pre-whitening before ICA "
                         "(default 0.99). Determines n_signal = number of signal PCs.")
    ap.add_argument("--ica_n_components", type=int, default=None,
                    help="Number of ICA components to find within the signal subspace "
                         "(default: min(K, n_signal)).  For a 2D low-dimensional latent manifold n_signal is often 2, so "
                         "this defaults to 2 regardless of K.")
    ap.add_argument("--ica_fill_mode", type=str, default="subspace_random",
                    choices=["subspace_random", "pca_subspace", "zeros"],
                    help="How to fill K - K_ica remaining output neurons. "
                         "subspace_random (default): K-K_ica random directions sampled "
                         "uniformly from the signal subspace, half-wave rectified -- every "
                         "neuron is genuinely tuned and contributes to the histogram. "
                         "pca_subspace: fill with the PCA basis directions themselves. "
                         "zeros: old behaviour, silent neurons that appear as NaN in prefs.")
    ap.add_argument("--ambient_rot", action="store_true")

    # ── embedding strategy ──────────────────────────────────────────────────
    ap.add_argument(
        "--embedding", type=str, default="isonormal",
        choices=["isonormal", "rbf", "cosine_tuning", "softmax", "log_linear"],
        help=(
            "How to map the 2D latent manifold into R^D. "
            "isonormal: linear isometric projection + rectify + row-norm (default, "
            "preserves distances exactly but creates near-uniform dense rows). "
            "rbf: Gaussian bumps at random latent centres (sparse, amplitude = "
            "proximity; fixes KL/IS assumption mismatch). "
            "cosine_tuning: half-rectified cosine to random preferred directions "
            "(50%% sparsity at power=1, sharpened at power>1; no row normalisation). "
            "softmax: linear projection + softmax (rows sum to 1; exact KL generative "
            "model; beta controls temperature/sparsity). "
            "log_linear: exp(W.z) + baseline (log-space isometric; Poisson-rate model; "
            "exact KL generative model without sum-to-1 constraint)."
        ),
    )
    # isonormal-specific
    ap.add_argument("--rectify", type=str, default="shift", choices=["none", "shift", "relu", "softplus"])
    ap.add_argument("--shift_eps", type=float, default=1e-3)
    ap.add_argument("--norm", type=str, default="row_l2",
                    choices=["none", "row_l2", "row_l1", "divisive_mean", "divisive_sum"])
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--norm_eps", type=float, default=1e-6)
    # rbf-specific (rbf_sigma is shared with kmeans_rbf method)
    ap.add_argument("--rbf_center_std_scale", type=float, default=1.0,
                    help="Scale factor on latent std for RBF centre placement (default 1.0).")
    # cosine_tuning-specific
    ap.add_argument("--cosine_power", type=float, default=1.0,
                    help="Sharpening exponent for cosine_tuning embedding (default 1.0 = linear half-wave).")
    # softmax-specific
    ap.add_argument("--softmax_beta", type=float, default=10.0,
                    help="Inverse temperature for softmax embedding (default 10.0; higher = sparser).")
    # log_linear-specific
    ap.add_argument("--log_linear_scale", type=float, default=1.0,
                    help="Weight scale for log_linear embedding (default 1.0).")
    ap.add_argument("--log_linear_baseline", type=float, default=0.1,
                    help="Additive baseline for log_linear embedding (default 0.1, prevents exact zeros).")

    ap.add_argument("--tau_rel", type=float, default=0.05)

    ap.add_argument("--methods", type=str,
                    default="nmf_fro,nnls_random",
                    help="nmf_fro,nmf_kl,nmf_is,nmf_sparse,nnls_random,nnls_random_sum1,kmeans_rbf,ica_relu,nn_pca")
    ap.add_argument("--K", type=int, default=64)
    ap.add_argument("--max_iter", type=int, default=1200)

    ap.add_argument("--l1_ratio", type=float, default=0.3)
    ap.add_argument("--alpha_W", type=float, default=0.0)
    ap.add_argument("--alpha_H", type=float, default=0.0)

    ap.add_argument("--n_random_rays", type=int, default=5000)
    ap.add_argument("--random_ray_kind", type=str, default="absnormal",
                    choices=["absnormal", "uniform", "dirichlet"])
    ap.add_argument("--dirichlet_alpha", type=float, default=1.0)

    ap.add_argument("--rbf_sigma", type=float, default=None)

    ap.add_argument("--response_space", type=str, default="auto", choices=["auto", "coef", "proj", "infer"],
                    help="Analyze raw coefficients, projection responses, or inferred coefficients on fixed dictionary.")
    ap.add_argument("--coef_infer_loss", type=str, default="frob_nnls", choices=["frob_nnls", "kl_mu", "is_mu"],
                    help="Loss for fitting coefficients H to MT layer X with fixed rays W when --response_space infer.")
    ap.add_argument("--coef_infer_mu_iters", type=int, default=200,
                    help="Iterations for multiplicative-update coefficient inference (KL/IS).")
    ap.add_argument("--coef_infer_eps", type=float, default=1e-9)
    ap.add_argument("--save_all_inferred", action="store_true",
                    help="Also save all three inferred coefficient matrices (frob_nnls, kl_mu, is_mu) when rays are available.")
    ap.add_argument("--infer_methods_scope", type=str, default="nnls", choices=["nnls", "all"],
                    help="Apply fixed-dictionary coefficient inference only to NNLS methods (default) or to all methods with rays.")
    ap.add_argument("--rdm_metric", type=str, default="cosine", choices=["euclidean", "cosine", "correlation"],
                    help="Distance metric for RDM / 2D MDS plots.")

    ap.add_argument("--width_baseline_mode", type=str, default="tailmean", choices=["min", "percentile", "tailmean"])
    ap.add_argument("--width_baseline_q", type=float, default=0.1)
    ap.add_argument("--width_tail_frac", type=float, default=0.2)
    ap.add_argument("--width_smooth_sigma", type=float, default=1.0)
    ap.add_argument("--width_upsample", type=int, default=4)

    return ap.parse_args()



# -----------------------------------------------------------------------------
# Publication-quality summary figure (multi-method)
# -----------------------------------------------------------------------------

def _panel_label(ax, label: str):
    ax.text(-0.10, 1.04, label, transform=ax.transAxes,
            fontsize=12, fontweight="bold", va="bottom", ha="left")

def _circular_hist(ax, pref_rad: np.ndarray, bins_deg: float = 20.0, color="0.25"):
    pref = (np.rad2deg(np.asarray(pref_rad, float)) % 360.0)
    edges = np.arange(0, 360 + bins_deg, bins_deg)
    counts, _ = np.histogram(pref[np.isfinite(pref)], bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax.bar(centers, counts, width=bins_deg * 0.95, align="center", color=color, alpha=0.85)
    ax.set_xlim(0, 360)
    ax.set_xlabel("preferred θ (deg)")
    ax.set_ylabel("count")

def _binned_stats(x: np.ndarray, y: np.ndarray, bins: np.ndarray, use_median: bool = True):
    xc = 0.5 * (bins[:-1] + bins[1:])
    cen = np.full_like(xc, np.nan, dtype=float)
    spread = np.full_like(xc, np.nan, dtype=float)
    for i in range(len(xc)):
        m = (x >= bins[i]) & (x < bins[i+1]) & np.isfinite(x) & np.isfinite(y)
        if m.sum() < 5:
            continue
        yi = y[m]
        if use_median:
            med = np.median(yi)
            mad = np.median(np.abs(yi - med)) * 1.4826
            cen[i] = med
            spread[i] = mad
        else:
            cen[i] = np.mean(yi)
            spread[i] = np.std(yi)
    return xc, cen, spread

def plot_pub_summary_figure(method_rows: list, out_path: Path,
                            *, fig_title: str = "Toy manifold: tuning statistics vs input-metric",
                            bins_deg: float = 20.0,
                            metric_bins: int = 10):
    n = len(method_rows)
    if n == 0:
        return

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
    })

    fig, axes = plt.subplots(nrows=n, ncols=3, figsize=(11.5, 3.4 * n), constrained_layout=True)
    if n == 1:
        axes = np.array([axes])

    fig.suptitle(fig_title, fontweight="bold", y=1.02)

    for r, row in enumerate(method_rows):
        tag = row["tag"]
        pref = row["pref_all"]
        width = row["width_all"]
        theta = row["theta"]
        Gin = row["G_in"]
        invg = 1.0 / np.sqrt(np.maximum(Gin, 1e-30))
        th_deg = np.rad2deg(theta) % 360.0

        # Panel A: preferred-angle density
        ax = axes[r, 0]
        _circular_hist(ax, pref, bins_deg=bins_deg, color="0.3")
        ax.set_title(f"{tag}: preferred θ")
        if r == 0:
            _panel_label(ax, "A")

        # Panel B: width vs preferred θ + 1/sqrt(Gin) overlay
        ax = axes[r, 1]
        pref_deg = (np.rad2deg(np.asarray(pref, float)) % 360.0)
        wd = np.asarray(width, float)
        ok = np.isfinite(pref_deg) & np.isfinite(wd)
        ax.scatter(pref_deg[ok], wd[ok], s=12, alpha=0.35)
        bins = np.arange(0, 360 + bins_deg, bins_deg)
        xc, cen, spread = _binned_stats(pref_deg[ok], wd[ok], bins=bins, use_median=False)
        ax.plot(xc, cen, linewidth=2.3)
        ax.fill_between(xc, cen - spread, cen + spread, alpha=0.20)
        ax.set_xlim(0, 360)
        ax.set_xlabel("preferred θ (deg)")
        ax.set_ylabel("FWHM width (deg)")
        ax.set_title("width vs preferred θ")
        ax.grid(True, alpha=0.18)

        axr = ax.twinx()
        order = np.argsort(th_deg)
        axr.plot(th_deg[order], invg[order], color="k", linewidth=1.8, alpha=0.70)
        axr.set_ylabel(r"$1/\sqrt{G_{in}}$ (arb.)")
        axr.grid(False)

        if r == 0:
            _panel_label(ax, "B")

        # Panel C: width vs metric @ pref
        ax = axes[r, 2]
        inv_at_pref = np.full_like(wd, np.nan, dtype=float)
        th = (theta % (2*np.pi))
        for i in np.where(ok)[0]:
            d = np.angle(np.exp(1j*(th - np.deg2rad(pref_deg[i]))))
            j = int(np.argmin(np.abs(d)))
            inv_at_pref[i] = float(invg[j])

        ok3 = ok & np.isfinite(inv_at_pref)
        ax.scatter(inv_at_pref[ok3], wd[ok3], s=14, alpha=0.55)
        rpear = float(np.corrcoef(inv_at_pref[ok3], wd[ok3])[0,1]) if ok3.sum() >= 5 else np.nan
        rspear = float(spearmanr(inv_at_pref[ok3], wd[ok3]).correlation) if ok3.sum() >= 5 else np.nan

        xb = np.linspace(np.nanmin(inv_at_pref[ok3]), np.nanmax(inv_at_pref[ok3]), metric_bins + 1)
        xc2, med, mad = _binned_stats(inv_at_pref[ok3], wd[ok3], bins=xb, use_median=True)
        ax.plot(xc2, med, linewidth=2.3)
        ax.fill_between(xc2, med - mad, med + mad, alpha=0.20)

        ax.set_xlabel(r"$1/\sqrt{G_{in}(\theta_{pref})}$ (arb.)")
        ax.set_ylabel("FWHM width (deg)")
        ax.set_title(f"width vs metric  (P={rpear:.2f}, S={rspear:.2f})")
        ax.grid(True, alpha=0.18)

        if r == 0:
            _panel_label(ax, "C")

    savefig(fig, out_path)
    savefig(fig, out_path.with_suffix(".svg"), bbox_inches="tight")
    

def main():
    args = parse_args()
    run_all(args)
        

if __name__ == "__main__":
    main()