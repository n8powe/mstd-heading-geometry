import numpy as np
import matplotlib.pyplot as plt
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import interp1d
#from flow_generation import generate_optic_flow_beyeler, generate_dataset_beyeler
from scipy.ndimage import label
from scipy.stats import spearmanr, pearsonr

from anisotropy_utils import (
    run_anisotropy_suite, headings_to_vectors,plot_isotropy_maps, jacobian_isotropy, 
    run_anisotropy_in_feature_space, normalize_features, 
    mst_distance_consistency, geodesic_vs_gc_with_scaling, mst_pref_from_W,
    mds3d_of_mt, mst_pref_local_vs_global_stats, reconstruction_contributions,
    sample_map_at_prefs, boundary_score_mds, plot_contribution_correlations,
    plot_pref_vs_global_hist, overlay_contrib_on_mds3d,overlay_contrib_on_stretch_map, mds3d_of_mst,
    wei_metric_from_responses, plot_wei_metric_maps, mds2d_of_mt, mds2d_ring_MT,
    mds2d_ring_MST_NMF
)

def get_mt_vec(az_deg: float, el_deg: float):
    v = az_el_to_vector(az_deg, el_deg, magnitude=4.0)
    w = np.zeros(3)  # translation-only; change if you want rotation
    flow = generate_optic_flow(v=v, w=w, grid_size=(15,15), focal_length=16,
                               depth_planes=[2,4,8,16,32], add_noise=False)
    return beyeler_mt(flow).reshape(-1)  # 1D MT population response

class SimoncelliApproxMT(nn.Module):
    def __init__(self, num_directions=24, kernel_size=15):
        super().__init__()
        self.kernel_size = kernel_size

        angles = np.linspace(0, 2 * np.pi, num_directions, endpoint=False)
        self.directions = [(np.cos(a), np.sin(a)) for a in angles]

        # Simple Gaussian-like kernel for smoothing
        x = np.linspace(-2, 2, kernel_size)
        g = np.exp(-x**2)
        g = np.outer(g, g)
        g /= g.sum()
        g_tensor = torch.tensor(g, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # [1,1,k,k]
        self.gaussian_filter = nn.Parameter(g_tensor, requires_grad=False)

    def _create_motion_energy_filters(self):
        size = self.kernel_size
        coords = torch.stack(torch.meshgrid(
            torch.linspace(-1, 1, size),
            torch.linspace(-1, 1, size),
            indexing='ij'
        ), dim=-1)  # (H, W, 2)

        filters = []
        for s in range(1, self.num_speeds + 1):
            for d in range(self.num_dirs):
                theta = 2 * math.pi * d / self.num_dirs
                dx = math.cos(theta)
                dy = math.sin(theta)
                pref_dir = torch.tensor([dx, dy]) * s

                # Spatial cosine grating along preferred direction
                dot = (coords * pref_dir).sum(dim=-1)
                gabor = torch.exp(-coords.pow(2).sum(dim=-1) * 4) * torch.cos(2 * math.pi * dot)

                filters.append(gabor)

        filters = torch.stack(filters).unsqueeze(1)  # (out_channels, 1, H, W)
        return nn.Parameter(filters, requires_grad=False)

    def forward(self, flow):
        """
        Args:
            flow: np.ndarray of shape (H, W, 2), optic flow
        Returns:
            response: torch.Tensor of shape (num_units, H, W)
        """
        if isinstance(flow, np.ndarray):
            flow_tensor = torch.tensor(np.transpose(flow, (2, 0, 1)), dtype=torch.float32).unsqueeze(0)  # [1, 2, H, W]
        else:
            raise TypeError("Expected input flow as numpy array with shape (H, W, 2)")

        flow_x = flow_tensor[:, 0:1]  # [1, 1, H, W]
        flow_y = flow_tensor[:, 1:2]  # [1, 1, H, W]

        responses = []
        for u, v in self.directions:
            # Compute directional response as projection: R = u * flow_x + v * flow_y
            # Apply smoothing via Gaussian-like conv filter
            gx = F.conv2d(flow_x, self.gaussian_filter, padding=self.kernel_size // 2)
            gy = F.conv2d(flow_y, self.gaussian_filter, padding=self.kernel_size // 2)

            proj = u * gx + v * gy  # scalar projection
            responses.append(proj)

        out = torch.cat(responses, dim=1).squeeze(0)  # [num_directions, H, W]
        return F.relu(out) 

from sklearn.decomposition import NMF

# === MT MODELS ===
def compute_mt_beyeler(flow, num_dirs=24, speeds=[2, 4, 8, 16]):
    magnitude = np.linalg.norm(flow, axis=-1)
    direction = np.arctan2(flow[..., 1], flow[..., 0])
    sigma_log = 0.5
    mt_responses = []
    for pref_dir in np.linspace(-np.pi, np.pi, num_dirs, endpoint=False):
        dir_response = np.exp(5 * np.cos(direction - pref_dir))
        for s in speeds:
            speed_response = np.exp(-((np.log(magnitude + 1e-6) - np.log(s))**2) / (2 * sigma_log**2))
            mt_responses.append(dir_response * speed_response * magnitude)
    return np.stack(mt_responses, axis=-1)

    magnitude = np.linalg.norm(flow_data, axis=-1)
    direction = np.arctan2(flow_data[..., 1], flow_data[..., 0])
    sigma_log = 0.5
    mt_responses = []
    direction_tuning = np.linspace(-np.pi, np.pi, num_mt_units, endpoint=False)
    for pref_dir in direction_tuning:
        dir_response = np.exp(5 * np.cos(direction - pref_dir))
        for s in speeds:
            speed_response = np.exp(-((np.log(magnitude + 1e-6) - np.log(s))**2) / (2 * sigma_log**2))
            mt_responses.append(dir_response * speed_response * magnitude)
    return np.stack(mt_responses, axis=-1)

import numpy as np

class BeyelerMTModel:
    def __init__(self, num_dirs=8, speeds=[2, 4, 8, 16, 32],
                 norm_mode: str = "l2_global"):
        """
        norm_mode:
          - "none":        no normalization
          - "sum_per_pixel": responses across channels sum to 1 at each pixel
          - "l2_global":   entire population vector (H*W*C) has L2 norm = 1
        """
        self.num_dirs = num_dirs
        self.speeds = speeds
        self.norm_mode = norm_mode

        self.pref_dirs = np.linspace(-np.pi, np.pi, num_dirs, endpoint=False)  # [num_dirs]
        self.directions = np.stack([np.cos(self.pref_dirs),
                                    np.sin(self.pref_dirs)], axis=-1)         # [num_dirs, 2]

        # Fixed tuning params (as in your current model)
        self.dir_gain = 4.5
        self.sigma_log = 1.16
        self.s0 = 0.33

    def __call__(self, flow: np.ndarray) -> np.ndarray:
        """
        flow: [H, W, 2] optic flow (vx, vy).
        returns: [H, W, C] MT responses (C = num_dirs * len(speeds)),
                 normalized per `norm_mode`.
        """
        #H, W = flow.shape
        mag = np.linalg.norm(flow, axis=-1)           # [H,W]
        direc = np.arctan2(flow[..., 1], flow[..., 0])# [H,W]

        chans = []
        for pref_dir in self.pref_dirs:
            dir_resp = np.exp(self.dir_gain * np.cos(direc - pref_dir) - 1.0)  # [H,W]
            for s in self.speeds:
                speed_resp = np.exp(
                    -(np.log2((mag + self.s0) / (s + self.s0)) ** 2) / (2 * self.sigma_log**2)
                )  # [H,W]
                chans.append(dir_resp * speed_resp)

        mt = np.stack(chans, axis=-1)  # [H,W,C]

        # ---- Normalization options ----
        if self.norm_mode == "sum_per_pixel":
            denom = mt.sum(axis=-1, keepdims=True) + 1e-9
            mt = mt / denom

        elif self.norm_mode == "l2_global":
            # L2 norm over the ENTIRE population (H*W*C)
            l2 = np.sqrt(np.sum(mt**2, dtype=np.float64)) + 1e-12
            mt = mt / l2

        # else: "none" -> leave as-is

        return mt


# === FLOW GENERATOR ===
def az_el_to_vector(azimuth_deg, elevation_deg, magnitude=4.0):
    az = np.radians(azimuth_deg)
    el = np.radians(elevation_deg)
    x = np.cos(el) * np.cos(az)
    y = -np.sin(el)
    z = np.cos(el) * np.sin(az)
    return np.array([x, y, z]) * magnitude


def generate_optic_flow(v, w, grid_size=(15, 15), focal_length=16, depth_planes=[2, 4, 8, 16, 32], add_noise=False, noise_std=1.25):
    v = np.array([-v[0], -v[1], v[2]])
    w = np.array([w[0], -w[1], -w[2]])
    focal_length *= grid_size[0] / 15
    H, W = grid_size
    fx = fy = focal_length
    cx = W / 2
    cy = H / 2
    x = np.linspace(0, W - 1, W)
    y = np.linspace(0, H - 1, H)
    X, Y = np.meshgrid(x, y)
    x_n = (X - cx) / fx
    y_n = (Y - cy) / fy

    u_total = np.zeros_like(X)
    v_total = np.zeros_like(Y)
    for Z in depth_planes:
        u_t = (v[0] + x_n * v[2]) / Z
        v_t = (v[1] + y_n * v[2]) / Z
        u_r = x_n * y_n * w[0] - (1 + x_n**2) * w[1] + y_n * w[2]
        v_r = (1 + y_n**2) * w[0] - x_n * y_n * w[1] - x_n * w[2]
        u_total += u_t + u_r
        v_total += v_t + v_r

    u_total /= len(depth_planes)
    v_total /= len(depth_planes)
    flow = np.stack([u_total, v_total], axis=-1)
    if add_noise:
        flow += np.random.normal(0, noise_std, flow.shape)
    return flow

# === Remaining code was in second half

import os
import matplotlib.pyplot as plt
import numpy as np

def save_quiver_examples(flow_list, output_dir="flow_examples"):
    os.makedirs(output_dir, exist_ok=True)

    for idx, (flow, az, el, yaw) in enumerate(flow_list):
        H, W, _ = flow.shape
        X, Y = np.meshgrid(np.arange(W), np.arange(H))
        U, V = flow[..., 0], flow[..., 1]  # Flip y for image display

        plt.figure(figsize=(4, 4))
        plt.quiver(X, Y, U, V, angles="xy", scale_units="xy", scale=1, color="blue")
        plt.gca().invert_yaxis()
        plt.title(f"Az: {az}°, El: {el}°, Yaw: {yaw:.2f}")
        plt.axis("off")
        plt.tight_layout()

        filename = f"flow_az{az}_el{el}_yaw{yaw:.2f}_idx{idx}.png"
        plt.savefig(os.path.join(output_dir, filename))
        plt.close()

def generate_dataset_old(mt_model, azimuths, elevations, yaws, mode="flow", save_examples=True, example_dir="flow_examples", n_examples=30):
    samples = []
    headings = []
    example_flows = []

    if save_examples:
        example_dir = example_dir + "_" + mode
        os.makedirs(example_dir, exist_ok=True)

    count = 0
    for el in elevations:
        for az in azimuths:
            for yaw in yaws:
                v = az_el_to_vector(az, el, magnitude=np.random.uniform(1, 8))
                w = [0, yaw, 0]

                if mode == "flow":
                    w = [np.random.uniform(-0.05, 0.05), yaw, np.random.uniform(-0.05, 0.05)]
                    flow = generate_optic_flow(v, w, add_noise=False)
                elif mode == "flow+noise":
                    w = [np.random.uniform(-0.05, 0.05), yaw, np.random.uniform(-0.05, 0.05)]
                    flow = generate_optic_flow(v, w, add_noise=True)
                elif mode == "noise":
                    H, W = 16, 16
                    flow = np.random.normal(loc=0.0, scale=1, size=(H, W, 2)).astype(np.float32)
                else:
                    raise ValueError(f"Unknown mode: {mode}")

                if save_examples and count < n_examples:
                    example_flows.append((flow.copy(), az, el, yaw))
                    count += 1

                mt_response = mt_model(flow)
                samples.append(mt_response)
                headings.append(az_el_to_vector(az, el))

    if save_examples:
        save_quiver_examples(example_flows, output_dir=example_dir)

    return np.array(samples), np.array(headings)

def generate_dataset(
    mt_model,
    azimuths=None,
    elevations=None,
    yaws=None,
    N=6000,
    mode="flow",
    save_examples=True,
    example_dir="flow_examples",
    n_examples=50,
    bias_to_az=90.0,   # center of bias in degrees
    bias_weight=0.85,   # probability of sampling from the bias
    kappa=9.0          # von Mises concentration parameter
):
    import os
    import numpy as np

    samples = []
    headings = []
    example_flows = []

    if save_examples:
        example_dir = example_dir + "_" + mode
        os.makedirs(example_dir, exist_ok=True)

    def sample_biased_azimuth():
        if np.random.rand() < bias_weight:
            mu = np.deg2rad(bias_to_az % 360.0)
            az_rad = np.random.vonmises(mu=mu, kappa=kappa)
            return np.rad2deg(az_rad) % 360.0
        else:
            return np.random.uniform(0.0, 360.0)

    for i in range(N):
        # Determine azimuth
        if azimuths is not None:
            az = np.random.choice(azimuths)
        elif mode == "bias":
            az = sample_biased_azimuth()
        else:
            az = np.random.uniform(0.0, 359.0)

        el = np.random.uniform(-89, 89) if elevations is None else np.random.choice(elevations)
        yaw = np.random.uniform(-0.1, 0.1) if yaws is None else np.random.choice(yaws)

        v = az_el_to_vector(az, el, magnitude=np.random.uniform(3, 6))

        if mode in ("flow", "bias"):
            w = [np.random.uniform(-0.1, 0.1), yaw, np.random.uniform(-0.1, 0.1)]
            flow = generate_optic_flow(v, w, add_noise=False)
        elif mode == "flow+noise":
            w = [np.random.uniform(-0.1, 0.1), yaw, np.random.uniform(-0.1, 0.1)]
            flow = generate_optic_flow(v, w, add_noise=True)
        elif mode == "noise":
            H, W = 15, 15
            flow = np.random.normal(loc=0.0, scale=1, size=(H, W, 2)).astype(np.float32)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        if save_examples and i < n_examples:
            example_flows.append((flow.copy(), az, el, yaw))

        mt_response = mt_model(flow)
        samples.append(mt_response)
        headings.append(v)

    if save_examples:
        save_quiver_examples(example_flows, output_dir=example_dir)

    return np.array(samples), np.array(headings)
def nmf_per_component_strict_delta(X, H, W, average_over_samples=True):
    """
    Strict (no-refit) contribution per component for a fitted NMF:
      Δ_k = ||H_:k W_k:||_F^2 + 2 * <R, H_:k W_k:>,  R = X - H W
    Vectorized over k. Returns mean Δ over samples if average_over_samples=True.
    """
    X = np.asarray(X, dtype=np.float64)   # [N, D]
    H = np.asarray(H, dtype=np.float64)   # [N, K]
    W = np.asarray(W, dtype=np.float64)   # [K, D]

    R = X - H @ W                         # [N, D]
    h2 = np.sum(H**2, axis=0)             # [K]
    w2 = np.sum(W**2, axis=1)             # [K]
    term1 = h2 * w2                       # [K]
    RWt = R @ W.T                         # [N, K]
    term2 = 2.0 * np.sum(H * RWt, axis=0) # [K]
    delta = term1 + term2                 # [K] (sum over samples)
    if average_over_samples:
        delta = delta / X.shape[0]
    return delta

# === NMF decomposition and HTI analysis ===
def run_nmf_analysis(
    mt_dataset, headings=None, n_components=64, n_runs=14,
    compute_strict_delta=True,          # NEW: compute Δ_k (strict) inside
    delta_on='train',                    # 'train' or 'eval'
    X_eval=None,                         # if delta_on='eval', pass flattened eval MT [N_eval, D]
    nmf_max_iter=1400, nmf_solver='mu',  # same defaults you used
):
    """
    mt_dataset: [N,D] or [N,...] (will be flattened as (N,-1))
    Returns:
        W_all: [n_runs * n_components, D]
        headings: np.array(headings) (unchanged)
        deltas_all (optional): [n_runs * n_components] strict contributions if requested
    """
    # flatten once (works whether already flat or not)
    X_train = mt_dataset.reshape(len(mt_dataset), -1).astype(np.float64)

    all_W = []
    all_delta = []  # optional

    for run in range(n_runs):
        print(f"NMF run {run + 1}/{n_runs}")
        model = NMF(n_components=n_components, init='random',
                    solver=nmf_solver, random_state=run+12, max_iter=nmf_max_iter)
        # Fit on TRAIN set
        H_train = model.fit_transform(X_train)   # [N_train, K]
        W = model.components_.astype(np.float64) # [K, D]
        all_W.append(W)

        if compute_strict_delta:
            if delta_on == 'eval':
                if X_eval is None:
                    raise ValueError("delta_on='eval' but X_eval is None.")
                X_use = np.asarray(X_eval, dtype=np.float64)
                # Get H for the chosen X via the model's nonnegative LS transform
                H_use = model.transform(X_use)   # [N_use, K]
            else:
                # Use training data for Δ
                X_use = X_train
                H_use = H_train

            delta_k = nmf_per_component_strict_delta(X_use, H_use, W, average_over_samples=True)  # [K]
            all_delta.append(delta_k)

    W_all = np.concatenate(all_W, axis=0)  # [n_runs*K, D]

    if compute_strict_delta:
        deltas_all = np.concatenate(all_delta, axis=0)  # [n_runs*K]
        return W_all, np.array(headings), deltas_all

    return W_all, np.array(headings)

def compute_heading_vector(unit_responses, headings):
    # unit_responses: [N_samples]
    # headings: [N_samples, 3]
    return (unit_responses[:, None] * headings).sum(axis=0)

def compute_heading_and_hti(W, X, headings):
    # W: [n_units, MT_features], X: [n_stimuli, MT_features]
    R = X @ W.T  # [n_stimuli, n_units]
    pref_dirs = []
    htis = []

    for i in range(R.shape[1]):
        r = R[:, i]
        vec_sum = np.sum(r[:, None] * headings, axis=0)
        vec_sum /= np.linalg.norm(vec_sum) + 1e-6
        az = np.degrees(np.arctan2(vec_sum[2], vec_sum[0])) % 360
        el = -np.degrees(np.arcsin(vec_sum[1]))
        pref_dirs.append((az, el))

        r_max = np.max(r)
        r_avg = np.mean(r)
        hti = (r_max - r_avg) / (r_max + r_avg + 1e-6)
        htis.append(hti)

    return np.array(pref_dirs), np.array(htis)

# === Visualization ===
def plot_mst_population_tuning(all_prefs, all_htis, prefix="mst"):
    import matplotlib.pyplot as plt
    import numpy as np

    #all_prefs = np.vstack(all_prefs)
    #all_htis = np.concatenate(all_htis)
    print(f"Total MST-like units: {len(all_htis)}")

    # Plot preferred azimuth/elevation directions
    az, el = all_prefs[:, 0], all_prefs[:, 1]
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(az, el, c=all_htis, cmap='viridis', edgecolor='k', s=40)
    plt.xlabel("Preferred Azimuth (deg)")
    plt.ylabel("Preferred Elevation (deg)")
    plt.title("MST Preferred Directions (color = HTI)")
    plt.colorbar(sc, label="HTI")
    plt.xlim(0, 360)
    plt.ylim(-90, 90)
    plt.grid(True)
    plt.tight_layout()
    fname1 = f"{prefix}_population_vector_HTI.png"
    plt.savefig(fname1)
    print(f"Saved: {fname1}")

    # HTI distribution
    plt.figure(figsize=(6, 4))
    plt.hist(all_htis, bins=20, color='steelblue', edgecolor='k')
    plt.xlabel("HTI")
    plt.ylabel("Number of Units")
    plt.title("Heading Tuning Index (HTI) Distribution")
    plt.tight_layout()
    fname2 = f"{prefix}_hti_histogram.png"
    plt.savefig(fname2)
    print(f"Saved: {fname2}")

def plot_mst_population_tuning_mollweide(
    all_prefs,
    all_htis,
    prefix="mst",
    center_azimuth_deg=0.0,   # 0° centered; use 90.0 if you want "forward" in the middle
    s=18,
    cmap="viridis",
    edgecolor="k",
    alpha=0.9,
):
    """
    Plot MST preferred directions (azimuth,elevation) on a Mollweide equal-area projection.
    Inputs:
      all_prefs: ndarray [N,2] with columns [az_deg (0..360), el_deg (-90..90)]
      all_htis : ndarray [N]   color = HTI
      center_azimuth_deg: which azimuth should sit at the center meridian (default 0°).
                          Common alternative: 90° if your convention sets 90° = forward.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    az_deg = np.asarray(all_prefs[:, 0], float)
    el_deg = np.asarray(all_prefs[:, 1], float)
    hti    = np.asarray(all_htis, float)

    # ---- Convert to radians for Mollweide ----
    # Matplotlib Mollweide expects longitudes in [-pi, pi] and latitudes in [-pi/2, pi/2].
    # Shift longitudes so that `center_azimuth_deg` is at 0 rad (center of the map).
    lon_rad = np.deg2rad((az_deg - center_azimuth_deg + 180.0) % 360.0 - 180.0)
    lat_rad = np.deg2rad(np.clip(el_deg, -90.0, 90.0))

    # ---- Plot ----
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="mollweide")

    sc = ax.scatter(lon_rad, lat_rad, c=hti, s=s, cmap=cmap, edgecolors=edgecolor, alpha=alpha)

    # Graticule styling
    ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.6)

    # Nice tick labels in degrees
    def rad_to_deg_labels(vals):
        out = []
        for v in vals:
            d = int(np.rad2deg(v))
            # Wrap to [-180,180]
            d = (d + 180) % 360 - 180
            out.append(f"{d}°")
        return out

    xticks = np.deg2rad(np.arange(-150, 181, 30))
    ax.set_xticks(xticks)
    ax.set_xticklabels(rad_to_deg_labels(xticks))

    yticks = np.deg2rad(np.arange(-60, 61, 30))
    ax.set_yticks(yticks)
    ax.set_yticklabels(rad_to_deg_labels(yticks))

    cbar = fig.colorbar(sc, ax=ax, pad=0.08, fraction=0.04)
    cbar.set_label("HTI")

    # Title clarifies center meridian
    ax.set_title(f"MST Preferred Directions (Mollweide, center @ {center_azimuth_deg:.0f}°)")

    plt.tight_layout()
    out_fname = f"{prefix}_population_vector_HTI_mollweide.png"
    plt.savefig(out_fname, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_fname}")


def generate_test_dataset(mt_model, azimuths, elevations, fixed_yaw=0):
    test_samples = []
    test_headings = []

    for el in elevations:
        for az in azimuths:
            v = az_el_to_vector(az, el)
            w = [0, fixed_yaw, 0]
            flow = generate_optic_flow(v, w, add_noise=False)
            #flow = generate_optic_flow_beyeler(v, w, add_noise=False)
            mt_response = mt_model(flow)
            test_samples.append(mt_response)
            test_headings.append(v)

    return np.array(test_samples), np.array(test_headings)


def compute_fisher_information(R, azimuths, smoothing_sigma=2.5, min_variance=1e-3):
    from scipy.ndimage import gaussian_filter1d
    import numpy as np

    n_stimuli, n_units = R.shape
    azimuths = np.asarray(azimuths)

    # Round azimuths to integer bins
    azimuths_rounded = np.round(azimuths).astype(int)
    unique_az = np.sort(np.unique(azimuths_rounded))

    fi_matrix = np.zeros((len(unique_az), n_units))

    for i, az in enumerate(unique_az):
        idx = np.where(azimuths_rounded == az)[0]
        if len(idx) < 2:
            continue
        var = np.var(R[idx], axis=0)
        var[var < min_variance] = min_variance
        fi_matrix[i] = var

    fi_matrix_smooth = gaussian_filter1d(fi_matrix, sigma=smoothing_sigma, axis=0, mode="wrap")
    dfi = np.gradient(fi_matrix_smooth, axis=0)

    fisher_info = (dfi ** 2) / (fi_matrix_smooth + 1e-3)
    fisher_info = np.nan_to_num(fisher_info, nan=0.0, posinf=0.0, neginf=0.0)

    return fisher_info, unique_az

def plot_fisher_information(fi_vals, prefix="mst"):
    import matplotlib.pyplot as plt
    import numpy as np

    # Clean the FI values
    fi_vals = np.array(fi_vals)
    valid_fi = fi_vals[np.isfinite(fi_vals)]

    if len(valid_fi) == 0:
        print(f"No valid FI values for {prefix}. Skipping plot.")
        return

    plt.figure(figsize=(6, 4))
    plt.hist(valid_fi, bins=20, color='darkorange', edgecolor='k')
    plt.xlabel("Fisher Information")
    plt.ylabel("Number of Units")
    plt.title("MST Fisher Information Distribution")
    plt.tight_layout()
    fname = f"{prefix}_fisher_histogram.png"
    plt.savefig(fname)
    print(f"Saved: {fname}")

def compute_fisher_widths(fi_matrix, azimuths, threshold_ratio=0.5):
    # fi_matrix: [n_stimuli, n_units]
    # azimuths: [n_stimuli]
    n_units = fi_matrix.shape[1]
    widths = np.zeros(n_units)

    for i in range(n_units):
        fi = fi_matrix[:, i]
        max_fi = np.nanmax(fi)
        if max_fi == 0 or np.isnan(max_fi):
            widths[i] = np.nan
            continue
        threshold = threshold_ratio * max_fi
        count = np.sum(fi >= threshold)
        widths[i] = count
    return widths

def plot_population_fisher_all_conditions(fi_dict, azimuths_dict, log_scale=True, use_median=False):
    import matplotlib.pyplot as plt
    import numpy as np

    plt.figure(figsize=(12, 6))

    for key, fi_matrix in fi_dict.items():
        azimuths_eval = np.array(azimuths_dict[key])
        fi_matrix = np.array(fi_matrix)

        # Check matrix shape
        if fi_matrix.shape[0] != len(azimuths_eval):
            print(f"Skipping {key}: mismatch in azimuth/FI shape.")
            continue

        # Clip outliers above 95th percentile per unit
        fi_clipped = np.clip(fi_matrix, 0, np.percentile(fi_matrix, 95, axis=0, keepdims=True))

        if use_median:
            center = np.median(fi_clipped, axis=1)
            spread_low = np.percentile(fi_clipped, 25, axis=1)
            spread_high = np.percentile(fi_clipped, 75, axis=1)
        else:
            center = np.mean(fi_clipped, axis=1)
            spread_low = center - np.std(fi_clipped, axis=1)
            spread_high = center + np.std(fi_clipped, axis=1)

        if log_scale:
            center = np.log10(center + 1e-5)
            spread_low = np.log10(spread_low + 1e-5)
            spread_high = np.log10(spread_high + 1e-5)

        sort_idx = np.argsort(azimuths_eval)
        plt.plot(azimuths_eval[sort_idx], center[sort_idx], label=key)
        plt.fill_between(azimuths_eval[sort_idx], spread_low[sort_idx], spread_high[sort_idx], alpha=0.3)

    plt.title("Fisher Information Tuning Curves")
    plt.xlabel("Azimuth (deg)")
    plt.ylabel("Log₁₀ Mean Fisher Info (±1 SD)" if log_scale else "Mean Fisher Info")
    plt.legend()
    plt.tight_layout()
    plt.savefig("summary_fisher_tuning_curves_cleaned.png")
    plt.close()

def plot_total_fisher_histogram(fi_dict):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    for key, fi in fi_dict.items():
        total_fi_per_unit = np.nansum(fi, axis=0)
        plt.hist(total_fi_per_unit, bins=20, alpha=0.6, label=key, edgecolor='k')

    plt.xlabel("Total Fisher Information per Unit")
    plt.ylabel("Number of Units")
    plt.title("Fisher Information Distribution Across Units")
    plt.legend()
    plt.tight_layout()
    plt.savefig("summary_fisher_histograms.png")
    print("Saved: summary_fisher_histograms.png")

def plot_fisher_widths_histogram(widths_dict):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))
    for key, widths in widths_dict.items():
        widths = np.array(widths)
        widths = widths[np.isfinite(widths)]
        plt.hist(widths, bins=range(1, 11), alpha=0.6, label=key)

    plt.title("Tuning Curve Widths (Fisher Info ≥ 50% Max)")
    plt.xlabel("Number of Azimuths ≥ 50% Max FI")
    plt.ylabel("Number of Units")
    plt.legend()
    plt.tight_layout()
    plt.savefig("summary_fisher_widths_cleaned.png")
    plt.close()


def plot_aligned_population_fisher(fi_dict, azimuths_dict, log_scale=True):
    import numpy as np
    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 6))

    for key, fi_matrix in fi_dict.items():
        azimuths = np.array(azimuths_dict[key])
        fi_matrix = np.array(fi_matrix)

        if fi_matrix.shape[0] != len(azimuths):
            print(f"Skipping {key}: mismatch in azimuths.")
            continue

        n_az = len(azimuths)
        n_units = fi_matrix.shape[1]

        # Normalize azimuth indexing
        az_sort_idx = np.argsort(azimuths)
        fi_matrix = fi_matrix[az_sort_idx]
        azimuths_sorted = azimuths[az_sort_idx]

        # Align each unit’s FI curve by peak
        aligned_fi = []
        for u in range(n_units):
            fi_curve = fi_matrix[:, u]
            peak_idx = np.argmax(fi_curve)
            shift = n_az // 2 - peak_idx
            aligned = np.roll(fi_curve, shift)
            aligned_fi.append(aligned)

        aligned_fi = np.array(aligned_fi)  # [n_units, n_az]
        mean_fi = np.mean(aligned_fi, axis=0)
        std_fi = np.std(aligned_fi, axis=0)

        if log_scale:
            mean_fi = np.log10(mean_fi + 1e-5)
            std_fi = np.log10(std_fi + 1e-5)

        x = np.linspace(-180, 180, n_az, endpoint=False)
        plt.plot(x, mean_fi, label=key)
        plt.fill_between(x, mean_fi - std_fi, mean_fi + std_fi, alpha=0.3)

    plt.title("Aligned Fisher Information Tuning Curves")
    plt.xlabel("Relative Azimuth (Centered on Peak)")
    plt.ylabel("Log₁₀ Fisher Info (±1 SD)" if log_scale else "Fisher Info")
    plt.legend()
    plt.tight_layout()
    plt.savefig("summary_fisher_tuning_curves_cleaned.png")
    plt.close()

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_squared_error
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# --- 1. Visualize receptive field shapes ---
def visualize_rf_shapes(basis_vectors, mt_shape=(4, 24, 16, 16), num_vectors=16, output_file="mst_basis_vectors.png"):
    """
    Visualize MSTd basis vectors. Reshape based on known MT output shapes.
    Handles both Beyeler-style (96 chan) and Simoncelli-style (24 chan) MT outputs.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    valid_shapes = {
        9000: (15, 15, 40),  # Beyeler MT (4 speeds × 24 dirs)
        6144: (15, 15, 24),   # Simoncelli MT (directions only)
    }

    vec_len = basis_vectors.shape[1]
    assert vec_len in valid_shapes, f"Unexpected basis vector size: {vec_len}"
    H, W, C = valid_shapes[vec_len]

    grid_size = int(np.ceil(np.sqrt(num_vectors)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))

    for i, ax in enumerate(axes.flat):
        if i < basis_vectors.shape[0]:
            try:
                rf = basis_vectors[i].reshape(H, W, C)
                proj = rf.mean(axis=-1)
                proj = (proj - proj.min()) / (proj.max() - proj.min() + 1e-6)
                ax.imshow(proj, cmap="viridis", interpolation="nearest")
                ax.set_title(f"Unit {i+1}", fontsize=10)
            except Exception as e:
                ax.text(0.5, 0.5, f"Err: {e}", ha="center", wrap=True)
        ax.axis("off")

    plt.suptitle("MSTd Basis Vectors (mean projection)", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(output_file, dpi=300)
    plt.close()

from sklearn.linear_model import RidgeCV
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

def logistic(x, L, k, x0):
    """Standard logistic function."""
    return L / (1 + np.exp(-k * (x - x0)))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt

def test_heading_discrimination(
    motion_fn,
    mt_model,
    W_all=None,
    base_azimuths=(0, 45, 90, 135, 215, 270, 315),
    offsets=np.arange(0.01, 5, 0.25),
    T=1,
    trials=5,
    jnd_thresh=0.75,
    feature_space="mst",          # 'flow' | 'mt' | 'mst'
    jitter_deg=0.1,               # small heading jitter per trial (deg)
    noise_std=0.1                 # Gaussian noise std added to flow_stack
):
    """
    motion_fn: azimuth_deg -> optic flow stack [T, H, W, 2]   (your generator)
    mt_model : flow_stack  -> MT responses [H, W, C]
    W_all    : [K, D] MST bases (required for feature_space='mst')
    """

    if feature_space == "mst" and W_all is None:
        raise ValueError("feature_space='mst' requires W_all (basis vectors).")

    results = {}
    loo = LeaveOneOut()

    for base_az in base_azimuths:
        accs = []

        for offset in offsets:
            az_pair = (base_az, (base_az + offset) % 360)

            # Build dataset X,y for this 2AFC
            X, y = [], []
            for _ in range(trials):
                for label, az in enumerate(az_pair):
                    print ("Heading Discrim: ", feature_space, base_az, offset, _, label)
                    # small random jitter around the requested azimuth
                    flow_stack = motion_fn(az + np.random.uniform(-jitter_deg, jitter_deg))  # [T,H,W,2]
                    # additive pixel-wise flow noise
                    flow_stack = flow_stack + np.random.normal(0.0, noise_std, size=flow_stack.shape)

                    if feature_space == "flow":
                        # Use raw optic flow as features (flatten all T, both channels)
                        feat = flow_stack.reshape(-1).astype(np.float32)
                        # per-sample L2 normalization (keeps scale comparable)
                        feat /= (np.linalg.norm(feat) + 1e-8)
                        X.append(feat)

                    else:
                        # Compute MT first
                        mt_resp = mt_model(flow_stack)          # [H, W, C]
                        mt_flat = mt_resp.reshape(-1).astype(np.float32)
                        mt_flat /= (np.linalg.norm(mt_flat) + 1e-8)

                        if feature_space == "mt":
                            X.append(mt_flat)
                        elif feature_space == "mst":
                            # Linear readout by NMF bases
                            mst_resp = np.dot(W_all, mt_flat)    # [K]
                            # Optional: standardize later via Pipeline (safer than per-sample L2 here)
                            X.append(mst_resp)
                        else:
                            raise ValueError(f"Unknown feature_space: {feature_space}")

                    y.append(label)

            X = np.stack(X)
            y = np.array(y)

            # Classifier with train-only scaling to avoid any leakage
            clf = Pipeline([
                ("scaler", StandardScaler(with_mean=True, with_std=True)),
                ("logreg", LogisticRegression(solver="liblinear", max_iter=2000))
            ])

            correct = []
            for train_idx, test_idx in loo.split(X):
                clf.fit(X[train_idx], y[train_idx])
                y_pred = clf.predict(X[test_idx])
                correct.append(y_pred[0] == y[test_idx][0])

            accs.append(np.mean(correct))

        accs = np.array(accs)

        # Estimate JND (first crossing of jnd_thresh with linear interpolation)
        jnd = None
        above = np.where(accs >= jnd_thresh)[0]
        if len(above) > 0:
            idx = above[0]
            if idx == 0:
                jnd = float(offsets[idx])
            else:
                x1, x2 = float(offsets[idx - 1]), float(offsets[idx])
                y1, y2 = float(accs[idx - 1]), float(accs[idx])
                jnd = x1 + (jnd_thresh - y1) * (x2 - x1) / (y2 - y1 + 1e-12)

        results[base_az] = {"accs": accs, "jnd": jnd}

    return results


def plot_heading_discrimination(results, offsets, save_path="heading_discrimination.png", title_suffix=""):
    plt.figure(figsize=(8, 5))
    for base_az, res in sorted(results.items()):
        plt.plot(offsets, res["accs"], label=f"Az {base_az}°")
    plt.axhline(0.75, linestyle="--", color="gray", label="75% threshold")
    plt.xlabel("Azimuth Offset (deg)")
    plt.ylabel("Classification Accuracy")
    ttl = "Heading Discrimination" + (f" — {title_suffix}" if title_suffix else "")
    plt.title(ttl)
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

# --- 3. Non-uniform MT distribution support ---
def modify_mt_preference_distribution(mt_model, direction_bias_fn=None):
    """
    Optionally warp MT model's directional preferences. Example bias_fn: lambda x: x**2
    """
    if direction_bias_fn is not None:
        biased_dirs = direction_bias_fn(mt_model.directions)
        norms = np.linalg.norm(biased_dirs, axis=1, keepdims=True)
        mt_model.directions = biased_dirs / (norms + 1e-8)

# --- 4. Use real retinal optic flow ---
def generate_real_retinal_dataset(root_dir, mt_model, max_samples=6000):
    import os
    import random
    import numpy as np
    import cv2
    import glob

    # Recursively find all flow_*.npy files
    flow_paths = glob.glob(os.path.join(root_dir, "**", "flow_*.npy"), recursive=True)
    print(f"Found {len(flow_paths)} flow files in total.")
    if len(flow_paths) == 0:
        raise RuntimeError("No flow_*.npy files found in dataset directory.")

    # Shuffle and sample
    random.shuffle(flow_paths)
    selected_paths = flow_paths[:max_samples]

    responses = []
    for i, path in enumerate(selected_paths):
        try:
            flow = np.load(path)  # shape: (H, W, 2)
            if flow.ndim != 3 or flow.shape[2] != 2:
                print(f"[WARNING] Skipping {path}, invalid shape {flow.shape}")
                continue

            # Resize each channel separately
            flow_x = cv2.resize(flow[..., 0], (15, 15), interpolation=cv2.INTER_AREA)
            flow_y = cv2.resize(flow[..., 1], (15, 15), interpolation=cv2.INTER_AREA)
            flow_ds = np.stack([flow_x, flow_y], axis=-1)  # shape: (16, 16, 2)

            R = mt_model(flow_ds)
            if hasattr(R, 'cpu'):  # Handle torch tensors
                R = R.cpu().numpy()

            responses.append(R.reshape(-1))

        except Exception as e:
            print(f"[ERROR] Skipping {path}: {e}")
            continue

    if len(responses) == 0:
        raise RuntimeError("No valid MT responses were generated. Check flow files and MT model.")

    print(f"Collected {len(responses)} valid MT samples.")
    return np.stack(responses)

# --- 5. Efficient coding interpretation ---
def summarize_efficient_coding_insights(W_all, R):
    """Optional: print summary stats related to efficient coding."""
    pca = PCA()
    Z = pca.fit_transform(StandardScaler().fit_transform(R))
    explained = pca.explained_variance_ratio_
    cumvar = np.cumsum(explained)

    print("\nEfficient Coding Summary:")
    print(f"  Total components: {len(explained)}")
    print(f"  Components explaining 90% variance: {np.searchsorted(cumvar, 0.90)+1}")
    print(f"  Top 5 components: {explained[:5]}")

def quantify_rf_shapes(W_all, mt_shape=(5, 16, 15, 15), save_path=None):
    """
    Compute shape descriptors for each MST unit's receptive field.
    Projects across direction and speed channels to create a 2D spatial map.

    Returns:
        rf_metrics: list of dicts, one per unit
    """
    import numpy as np
    from scipy.ndimage import center_of_mass
    from sklearn.decomposition import PCA
    import pandas as pd

    speeds, directions, H, W = mt_shape
    rf_metrics = []

    for i in range(W_all.shape[0]):
        try:
            rf = W_all[i].reshape(speeds, directions, H, W)  # shape: [4, 24, 16, 16]
            mag_proj = np.mean(rf, axis=(0, 1))  # → shape: [H, W]

            total_act = np.sum(mag_proj)
            threshold = 0.5 * np.max(mag_proj)
            sparsity = np.sum(mag_proj > threshold) / mag_proj.size
            com = center_of_mass(mag_proj)

            yx = np.argwhere(mag_proj > threshold)
            if yx.shape[0] >= 2:
                pca = PCA(n_components=2)
                pca.fit(yx)
                elongation = pca.explained_variance_ratio_[0]
                orientation = np.arctan2(pca.components_[0, 0], pca.components_[0, 1]) * 180 / np.pi
            else:
                elongation, orientation = np.nan, np.nan

            rf_metrics.append({
                "unit": i,
                "total_activation": total_act,
                "sparsity": sparsity,
                "center_y": com[0],
                "center_x": com[1],
                "elongation": elongation,
                "orientation_deg": orientation
            })
        except Exception as e:
            print(f"[Warning] Skipping unit {i} due to reshape error: {e}")
            rf_metrics.append({
                "unit": i,
                "total_activation": np.nan,
                "sparsity": np.nan,
                "center_y": np.nan,
                "center_x": np.nan,
                "elongation": np.nan,
                "orientation_deg": np.nan
            })

    if save_path:
        df = pd.DataFrame(rf_metrics)
        df.to_csv(save_path, index=False)

    return rf_metrics

def plot_tuning_width_vs_pref_dir_el0(
    W_all,
    mt_model,
    n_units_per_run=64,
    el_fixed=0.0,                         # <<< fixed elevation for everything
    azimuths_beyeler=np.arange(-180, 181, 15),
    interp_kind="cubic",
    smooth_sigma=1.0,                     # set 0 to disable Gaussian smoothing
    grid_size=(64, 64),
    flow_mag=5.0,
    save_path="mst_tuning_widths_el0.png",
    debug_plot_dir="debug_tuning_curves_el0",
    real_forward_deg=None,                # leave None if your generator already uses Beyeler’s convention
    gen_forward_deg=90.0,
    invert_ccw=False,
):
    """
    Compute MST tuning widths vs preferred *azimuth* using ONLY elevation el_fixed (default 0°).
    No averaging/collapsing across elevations. Also saves optional unit debug plots.
    Returns (pref_az_list, width_list).
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d
    from scipy.interpolate import interp1d
    from scipy.ndimage import label
    os.makedirs(debug_plot_dir, exist_ok=True)

    def map_beyeler_to_generator(az_beyeler_deg):
        """Map Beyeler az (0°=right, +CCW) to your flow generator az, if needed."""
        az = np.asarray(az_beyeler_deg, float)
        if real_forward_deg is None:
            # Your generator already uses az=0 right, 90 forward (Beyeler-like)
            return (az + 90.0) % 360.0
        # General mapping: align real forward to generator forward (and optional handedness)
        az_shifted = (az - real_forward_deg) % 360.0
        if invert_ccw:
            az_shifted = (-az_shifted) % 360.0
        return (az_shifted + gen_forward_deg) % 360.0

    # --- Build MT responses only for el = el_fixed ---
    mt_responses = []       # shape -> [N_az, D]
    flow_at_el0 = []        # one flow per az (for debugging/plots)

    for az_b in azimuths_beyeler:
        az_gen = map_beyeler_to_generator(az_b)
        v = az_el_to_vector(az_gen, el_fixed, magnitude=flow_mag)
        flow = generate_optic_flow(v, [0, 0, 0], grid_size=grid_size, add_noise=False)
        mt = mt_model(flow)
        if hasattr(mt, "cpu"): mt = mt.cpu().numpy()
        mt_responses.append(mt.reshape(-1))   # D
        flow_at_el0.append(flow)

    mt_responses = np.stack(mt_responses, axis=0)  # [N_az, D]
    az_base = np.asarray(azimuths_beyeler, float)

    # --- Project to MST-like units ---
    assert W_all.shape[1] == mt_responses.shape[1], \
        f"W_all expects D={W_all.shape[1]} but MT gives D={mt_responses.shape[1]}"
    mst_acts = mt_responses @ W_all.T              # [N_az, K]

    # --- Measure preferred azimuth and tuning width (half-max) per unit ---
    all_pref_dirs, all_widths = [], []
    N_az, K = mst_acts.shape

    # Prepare circular extension once
    az_ext = np.concatenate([az_base - 360, az_base, az_base + 360])
    for k in range(K):
        y = mst_acts[:, k]
        if smooth_sigma and smooth_sigma > 0:
            y = gaussian_filter1d(y, sigma=smooth_sigma, mode="wrap")

        y_ext = np.tile(y, 3)
        order = np.argsort(az_ext)
        az_sorted, y_sorted = az_ext[order], y_ext[order]
        az_unique, idx_unique = np.unique(az_sorted, return_index=True)
        y_unique = y_sorted[idx_unique]

        try:
            f = interp1d(az_unique, y_unique, kind=interp_kind, bounds_error=False, fill_value="extrapolate")
        except Exception as e:
            # skip pathological cases
            continue

        az_fine = np.linspace(-180, 180, 2000)
        y_fine = f(az_fine)

        peak_idx = int(np.argmax(y_fine))
        peak_az = float(az_fine[peak_idx])
        peak_val = float(y_fine[peak_idx])
        if not np.isfinite(peak_val) or peak_val <= 0:
            continue

        half = 0.5 * peak_val
        above = y_fine > half
        labels, nlab = label(above.astype(np.uint8))
        if nlab == 0:
            continue
        # take the segment containing the peak
        peak_lab = labels[peak_idx]
        seg = np.where(labels == peak_lab)[0]
        if seg.size < 2:
            continue

        i0, i1 = seg[0], seg[-1]

        def x_at_half(i_left, i_right):
            x1, x2 = az_fine[i_left], az_fine[i_right]
            y1, y2 = y_fine[i_left], y_fine[i_right]
            return x1 + (half - y1) * (x2 - x1) / (y2 - y1 + 1e-12)

        left_edge  = x_at_half(i0-1 if i0>0 else i0, i0)
        right_edge = x_at_half(i1, i1+1 if i1+1 < len(az_fine) else i1)

        width = right_edge - left_edge
        if width < 0:
            width += 360.0

        all_pref_dirs.append(peak_az)
        all_widths.append(width)

        # --- optional per-unit debug plot with flow at that *exact* az (el_fixed) ---
        # Find closest az sample for quiver
        j = int(np.argmin(np.abs(az_base - peak_az)))
        flow_dbg = flow_at_el0[j]
        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].plot(az_base, mst_acts[:, k], "o-", label="samples")
        axs[0].plot(az_fine, y_fine, "-", alpha=0.7, label="interp")
        axs[0].axhline(half, ls="--", c="r", label="half-max")
        axs[0].axvline(peak_az, ls="--", c="orange", label=f"pref={peak_az:.1f}°")
        axs[0].set_xlabel("Azimuth (° @ el={:.0f}°)".format(el_fixed))
        axs[0].set_ylabel("Response"); axs[0].legend(); axs[0].grid(True, ls=":", alpha=0.4)

        step = max(flow_dbg.shape[0] // 16, 1)
        Y, X = np.mgrid[0:flow_dbg.shape[0]:step, 0:flow_dbg.shape[1]:step]
        U = flow_dbg[::step, ::step, 0]; V = flow_dbg[::step, ::step, 1]
        axs[1].quiver(X, Y, U, V, angles="xy", scale_units="xy", scale=1)
        axs[1].invert_yaxis(); axs[1].set_title(f"Flow @ az≈{az_base[j]:.0f}°, el={el_fixed:.0f}°")
        axs[1].axis("off")

        fig.tight_layout()
        fig.savefig(os.path.join(debug_plot_dir, f"unit_{k:04d}.png"), dpi=140)
        plt.close(fig)

    # --- Scatter: width vs preferred azimuth (at el_fixed) ---
    all_pref_dirs = np.asarray(all_pref_dirs, float)
    all_widths    = np.asarray(all_widths, float)

    plt.figure(figsize=(10, 7))
    plt.scatter(all_pref_dirs, all_widths, s=20, alpha=0.4)
    plt.xlabel(f"Preferred Azimuth (°) @ elevation {el_fixed:.0f}°  [Beyeler conv]")
    plt.ylabel("Tuning Width at Half-Max (°)")
    plt.title("MST Tuning Width vs Preferred Azimuth (no elevation collapse)")
    plt.xlim(-180, 180); plt.ylim(0, 360); plt.grid(True)
    plt.tight_layout(); plt.savefig(save_path, dpi=200); plt.close()

    return all_pref_dirs, all_widths


def cosine_bias(directions):
    preferred = np.array([1.0, 0.0])
    dot = np.dot(directions, preferred)
    return directions * (0.5 + 0.5 * dot[:, np.newaxis])

def plot_mst_heading_tuning_curves(W, heading_vectors, test_data, save_path="mst_heading_tuning_curves.png"):
    """
    Plot MST heading tuning and Fisher information for each unit.

    Parameters:
    - W: [n_units, D] MST basis vectors
    - heading_vectors: [n_samples, 3] ground truth heading directions
    - test_data: [n_samples, D] flattened MT responses
    - save_path: filename to save plot
    """
    assert test_data.shape[1] == W.shape[1], "Shape mismatch between MT input and MST basis vectors"

    # Project MT to MST space
    mst_activations = test_data @ W.T  # [n_samples, n_units]
    azimuths = np.degrees(np.arctan2(heading_vectors[:, 2], heading_vectors[:, 0])) % 360

    unique_az = np.sort(np.unique(azimuths.astype(int)))
    n_units = W.shape[0]
    tuning_curves = np.zeros((n_units, len(unique_az)))

    for i, az in enumerate(unique_az):
        idx = np.where(azimuths.astype(int) == az)[0]
        if len(idx) == 0:
            continue
        tuning_curves[:, i] = mst_activations[idx].mean(axis=0)

    # --- Compute Fisher Information ---
    fisher_info = np.zeros_like(tuning_curves)
    az_rad = np.radians(unique_az)
    epsilon = 1e-2
    for unit in range(n_units):
        f = tuning_curves[unit]
        df_dtheta = np.gradient(f, az_rad + 1e-3)
        fisher_info[unit] = (df_dtheta**2) / (f + epsilon)

    # --- Plot both Tuning and FI ---
    num_plot = min(12, n_units)
    fig, axs = plt.subplots(3, 4, figsize=(16, 9))
    axs = axs.ravel()

    for i in range(num_plot):
        ax1 = axs[i]
        ax2 = ax1.twinx()

        ax1.plot(unique_az, tuning_curves[i], color='blue', marker='o', label='Tuning')
        ax2.plot(unique_az, fisher_info[i], color='red', linestyle='--', label='Fisher Info')

        ax1.set_title(f"MST Unit {i}")
        ax1.set_xlabel("Azimuth (°)")
        ax1.set_ylabel("Response", color='blue')
        ax2.set_ylabel("Fisher Info", color='red')
        ax1.set_xticks([0, 90, 180, 270, 360])
        ax1.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[INFO] Saved MST tuning + Fisher Info plot: {save_path}")

def plot_mst_heading_tuning_curves_multiple(W_all, heading_vectors, test_data, n_units_per_run=64, save_path="mst_heading_tuning_curves_multiple_runs.png"):
    """
    Plot heading tuning curves and Fisher Information (Poisson noise assumption) 
    for 12 randomly sampled MST units across all NMF runs.

    Parameters:
    - W_all: [n_runs * n_units, D] stacked MST basis vectors from all runs
    - heading_vectors: [n_samples, 3] ground truth heading directions
    - test_data: [n_samples, D] flattened MT responses
    - n_units_per_run: number of units per NMF run
    - save_path: filename to save the figure
    """
    import numpy as np
    import matplotlib.pyplot as plt

    assert test_data.shape[1] == W_all.shape[1], "Mismatch between MT input and MST basis dimensions"

    # --- Compute azimuth angles from heading vectors
    azimuths = np.degrees(np.arctan2(heading_vectors[:, 2], heading_vectors[:, 0])) % 360
    unique_az = np.sort(np.unique(azimuths.astype(int)))
    az_rad = np.radians(unique_az)

    n_total_units = W_all.shape[0]
    num_plot = min(12, n_total_units)

    # --- Sample 12 random MST units from all runs
    rand_indices = np.random.choice(n_total_units, size=num_plot, replace=False)
    sampled_units = W_all[rand_indices]  # [12, D]

    # --- Project MT responses to MST units
    mst_activations = test_data @ sampled_units.T  # [n_samples, 12]
    tuning_curves = np.zeros((num_plot, len(unique_az)))

    for i, az in enumerate(unique_az):
        idx = np.where(azimuths.astype(int) == az)[0]
        if len(idx) == 0:
            continue
        tuning_curves[:, i] = mst_activations[idx].mean(axis=0)

    # --- Compute Fisher Information (Poisson model)
    fisher_info = np.zeros_like(tuning_curves)
    epsilon = 1e-3  # Avoid division by zero
    for i in range(num_plot):
        f = tuning_curves[i]
        df_dtheta = np.gradient(f, az_rad + 1e-6)
        fisher_info[i] = (df_dtheta ** 2) / (f + epsilon)  # Poisson assumption: variance = mean

    # --- Plot tuning + Fisher info
    fig, axs = plt.subplots(3, 4, figsize=(16, 9))
    axs = axs.ravel()

    for i in range(num_plot):
        ax1 = axs[i]
        ax2 = ax1.twinx()
        ax1.plot(unique_az, tuning_curves[i], 'b-o', label='Tuning')
        ax2.plot(unique_az, fisher_info[i], 'r--', label='Fisher Info')

        ax1.set_title(f"MST Unit {rand_indices[i]}")
        ax1.set_xlabel("Azimuth (°)")
        ax1.set_ylabel("Response", color='blue')
        ax2.set_ylabel("Fisher Info", color='red')
        ax1.set_xticks([0, 90, 180, 270, 360])
        ax1.grid(True)

    plt.tight_layout()
    plt.savefig(save_path)
    print(f"[INFO] Saved MST heading tuning (random sample of {num_plot}): {save_path}")

import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import MDS
from numpy.linalg import eigvalsh
import csv, os

from scipy.spatial.distance import pdist, squareform

def build_rdm(Z, metric="euclidean"):
    """
    Z: [N, D] rows = stimuli in the exact order you want binned (must match az/el vectors).
    metric: 'euclidean' or 'cosine' (cosine is common for neural feature spaces).
    """
    return squareform(pdist(Z, metric=metric))

def grid_angles(az_list, el_list, order="C"):
    """
    Returns (stim_az_deg, stim_el_deg) matching the (row) order you used to build Z.
    Use order='C' if your loops are: for el in el_list: for az in az_list: ...
    """
    A, E = np.meshgrid(np.asarray(az_list, float), np.asarray(el_list, float))
    return A.ravel(order=order), E.ravel(order=order)

def _circularity_metrics_2d(X):
    """
    Compute circularity metrics for 2D points X [N,2].
    Returns:
      metrics: dict with keys
        - 'pca_ratio'               : lambda2/lambda1  (1 = perfect circle)
        - 'radius_cv'               : std(r) / mean(r) (0 = perfect circle)
        - 'radius_circularity'      : 1 - radius_cv    (1 = perfect circle)
        - 'radius_rms_norm'         : RMS((r - mean r)/mean r) (0 = perfect circle)
        - 'n'                       : number of points
    """
    X = np.asarray(X, float)
    n = X.shape[0]
    if n < 3:
        return dict(pca_ratio=np.nan, radius_cv=np.nan, radius_circularity=np.nan,
                    radius_rms_norm=np.nan, n=n)

    # Center
    mu = X.mean(axis=0, keepdims=True)
    Xc = X - mu

    # PCA isotropy metric (ratio of eigenvalues)
    C = (Xc.T @ Xc) / max(n - 1, 1)
    evals = np.sort(eigvalsh(C))  # ascending
    lam1, lam2 = evals[-1], evals[-2] if len(evals) >= 2 else (np.nan, np.nan)
    pca_ratio = (lam2 / lam1) if (lam1 > 0 and np.isfinite(lam2)) else np.nan

    # Radius uniformity metrics
    r = np.linalg.norm(Xc, axis=1)
    mr = np.mean(r)
    sr = np.std(r)
    radius_cv = sr / (mr + 1e-12)
    radius_circularity = 1.0 - radius_cv
    radius_rms_norm = np.sqrt(np.mean(((r - mr) / (mr + 1e-12))**2))

    return dict(
        pca_ratio=float(pca_ratio),
        radius_cv=float(radius_cv),
        radius_circularity=float(radius_circularity),
        radius_rms_norm=float(radius_rms_norm),
        n=int(n),
    )

import numpy as np
from pathlib import Path

def _map_az_for_generator(az_real_deg, real_forward_deg=0.0, gen_forward_deg=90.0, invert_ccw=False):
    """
    Map real azimuths (where real_forward_deg is 'forward') to the generator's convention
    (where gen_forward_deg is 'forward'). If the generator's positive rotation direction
    is opposite to the real data, set invert_ccw=True to flip the sign.

    Example: real 0°→forward, generator 90°→forward  ==> az_gen = (az_real + 90) % 360
    """
    az = np.asarray(az_real_deg, float)
    # shift so real_forward_deg becomes 0
    az_shifted = (az - real_forward_deg) % 360.0
    # flip handedness if needed
    if invert_ccw:
        az_shifted = (-az_shifted) % 360.0
    # shift so generator_forward becomes 0, then wrap back
    az_gen = (az_shifted + gen_forward_deg) % 360.0
    return az_gen

def save_model_mst_responses(
    mt_model,
    W_all,
    ring_npz_path,             # read az labels from the real ring bundle
    el_fixed=0.0,
    yaw=0.0,
    flow_mag=4.0,
    grid_size=(15, 15),
    out_prefix="model_mst_MTnorm",
    enforce_variation=True,     # raise if heading manifold looks degenerate
    dtype=np.float32,
    # --- NEW mapping controls ---
    real_forward_deg=0.0,       # real data: 0° is forward
    gen_forward_deg=90.0,       # generator: 90° is forward
    invert_ccw=False            # set True if generator's positive rotation is opposite
):
    """
    Generate and save MST population responses at the EXACT azimuth labels
    stored in the real ring bundle (no interpolation, no rotation).
    Uses the provided MST basis W_all to compute MST activations from MT.

    Outputs:
      <out_prefix>.npy        -> [A, K] MST responses
      <out_prefix>_az.npy     -> [A]    azimuths (deg, ORIGINAL labels from ring)
      <out_prefix>.npz        -> bundle with both (keys: az_deg, M)
    """
    # --- 1) Load azimuth labels from the real ring bundle (ORIGINAL labels we will save) ---
    ring = np.load(ring_npz_path)
    az_list_real = np.asarray(ring["az_deg"], float).ravel()
    A = len(az_list_real)

    # --- 2) Map real azimuths to the generator's convention for stimulus creation ---
    az_list_gen = _map_az_for_generator(
        az_list_real,
        real_forward_deg=real_forward_deg,
        gen_forward_deg=gen_forward_deg,
        invert_ccw=invert_ccw
    )
    print(f"[AZ MAP] real_forward={real_forward_deg}°, gen_forward={gen_forward_deg}°, "
          f"invert_ccw={invert_ccw}")
    print(f"[AZ MAP] first 5: real {az_list_real[:5]} → gen {az_list_gen[:5]}")

    # --- 3) Probe MT dimensionality; verify basis compatibility ---
    v0 = az_el_to_vector(az_list_gen[0], el_fixed, magnitude=flow_mag)
    w0 = [0.0, yaw, 0.0]
    flow0 = generate_optic_flow(v0, w0, grid_size=grid_size)
    mt0 = mt_model(flow0)
    if hasattr(mt0, "detach"):  # torch tensors
        mt0 = mt0.detach().cpu().numpy()
    H, W, C = mt0.shape
    D = H * W * C
    if W_all.shape[1] != D:
        raise ValueError(f"[save_model_mst_responses] Basis mismatch: W_all has D={W_all.shape[1]} "
                         f"but MT response has H*W*C={D} (H={H}, W={W}, C={C}).")

    # --- 4) Sweep EXACT azimuth labels (mapped to generator), project MT → MST with W_all ---
    M_rows = []
    for az_gen in az_list_gen:
        v = az_el_to_vector(az_gen, el_fixed, magnitude=flow_mag)
        w = [0.0, yaw, 0.0]
        flow = generate_optic_flow(v, w, grid_size=grid_size)
        mt = mt_model(flow)
        if hasattr(mt, "detach"):
            mt = mt.detach().cpu().numpy()
        mt_flat = mt.reshape(-1).astype(np.float64)     # [D]
        M_rows.append(mt_flat @ W_all.T)                # [K] with W_all [K, D]

    M_all = np.stack(M_rows, axis=0).astype(dtype)      # [A, K]

    # --- 5) Sanity checks (rank + row cosine spread) ---
    rank_raw = int(np.linalg.matrix_rank(M_all))
    Mn = M_all / (np.linalg.norm(M_all, axis=1, keepdims=True) + 1e-12)
    C = Mn @ Mn.T
    off = C[~np.eye(A, dtype=bool)]
    print(f"[save_model_mst_responses] shape={M_all.shape} rank={rank_raw}  "
          f"row_cos mean={off.mean():.4f} min={off.min():.4f} max={off.max():.4f}")
    if enforce_variation and rank_raw < 3:
        raise RuntimeError("Heading manifold rank < 3 — responses appear degenerate across azimuths. "
                           "Check MT config, flow generation, or W_all compatibility.")

    # --- 6) Save outputs WITH ORIGINAL LABELS (bundle + sidecars) ---
    out_prefix = Path(out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    np.save(out_prefix.with_suffix(".npy"), M_all)
    np.save(out_prefix.with_name(out_prefix.name + "_az.npy"), az_list_real.astype(dtype))
    np.savez(out_prefix.with_suffix(".npz"), az_deg=az_list_real.astype(dtype), M=M_all)

    print(f"[OK] saved: {out_prefix.with_suffix('.npy').name}  and  "
          f"{out_prefix.with_name(out_prefix.name + '_az.npy').name}")
    print(f"[OK] saved bundle: {out_prefix.with_suffix('.npz').name} (keys: az_deg, M)")
    return {"M": M_all, "az_list": az_list_real.astype(dtype), "rank": rank_raw}

def _save_model_mst_responses_one_elev(
    mt_model,
    W_all,                      # [K, D]
    ring_npz_path,              # real ring-bundle for THIS elevation: contains az_deg, X
    el_fixed=0.0,
    yaw=0.0,
    flow_mag=4.0,
    grid_size=(15, 15),
    out_prefix="model_mst",
    dtype=np.float32,
    real_forward_deg=0.0,       # real 0° = forward
    gen_forward_deg=90.0,       # generator 90° = forward
    invert_ccw=False,
    enforce_variation=True,
):
    """Save MST responses at the EXACT azimuth labels in the real ring bundle, for one elevation."""
    ring = np.load(ring_npz_path)
    az_real = np.asarray(ring["az_deg"], float).ravel()   # [A]
    az_gen  = _map_az_for_generator(az_real, real_forward_deg, gen_forward_deg, invert_ccw)

    # Probe MT dims and W_all compatibility
    v0 = az_el_to_vector(az_gen[0], el_fixed, magnitude=flow_mag)
    flow0 = generate_optic_flow(v0, [0.0, yaw, 0.0], grid_size=grid_size, add_noise=False)
    mt0 = mt_model(flow0)
    if hasattr(mt0, "detach"): mt0 = mt0.detach().cpu().numpy()
    H, W, C = mt0.shape
    D = H * W * C
    if W_all.shape[1] != D:
        raise ValueError(f"[save] W_all expects D={W_all.shape[1]} but MT has H*W*C={D} (H={H}, W={W}, C={C}).")

    # Build rows in azimuth order from the real bundle (mapped to generator for stimuli)
    rows = []
    for a in az_gen:
        v = az_el_to_vector(a, el_fixed, magnitude=flow_mag)
        flow = generate_optic_flow(v, [0.0, yaw, 0.0], grid_size=grid_size, add_noise=False)
        mt  = mt_model(flow)
        if hasattr(mt, "detach"): mt = mt.detach().cpu().numpy()
        rows.append(mt.reshape(-1).astype(np.float64) @ W_all.T)  # [K]

    M = np.stack(rows, axis=0).astype(dtype)  # [A, K]

    # Simple sanity: rank + row-direction spread
    rk = int(np.linalg.matrix_rank(M))
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    cs = (Mn @ Mn.T)
    off = cs[~np.eye(len(az_real), dtype=bool)]
    print(f"[model MST @ el={el_fixed:g}] shape={M.shape} rank={rk}  row_cos mean={off.mean():.4f} min={off.min():.4f} max={off.max():.4f}")
    if enforce_variation and rk < 3:
        raise RuntimeError("Degenerate manifold (rank < 3). Check MT config / flows / W_all.")

    # Save three flavors: .npz (bundle), .npy (M), and _az.npy (labels)
    base = Path(f"{out_prefix}_elev{el_fixed:g}_ring_model")
    np.save(base.with_suffix(".npy"), M)
    np.save(base.with_name(base.name + "_az.npy"), az_real)
    np.savez(base.with_suffix(".npz"), az_deg=az_real, M=M)
    print(f"[OK] wrote: {base}.npz (+ .npy, _az.npy)")
    return str(base.with_suffix(".npz"))

def _elev_tag(elev: float) -> str:
    """Format elevation suffix exactly like the extractor."""
    return f"_elev{elev:g}"

def _compose_ring_bundle_path(base: str, elev: float, kind: str) -> Path:
    """Compose '<base>_elev<elev>_ring_bundle_{norm,raw}.npz'."""
    kind = kind.lower().strip()
    if kind not in ("norm", "raw"):
        raise ValueError("BUNDLE_KIND must be 'norm' or 'raw'.")
    tag = _elev_tag(elev)
    return Path(f"{base}{tag}_ring_bundle_{kind}.npz")

def save_model_mst_responses_multi_elev(
    mt_model,
    W_all,
    elevations,                 # list of elevations (deg)
    out_prefix="model_mst",
    # data bundle discovery:
    ring_base='MSTD_OUT_BASE',    # matches extractor naming: <base>_elev<e>_ring_bundle_<kind>.npz
    ring_kind='BUNDLE_KIND',      # "raw" or "norm"
    # stimulus/config knobs:
    yaw=0.0, flow_mag=4.0, grid_size=(15, 15),
    dtype=np.float32,
    # azimuth mapping (real→generator):
    real_forward_deg=0.0, gen_forward_deg=90.0, invert_ccw=False,
    # combined output:
    write_combined=True,
    combined_out_prefix=None,
):
    """
    For each elevation:
      - Opens the real ring-bundle <ring_base>_elev<el>_ring_bundle_<ring_kind>.npz (az_deg, X)
      - Stimulates MT at those az (mapped to generator conv) with fixed elevation `el`
      - Projects to MST via W_all
      - Saves per-elevation: <out_prefix>_elev<el>_ring_model.npz with {az_deg, M}

    Additionally, if write_combined=True, saves one combined:
      <combined_out_prefix or out_prefix>_elevMULTI_ring_model.npz with:
        elevations[E], counts_A[E], az_deg_flat[T], el_deg_flat[T], M_flat[T,K]
        and if all az grids identical: az_grid[A], M_grid[E,A,K]
    """
    from pathlib import Path
    import numpy as np

    def _map_az_for_generator(az_real_deg, real_forward_deg=0.0, gen_forward_deg=90.0, invert_ccw=False):
        az = np.asarray(az_real_deg, float)
        az_shifted = (az - real_forward_deg) % 360.0
        if invert_ccw:
            az_shifted = (-az_shifted) % 360.0
        return (az_shifted + gen_forward_deg) % 360.0

    def _compose_ring_bundle_path(base: str, elev: float, kind: str) -> Path:
        kind = kind.lower().strip()
        if kind not in ("norm", "raw"):
            raise ValueError("ring_kind must be 'norm' or 'raw'.")
        return Path(f"{base}_elev{elev:g}_ring_bundle_{kind}.npz")

    def _save_one_el(el: float):
        ring_path = _compose_ring_bundle_path(ring_base, el, ring_kind)
        if not ring_path.exists():
            raise FileNotFoundError(f"Missing real ring-bundle for el={el:g}: {ring_path}")

        Z = np.load(ring_path)
        az_real = np.asarray(Z["az_deg"], float).ravel()
        Z.close()

        # Map az → generator conv and simulate
        az_gen = az_real#_map_az_for_generator(az_real, real_forward_deg, gen_forward_deg, invert_ccw)

        # Probe MT dims / W_all compatibility once
        v0 = az_el_to_vector(az_gen[0], el, magnitude=flow_mag)
        flow0 = generate_optic_flow(v0, [0.0, yaw, 0.0], grid_size=grid_size, add_noise=False)
        mt0 = mt_model(flow0)
        if hasattr(mt0, "detach"): mt0 = mt0.detach().cpu().numpy()
        H, W, C = mt0.shape
        D = H * W * C
        if W_all.shape[1] != D:
            raise ValueError(f"[save] W_all expects D={W_all.shape[1]}, but MT has H*W*C={D} (H={H}, W={W}, C={C}).")

        rows = []
        for a in az_gen:
            v = az_el_to_vector(a, el, magnitude=flow_mag)
            flow = generate_optic_flow(v, [0.0, yaw, 0.0], grid_size=grid_size, add_noise=False)
            mt  = mt_model(flow)
            if hasattr(mt, "detach"): mt = mt.detach().cpu().numpy()
            rows.append(mt.reshape(-1).astype(np.float64) @ W_all.T)

        M = np.stack(rows, axis=0).astype(dtype)  # [A, K]
        base = Path(f"{out_prefix}_elev{el:g}_ring_model")
        np.save(base.with_suffix(".npy"), M)
        np.save(base.with_name(base.name + "_az.npy"), az_real)
        np.savez_compressed(base.with_suffix(".npz"), az_deg=az_real, M=M)
        print(f"[OK] wrote: {base}.npz (+ .npy, _az.npy)  shape M={M.shape}")
        return az_real, M

    # --- per-elevation writes + stash for combined ---
    elevs = []
    az_list = []
    M_list  = []

    for el in elevations:
        az_e, M_e = _save_one_el(float(el))
        elevs.append(float(el)); az_list.append(az_e); M_list.append(M_e)

    if not write_combined:
        return {float(e): f"{out_prefix}_elev{e:g}_ring_model.npz" for e in elevations}

    # --- build combined ---
    elevations_arr = np.asarray(elevs, float)
    counts_A = np.array([len(a) for a in az_list], int)
    K = M_list[0].shape[1]

    # Flattened form (always available)
    az_deg_flat = np.concatenate(az_list, axis=0)
    el_deg_flat = np.concatenate([np.full(len(a), e, float) for a, e in zip(az_list, elevations_arr)], axis=0)
    M_flat = np.concatenate(M_list, axis=0).astype(dtype)  # [sum_A, K]

    payload = dict(
        elevations=elevations_arr,
        counts_A=counts_A,
        az_deg_flat=az_deg_flat,
        el_deg_flat=el_deg_flat,
        M_flat=M_flat,
    )

    # Grid form if all az grids identical (length and values)
    same_len = np.all(counts_A == counts_A[0])
    same_vals = False
    if same_len:
        same_vals = all(np.allclose(az_list[0], az_list[i], atol=1e-9) for i in range(1, len(az_list)))
    if same_vals:
        A = counts_A[0]
        payload["az_grid"] = az_list[0].astype(float)
        payload["M_grid"]  = np.stack(M_list, axis=0).astype(dtype)  # [E, A, K]

    comb_base = combined_out_prefix or out_prefix
    out_multi = Path(f"{comb_base}_elevMULTI_ring_model.npz")
    np.savez_compressed(out_multi, **payload)
    print(f"[OK] wrote combined: {out_multi}  "
          f"(T={M_flat.shape[0]} rows; E={len(elevations_arr)}; "
          f"{'grid' if 'M_grid' in payload else 'flat'} mode)")

    # Return a dict of per-el files (expected names) + combined
    result = {float(e): f"{out_prefix}_elev{e:g}_ring_model.npz" for e in elevations}
    result["multi"] = str(out_multi)
    return result

def export_model_fullspace_to_csv(
    mt_model,
    W_all,                   # [K, D]
    az_list, el_list,        # lists of ints/floats
    out_csv,                 # path to write
    flow_mag=4.0, grid_size=(15,15), yaw=0.0,
    real_forward_deg=0.0, gen_forward_deg=90.0, invert_ccw=False,
    dtype=np.float32,
):
    import csv
    az_list = list(map(float, az_list))
    el_list = list(map(float, el_list))
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)

    # Probe dims & W_all
    az0g = az_list[0]#map_az_for_generator([az_list[0]], real_forward_deg, gen_forward_deg, invert_ccw)[0]
    v0 = az_el_to_vector(az0g, el_list[0], magnitude=flow_mag)
    flow0 = generate_optic_flow(v0, [0.0, yaw, 0.0], grid_size=grid_size, add_noise=False)
    mt0 = mt_model(flow0)
    if hasattr(mt0, "detach"): mt0 = mt0.detach().cpu().numpy()
    H,W,C = mt0.shape; D = H*W*C
    if W_all.shape[1] != D:
        raise ValueError(f"W_all expects D={W_all.shape[1]} but MT has H*W*C={D}.")

    K = W_all.shape[0]
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["NeuronID","Azimuth","Elevation","Response"])  # schema
        nid = 0
        for el in el_list:
            for az in az_list:
                azg = az#map_az_for_generator([az], real_forward_deg, gen_forward_deg, invert_ccw)[0]
                v = az_el_to_vector(azg, el, magnitude=flow_mag)
                flow = generate_optic_flow(v, [0.0, yaw, 0.0], grid_size=grid_size, add_noise=False)
                mt = mt_model(flow)
                if hasattr(mt, "detach"): mt = mt.detach().cpu().numpy()
                mst = (mt.reshape(-1).astype(np.float64) @ W_all.T).astype(dtype)  # [K]
                # write one row per model unit
                for k in range(K):
                    w.writerow([k, int(round(az)) % 360, float(el), float(mst[k])])
            # continue
    print(f"[OK] wrote model CSV: {out_csv}")

def plot_mds_circularity_by_elevation(
    RDM,
    az_deg,
    el_deg,
    prefix="mst",
    bin_edges=np.arange(-90, 100, 10),  # [-90,-80,...,90]
    n_init=8,
    max_iter=600,
    random_state=0,
    annotate=True,
    fig_cols=5,
):
    """
    For each elevation bin, run 2D MDS on the sub-RDM for stimuli in that bin,
    plot the 2D embedding, compute circularity metrics, and then summarize
    circularity vs elevation in a separate plot and CSV.

    Args:
      RDM        : ndarray [N,N] pairwise dissimilarities across all stimuli
      az_deg     : ndarray [N] azimuths in degrees (0..360 or -180..180 OK)
      el_deg     : ndarray [N] elevations in degrees (-90..90)
      prefix     : output filename prefix
      bin_edges  : elevation bin edges (deg). Default 10° steps from -90 to 90.
      n_init     : sklearn MDS param
      max_iter   : sklearn MDS param
      random_state: sklearn MDS param
      annotate   : add metric text on each panel
      fig_cols   : columns in the per-bin panel figure

    Saves:
      - f"{prefix}_mds_by_elevation_panels.png" (grid of per-bin MDS)
      - f"{prefix}_circularity_vs_elevation.png"
      - f"{prefix}_circularity_vs_elevation.csv" (metrics per bin)
    """
    RDM = np.asarray(RDM, float)
    az_deg = np.asarray(az_deg, float)
    el_deg = np.asarray(el_deg, float)
    N = RDM.shape[0]

    assert RDM.shape == (N, N), "RDM must be square [N,N] and match az/el lengths"
    assert az_deg.shape[0] == N and el_deg.shape[0] == N, "az_deg/el_deg must be length N"

    # Bin setup
    bin_edges = np.asarray(bin_edges, float)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    nb = len(bin_centers)

    # Prepare per-bin plots
    fig_rows = int(np.ceil(nb / fig_cols))
    fig = plt.figure(figsize=(3.2*fig_cols, 3.2*fig_rows))

    metrics_rows = []  # rows for CSV
    circularity_vals = []
    pca_ratio_vals = []
    n_points_vals = []

    # Iterate bins
    for bi, (lo, hi) in enumerate(zip(bin_edges[:-1], bin_edges[1:])):
        sel = (el_deg >= lo) & (el_deg < hi)
        idx = np.where(sel)[0]
        ax = fig.add_subplot(fig_rows, fig_cols, bi+1)

        title = f"El [{lo:.0f},{hi:.0f})°\n(n={len(idx)})"
        if len(idx) >= 3:
            # Sub-RDM and MDS
            subR = RDM[np.ix_(idx, idx)]

            mds = MDS(
                n_components=2,
                metric=True,
                dissimilarity="precomputed",
                n_init=n_init,
                max_iter=max_iter,
                eps=1e-6,
                random_state=random_state,
                n_jobs=None,
                normalized_stress="auto",  # if sklearn >=1.4; OK to leave if earlier
            )
            X2 = mds.fit_transform(subR)

            # Scale/center for stable visualization across bins
            X2 = X2 - X2.mean(axis=0, keepdims=True)
            if np.max(np.linalg.norm(X2, axis=1)) > 0:
                X2 = X2 / (np.max(np.linalg.norm(X2, axis=1)) + 1e-12)

            # Color by azimuth (wrapped to [-180,180])
            az = ((az_deg[idx] + 180) % 360) - 180
            sc = ax.scatter(X2[:,0], X2[:,1], c=az, cmap="hsv", s=22, alpha=0.95, edgecolors="k", linewidths=0.3)

            # Circularity metrics
            m = _circularity_metrics_2d(X2)
            circularity_vals.append(m["radius_circularity"])
            pca_ratio_vals.append(m["pca_ratio"])
            n_points_vals.append(m["n"])

            # Optional: annotate
            if annotate:
                ax.text(0.02, 0.98,
                        f"circ={m['radius_circularity']:.3f}\n"
                        f"pca={m['pca_ratio']:.3f}\n"
                        f"RMS={m['radius_rms_norm']:.3f}",
                        transform=ax.transAxes,
                        va="top", ha="left", fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.9))

            # Cosmetic
            ax.set_aspect('equal', adjustable='box')
            ax.set_title(title, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])

            # Record CSV row
            metrics_rows.append({
                "elev_low": lo,
                "elev_high": hi,
                "elev_center": 0.5*(lo+hi),
                "n": m["n"],
                "radius_circularity": m["radius_circularity"],
                "pca_ratio": m["pca_ratio"],
                "radius_cv": m["radius_cv"],
                "radius_rms_norm": m["radius_rms_norm"],
                "stress": getattr(mds, "stress_", np.nan),
            })
        else:
            # Not enough points to run MDS
            ax.set_title(title + "\n(insufficient)", fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
            circularity_vals.append(np.nan)
            pca_ratio_vals.append(np.nan)
            n_points_vals.append(int(len(idx)))
            metrics_rows.append({
                "elev_low": lo,
                "elev_high": hi,
                "elev_center": 0.5*(lo+hi),
                "n": int(len(idx)),
                "radius_circularity": np.nan,
                "pca_ratio": np.nan,
                "radius_cv": np.nan,
                "radius_rms_norm": np.nan,
                "stress": np.nan,
            })

    plt.tight_layout()
    out_panel = f"{prefix}_mds_by_elevation_panels.png"
    plt.savefig(out_panel, dpi=200)
    plt.close(fig)
    print(f"Saved: {out_panel}")

    # Summary plot: circularity vs elevation
    fig2 = plt.figure(figsize=(7,4))
    ax2 = fig2.add_subplot(111)
    ax2.plot(bin_centers, circularity_vals, marker='o', label="1 - CV(radius)")
    ax2.plot(bin_centers, pca_ratio_vals, marker='s', linestyle='--', label="PCA λ2/λ1")
    ax2.set_xlabel("Elevation (deg)")
    ax2.set_ylabel("Circularity (higher = more circular)")
    ax2.set_title("Circularity vs Elevation (2D MDS per bin)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend()
    out_summary = f"{prefix}_circularity_vs_elevation.png"
    plt.tight_layout(); plt.savefig(out_summary, dpi=200); plt.close(fig2)
    print(f"Saved: {out_summary}")

    # Write CSV of metrics
    out_csv = f"{prefix}_circularity_vs_elevation.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metrics_rows[0].keys()))
        writer.writeheader()
        for row in metrics_rows:
            writer.writerow(row)
    print(f"Saved: {out_csv}")

    return metrics_rows


def plot_mst_fwhm_vs_preferred_azimuth(W, heading_vectors, test_data, save_path="mst_fwhm_vs_prefdir.png"):
    """
    Plots tuning width (FWHM) vs preferred direction (azimuth) for each MSTd unit.

    Parameters:
    - W: [n_units, D] MST basis vectors (from NNMF)
    - heading_vectors: [n_samples, 3] ground truth heading directions
    - test_data: [n_samples, D] MT responses
    - save_path: path to save the plot
    """
    assert test_data.shape[1] == W.shape[1]

    mst_activations = test_data @ W.T  # shape: [n_samples, n_units]
    azimuths = np.degrees(np.arctan2(heading_vectors[:, 2], heading_vectors[:, 0])) % 360
    unique_az = np.sort(np.unique(azimuths.astype(int)))

    n_units = W.shape[0]
    tuning_curves = np.zeros((n_units, len(unique_az)))

    for i, az in enumerate(unique_az):
        idx = np.where(azimuths.astype(int) == az)[0]
        if len(idx) == 0:
            continue
        tuning_curves[:, i] = mst_activations[idx].mean(axis=0)

    preferred_dirs = []
    fwhms = []

    for unit in range(n_units):
        response = tuning_curves[unit]
        az = unique_az

        # Normalize tuning curve
        response -= response.min()
        if response.max() == 0:
            continue
        response /= response.max()

        # Interpolate for better FWHM precision
        interp_az = np.linspace(0, 360, 1000)
        interp_func = interp1d(az, response, kind='cubic', fill_value="extrapolate", bounds_error=False)
        interp_response = interp_func(interp_az)

        # Preferred direction = argmax
        pref_idx = np.argmax(interp_response)
        pref_dir = interp_az[pref_idx]

        # Compute FWHM
        half_max = 0.5
        above_half = np.where(interp_response >= half_max)[0]
        if len(above_half) < 2:
            continue
        fwhm = interp_az[above_half[-1]] - interp_az[above_half[0]]
        if fwhm < 0:
            fwhm += 360  # wraparound

        preferred_dirs.append(pref_dir)
        fwhms.append(fwhm)

    # --- Scatter plot ---
    plt.figure(figsize=(8, 6))
    plt.scatter(preferred_dirs, fwhms, color='black', alpha=0.8)
    plt.xlabel("Preferred Direction (° Azimuth)")
    plt.ylabel("Tuning Width (FWHM °)")
    plt.title("FWHM vs Preferred Direction (MSTd Units)")
    plt.xlim(0, 360)
    plt.ylim(0, 180)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"[INFO] Saved FWHM vs preferred direction plot: {save_path}")

def plot_tuning_width_vs_pref_dir_multiple(
    W_all,
    mt_model,
    n_units_per_run=64,
    save_path="mst_tuning_widths_regenerated.png",
    interp_kind="cubic",
    debug_plot_dir="debug_tuning_curves"
):
    """
    Plot MST tuning width vs preferred heading azimuth.
    Uses multiple elevations per azimuth and collapses across elevations.
    Includes debugging plots of tuning curves and associated optic flow at peak azimuth (elevation 0).
    """
    os.makedirs(debug_plot_dir, exist_ok=True)
    from scipy.ndimage import label

    azimuths_beyeler = np.arange(-180, 181, 15)
    elevations = [0]#[-85, -45, -10, 0, 10, 45, 85]  # fixed elevation

    def convert_beyeler_to_vector_az(az_beyeler):
        return (az_beyeler + 90) % 360

    mt_responses = []
    flow_list = []

    for az_beyeler in azimuths_beyeler:
        az_vec = convert_beyeler_to_vector_az(az_beyeler)
        mt_resps_for_az = []

        for el in elevations:
            v = az_el_to_vector(az_vec, el)
            w = [0, 0, 0]
            flow = generate_optic_flow(v, w, add_noise=False)
            #flow = generate_optic_flow_beyeler(v, w, add_noise=False)
            mt_resp = mt_model(flow)
            mt_resps_for_az.append(mt_resp.flatten())

            if el == 0:
                flow_list.append(flow)

        mean_mt_resp = np.mean(mt_resps_for_az, axis=0)
        mt_responses.append(mean_mt_resp)

    mt_responses = np.stack(mt_responses)
    az_base = np.asarray(azimuths_beyeler)
    az_rad = np.radians(az_base)

    all_widths = []
    all_pref_dirs = []

    n_total_units = W_all.shape[0]
    n_runs = n_total_units // n_units_per_run

    for run_idx in range(n_runs):
        W = W_all[run_idx * n_units_per_run: (run_idx + 1) * n_units_per_run]
        mst_acts = mt_responses @ W.T

        for unit in range(n_units_per_run):
            unit_resp = mst_acts[:, unit]
            unit_resp = gaussian_filter1d(unit_resp, sigma=1)

            # Extend for circular interpolation
            az_extended = np.concatenate([az_base - 360, az_base, az_base + 360])
            resp_extended = np.tile(unit_resp, 3)
            sort_idx = np.argsort(az_extended)
            az_sorted = az_extended[sort_idx]
            resp_sorted = resp_extended[sort_idx]

            # Remove duplicates for interpolation
            az_unique, unique_idx = np.unique(az_sorted, return_index=True)
            resp_unique = resp_sorted[unique_idx]

            try:
                interp_func = interp1d(az_unique, resp_unique, kind=interp_kind, fill_value="extrapolate")
                az_fine = np.linspace(-180, 180, 1000)
                resp_fine = interp_func(az_fine)
            except Exception as e:
                print(f"Interpolation failed for unit {unit}: {e}")
                continue

            peak_az = az_fine[np.argmax(resp_fine)]
            peak_val = np.max(resp_fine)
            half_max = peak_val / 2.0

            above_half = resp_fine > half_max
            labeled, n_labels = label(above_half)
            peak_label = labeled[np.argmax(resp_fine)]

            if peak_label == 0 or np.sum(labeled == peak_label) < 2:
                continue

            seg_idxs = np.where(labeled == peak_label)[0]
            seg_start, seg_end = seg_idxs[0], seg_idxs[-1]

            def interp_cross(i1, i2):
                x1, x2 = az_fine[i1], az_fine[i2]
                y1, y2 = resp_fine[i1], resp_fine[i2]
                return x1 + (half_max - y1) * (x2 - x1) / (y2 - y1 + 1e-6)

            left_edge = interp_cross(seg_start - 1, seg_start) if seg_start > 0 else az_fine[seg_start]
            right_edge = interp_cross(seg_end, seg_end + 1) if seg_end + 1 < len(az_fine) else az_fine[seg_end]

            width = right_edge - left_edge
            if width < 0:
                width += 360

            all_widths.append(width)
            all_pref_dirs.append(peak_az)

            # Save tuning curve + flow field for inspection
            closest_idx = np.argmin(np.abs(az_base - peak_az))
            flow_peak = flow_list[closest_idx]

            fig, axs = plt.subplots(1, 2, figsize=(10, 4))
            axs[0].plot(az_base, unit_resp, 'o-', label="Original")
            axs[0].plot(az_fine, resp_fine, '-', label="Interpolated")
            axs[0].axhline(half_max, color='red', linestyle='--', label="Half-Max")
            axs[0].axvline(peak_az, color='orange', linestyle='--', label="Pref Dir")
            axs[0].set_title(f"Run {run_idx} Unit {unit}")
            axs[0].set_xlabel("Azimuth (°)")
            axs[0].set_ylabel("Response")
            axs[0].legend()

            step = max(flow_peak.shape[0] // 16, 1)
            Y, X = np.mgrid[0:flow_peak.shape[0]:step, 0:flow_peak.shape[1]:step]
            u = flow_peak[::step, ::step, 0]
            v = flow_peak[::step, ::step, 1]
            axs[1].quiver(X, Y, u, v, angles="xy", scale_units="xy", scale=1, color="black")
            axs[1].invert_yaxis()
            axs[1].set_title(f"Flow @ {az_base[closest_idx]}°, el=0°")
            axs[1].axis("off")

            fig.tight_layout()
            fig.savefig(os.path.join(debug_plot_dir, f"tuning_run{run_idx}_unit{unit}.png"))
            plt.close()

            print(f"Run {run_idx} Unit {unit}: Width={width:.1f}°, Pref Az={peak_az:.1f}°")

    plt.figure(figsize=(10, 7))
    plt.scatter(all_pref_dirs, all_widths, alpha=0.4, color="blue", s=20)
    plt.xlabel("Preferred Heading Azimuth (°) [Beyeler Convention]")
    plt.ylabel("Tuning Width at Half-Max (°)")
    plt.title("MST Tuning Widths vs Preferred Heading (Collapsed Across Elevation)")
    plt.xlim(-180, 180)
    plt.ylim(0, 360)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
from scipy.ndimage import label
from scipy.interpolate import interp1d

def compute_tuning_width(azimuths, responses):
    az_base = np.array(sorted(np.unique(azimuths.astype(int))))
    az_rad = np.radians(az_base)
    responses = gaussian_filter1d(responses, sigma=1)

    # Extend for circular interpolation
    az_extended = np.concatenate([az_base - 360, az_base, az_base + 360])
    resp_extended = np.tile(responses, 3)
    sort_idx = np.argsort(az_extended)
    az_sorted = az_extended[sort_idx]
    resp_sorted = resp_extended[sort_idx]

    try:
        interp_func = interp1d(az_sorted, resp_sorted, kind='cubic', fill_value="extrapolate")
        az_fine = np.linspace(-180, 180, 1000)
        resp_fine = interp_func(az_fine)
    except Exception:
        return np.nan  # skip if interpolation fails

    peak_val = np.max(resp_fine)
    half_max = peak_val / 2.0
    above_half = resp_fine > half_max
    labeled, _ = label(above_half)
    peak_label = labeled[np.argmax(resp_fine)]

    if peak_label == 0 or np.sum(labeled == peak_label) < 2:
        return np.nan

    seg_idxs = np.where(labeled == peak_label)[0]
    seg_start, seg_end = seg_idxs[0], seg_idxs[-1]

    def interp_cross(i1, i2):
        x1, x2 = az_fine[i1], az_fine[i2]
        y1, y2 = resp_fine[i1], resp_fine[i2]
        return x1 + (half_max - y1) * (x2 - x1) / (y2 - y1 + 1e-6)

    left_edge = interp_cross(seg_start - 1, seg_start) if seg_start > 0 else az_fine[seg_start]
    right_edge = interp_cross(seg_end, seg_end + 1) if seg_end + 1 < len(az_fine) else az_fine[seg_end]

    width = right_edge - left_edge
    return width + 360 if width < 0 else width

import numpy as np
import matplotlib.pyplot as plt

def plot_tuning_width_vs_pref_dir_el0_vectorsum(
    W_all,
    mt_model,
    n_units_per_run=64,
    el_fixed=0.0,                         # fixed elevation
    azimuths_beyeler=np.arange(-180, 181, 15),
    interp_kind="cubic",
    smooth_sigma=1.0,                     # set 0 to disable Gaussian smoothing
    grid_size=(64, 64),
    flow_mag=5.0,
    save_path="mst_tuning_widths_el0_vectorsum.png",
    debug_plot_dir="debug_tuning_curves_el0_vectorsum",
    rectify="clip0",                      # "none" | "clip0" | "baseline" (subtract min then clip)
    real_forward_deg=None,                # leave None if your generator already matches Beyeler (0°=right, +CCW; 90° forward)
    gen_forward_deg=90.0,
    invert_ccw=False,
):
    """
    Preferred azimuth = vector-sum (circular mean) computed from MST responses at elevation = el_fixed.
    Width = FWHM measured on the azimuth tuning curve, after circularly shifting so vector-sum is at 0°.
    Returns (pref_az_list, width_list) in Beyeler degrees [-180,180].
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d
    from scipy.interpolate import interp1d
    from scipy.ndimage import label

    os.makedirs(debug_plot_dir, exist_ok=True)

    def map_beyeler_to_generator(az_beyeler_deg):
        """Map Beyeler az to your flow generator az, if needed."""
        az = np.asarray(az_beyeler_deg, float)
        if real_forward_deg is None:
            # Default: generator uses az=0 right, +CCW, 90 forward (Beyeler-like)
            return (az + 90.0) % 360.0
        # General mapping
        az_shifted = (az - real_forward_deg) % 360.0
        if invert_ccw:
            az_shifted = (-az_shifted) % 360.0
        return (az_shifted + gen_forward_deg) % 360.0

    # --- Sample MT at el = el_fixed over azimuths only ---
    mt_responses = []   # [N_az, D]
    flow_at_el0 = []    # one flow per az for debug quiver

    for az_b in azimuths_beyeler:
        az_gen = map_beyeler_to_generator(az_b)
        v = az_el_to_vector(az_gen, el_fixed, magnitude=flow_mag)
        flow = generate_optic_flow(v, [0, 0, 0], grid_size=grid_size, add_noise=False)
        mt = mt_model(flow)
        if hasattr(mt, "cpu"): mt = mt.cpu().numpy()
        mt_responses.append(mt.reshape(-1))
        flow_at_el0.append(flow)

    mt_responses = np.stack(mt_responses, axis=0)  # [N_az, D]
    az_base = np.asarray(azimuths_beyeler, float)
    az_rad  = np.deg2rad(az_base)

    # --- Project to MST-like units ---
    assert W_all.shape[1] == mt_responses.shape[1], \
        f"W_all expects D={W_all.shape[1]} but MT gives D={mt_responses.shape[1]}"
    mst_acts = mt_responses @ W_all.T              # [N_az, K]

    # Helper: rectification for vector-sum weights
    def rectify_vec(y):
        if rectify == "none":
            return y
        if rectify == "clip0":
            return np.clip(y, 0.0, None)
        if rectify == "baseline":
            return np.clip(y - np.min(y), 0.0, None)
        return np.clip(y, 0.0, None)

    # Outputs
    all_pref_dirs, all_widths = [], []

    # Pre-build circular extension of az for interpolation once
    az_ext = np.concatenate([az_base - 360, az_base, az_base + 360])

    K = mst_acts.shape[1]
    for k in range(K):
        y = mst_acts[:, k].astype(float)

        # Smoothing (wrap so edges match circular azimuth)
        if smooth_sigma and smooth_sigma > 0:
            y = gaussian_filter1d(y, sigma=smooth_sigma, mode="wrap")

        # -------- Preferred azimuth via vector-sum --------
        w = rectify_vec(y)
        # Avoid the trivial all-zero case
        if not np.any(np.isfinite(w)) or np.all(w == 0):
            continue

        Cx = np.sum(w * np.cos(az_rad))
        Cy = np.sum(w * np.sin(az_rad))
        pref_rad = np.arctan2(Cy, Cx)
        pref_deg = float(np.rad2deg(pref_rad))
        # Wrap to [-180, 180]
        if pref_deg > 180: pref_deg -= 360
        if pref_deg <= -180: pref_deg += 360

        # -------- Interpolate tuning on fine grid, then circularly shift so pref at 0° --------
        y_ext = np.tile(y, 3)
        order = np.argsort(az_ext)
        az_sorted, y_sorted = az_ext[order], y_ext[order]
        az_unique, idx_unique = np.unique(az_sorted, return_index=True)
        y_unique = y_sorted[idx_unique]
        try:
            f = interp1d(az_unique, y_unique, kind=interp_kind, bounds_error=False, fill_value="extrapolate")
        except Exception:
            continue

        az_fine = np.linspace(-180, 180, 2000)
        y_fine  = f(az_fine)

        # Shift axis so vector-sum preferred azimuth is at 0°
        az_shift = ((az_fine - pref_deg + 180) % 360) - 180  # wrap back to [-180,180]
        # Sort by shifted az for contiguous region around 0
        idx = np.argsort(az_shift)
        z = az_shift[idx]
        yf = y_fine[idx]

        # Find FWHM around 0°
        peak_val = float(yf[np.argmin(np.abs(z))])  # value nearest to 0°
        if not np.isfinite(peak_val) or peak_val <= 0:
            continue
        half = 0.5 * peak_val

        above = yf > half
        lab, nlab = label(above.astype(np.uint8))
        if nlab == 0:
            continue

        # pick the labeled segment that contains z≈0
        zero_bin = int(np.argmin(np.abs(z)))
        seg_lab = lab[zero_bin]
        if seg_lab == 0:
            continue
        seg_idx = np.where(lab == seg_lab)[0]
        if seg_idx.size < 2:
            continue
        i0, i1 = seg_idx[0], seg_idx[-1]

        def x_at_half(i_left, i_right):
            x1, x2 = z[i_left], z[i_right]
            y1, y2 = yf[i_left], yf[i_right]
            return x1 + (half - y1) * (x2 - x1) / (y2 - y1 + 1e-12)

        left_edge  = x_at_half(i0-1 if i0>0 else i0, i0)
        right_edge = x_at_half(i1, i1+1 if i1+1 < len(z) else i1)
        width = right_edge - left_edge
        if width < 0:
            width += 360.0

        all_pref_dirs.append(pref_deg)
        all_widths.append(width)

        # -------- Optional per-unit debug plot --------
        j = int(np.argmin(np.abs(az_base - pref_deg)))
        flow_dbg = flow_at_el0[j]

        fig, axs = plt.subplots(1, 2, figsize=(10, 4))
        axs[0].plot(az_base, y, "o-", label="samples")
        axs[0].plot(az_fine, y_fine, "-", alpha=0.7, label="interp")
        axs[0].axvline(pref_deg, ls="--", c="orange", label=f"vec-sum pref={pref_deg:.1f}°")
        axs[0].axhline(half, ls="--", c="r", label="half-max (at pref)")
        axs[0].set_xlabel(f"Azimuth (°) @ el={el_fixed:.0f}°")
        axs[0].set_ylabel("Response"); axs[0].legend(); axs[0].grid(True, ls=":", alpha=0.4)

        step = max(flow_dbg.shape[0] // 16, 1)
        Y, X = np.mgrid[0:flow_dbg.shape[0]:step, 0:flow_dbg.shape[1]:step]
        U = flow_dbg[::step, ::step, 0]; V = flow_dbg[::step, ::step, 1]
        axs[1].quiver(X, Y, U, V, angles="xy", scale_units="xy", scale=1)
        axs[1].invert_yaxis(); axs[1].set_title(f"Flow near pref az ≈ {az_base[j]:.0f}°, el={el_fixed:.0f}°")
        axs[1].axis("off")

        fig.tight_layout()
        fig.savefig(os.path.join(debug_plot_dir, f"unit_{k:04d}.png"), dpi=140)
        plt.close(fig)

    # --- Scatter: width vs preferred azimuth (vector-sum) ---
    all_pref_dirs = np.asarray(all_pref_dirs, float)
    all_widths    = np.asarray(all_widths, float)

    plt.figure(figsize=(10, 7))
    plt.scatter(all_pref_dirs, all_widths, s=20, alpha=0.4)
    plt.xlabel(f"Preferred Azimuth (vector-sum, °) @ elevation {el_fixed:.0f}°  [Beyeler conv]")
    plt.ylabel("Tuning Width at Half-Max (°)")
    plt.title("MST Tuning Width vs Preferred Azimuth (el fixed; vector-sum)")
    plt.xlim(-180, 180); plt.ylim(0, 360); plt.grid(True)
    plt.tight_layout(); plt.savefig(save_path, dpi=200); plt.close()

    return all_pref_dirs, all_widths


def plot_population_activity_vs_heading(
    mt_model,
    W_all,
    az_list=None,
    el_list=None,
    n_reps=3,
    flow_mag_range=(3.0, 6.0),
    add_rot_noise=False,
    rot_noise_std=0.05,
    grid_size=(15, 15),
    save_path="population_activity_vs_heading.png",
    normalize_each_panel=True,
):
    """
    Visualize MT and MST-like *population* activity vs heading, saving TWO figures:
      (1) Population SUM and (2) Population MEAN (over units).

    Layout for each figure (2x2 subplots):
      Row 1: vs Azimuth (collapsed over Elevation)
              Left = MT   |  Right = MST-like
      Row 2: vs Elevation (collapsed over Azimuth)
              Left = MT   |  Right = MST-like

    Notes
    -----
    - SUM = sum over units (and pixels for MT; and over MST units for MST-like).
    - MEAN = mean over units (and pixels for MT; and over MST units for MST-like).
    - Error bars are SD across the collapsed dimensions (elevation/azimuth and reps).
    - If `normalize_each_panel=True`, each panel (curve + SD) is scaled by its own max.

    Returns
    -------
    figs : dict with {"sum": fig_sum, "mean": fig_mean}
    curves : dict with {"sum": {az/el curves}, "mean": {az/el curves}}
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    # --- Defaults ---
    if az_list is None:
        az_list = np.arange(0, 360, 15, dtype=float)
    if el_list is None:
        el_list = np.arange(-60, 61, 15, dtype=float)

    # Probe MT output shape once to compute D and check compatibility with W_all
    v0 = az_el_to_vector(az_list[0], el_list[0], magnitude=np.mean(flow_mag_range))
    w0 = [0.0, 0.0, 0.0]
    flow0 = generate_optic_flow(v0, w0, grid_size=grid_size, add_noise=False)
    mt0 = mt_model(flow0)
    if hasattr(mt0, "cpu"):  # torch tensor -> numpy
        mt0 = mt0.cpu().numpy()
    assert mt0.ndim == 3, f"Expected MT response [H,W,C], got shape {mt0.shape}"
    H, W, C = mt0.shape
    D = H * W * C
    assert W_all.shape[1] == D, f"MST basis dim mismatch: W_all has D={W_all.shape[1]} but MT gives D={D}"

    # Storage: population SUM and MEAN for each (el, az, rep)
    MT_sum = np.zeros((len(el_list), len(az_list), n_reps), dtype=np.float64)
    MST_sum = np.zeros_like(MT_sum)
    MT_mean = np.zeros_like(MT_sum)
    MST_mean = np.zeros_like(MT_sum)

    rng = np.random.default_rng(123)

    for ei, el in enumerate(el_list):
        for ai, az in enumerate(az_list):
            for r in range(n_reps):
                mag = rng.uniform(*flow_mag_range)
                v = az_el_to_vector(az, el, magnitude=mag)
                if add_rot_noise:
                    w = rng.normal(0.0, rot_noise_std, size=3).tolist()
                else:
                    w = [0.0, 0.0, 0.0]

                flow = generate_optic_flow(v, w, grid_size=grid_size, add_noise=False)
                mt = mt_model(flow)
                if hasattr(mt, "cpu"):
                    mt = mt.cpu().numpy()

                # --- MT population SUM and MEAN ---
                MT_sum[ei, ai, r]  = np.sum(mt,  dtype=np.float64)
                MT_mean[ei, ai, r] = np.mean(mt, dtype=np.float64)

                # --- MST-like population SUM and MEAN ---
                mt_flat  = mt.reshape(-1).astype(np.float64)      # [D]
                mst_acts = mt_flat @ W_all.T                      # [K]
                MST_sum[ei, ai, r]  = np.sum(mst_acts,  dtype=np.float64)
                MST_mean[ei, ai, r] = np.mean(mst_acts, dtype=np.float64)

    # Collapse helpers
    def _collapse_az(pop3):  # -> mean, std over (elevations, reps)
        return pop3.mean(axis=(0, 2)), pop3.std(axis=(0, 2))

    def _collapse_el(pop3):  # -> mean, std over (azimuths, reps)
        return pop3.mean(axis=(1, 2)), pop3.std(axis=(1, 2))

    # Normalize per panel (curve & sd together)
    def _panel_norm(x_mean, x_std):
        m = np.max(np.abs(x_mean))
        if not np.isfinite(m) or m <= 0:
            m = 1.0
        return x_mean / m, x_std / m

    def _build_curves(pop_MT, pop_MST):
        # vs Azimuth
        mt_az_mean, mt_az_std   = _collapse_az(pop_MT)
        mst_az_mean, mst_az_std = _collapse_az(pop_MST)
        # vs Elevation
        mt_el_mean, mt_el_std   = _collapse_el(pop_MT)
        mst_el_mean, mst_el_std = _collapse_el(pop_MST)

        if normalize_each_panel:
            mt_az_mean, mt_az_std     = _panel_norm(mt_az_mean, mt_az_std)
            mst_az_mean, mst_az_std   = _panel_norm(mst_az_mean, mst_az_std)
            mt_el_mean, mt_el_std     = _panel_norm(mt_el_mean, mt_el_std)
            mst_el_mean, mst_el_std   = _panel_norm(mst_el_mean, mst_el_std)

        return {
            "az": {
                "az": np.asarray(az_list, float),
                "mt_mean": mt_az_mean,  "mt_std": mt_az_std,
                "mst_mean": mst_az_mean, "mst_std": mst_az_std,
            },
            "el": {
                "el": np.asarray(el_list, float),
                "mt_mean": mt_el_mean,  "mt_std": mt_el_std,
                "mst_mean": mst_el_mean, "mst_std": mst_el_std,
            }
        }

    curves_sum  = _build_curves(MT_sum,  MST_sum)
    curves_mean = _build_curves(MT_mean, MST_mean)

    # Plot helper (same layout)
    def _plot_four_panel(curves, title, save_to):
        fig, axs = plt.subplots(2, 2, figsize=(12, 8), sharey=False)

        # Row 1: vs Azimuth
        ax = axs[0, 0]
        ax.errorbar(curves["az"]["az"], curves["az"]["mt_mean"], yerr=curves["az"]["mt_std"],
                    marker="o", capsize=3)
        ax.set_title("MT: Population Activity vs Azimuth (±SD)")
        ax.set_xlabel("Azimuth (deg)"); ax.set_ylabel("Population activity")
        ax.set_xticks([0, 90, 180, 270, 360]); ax.grid(True, linestyle=":", alpha=0.4)

        ax = axs[0, 1]
        ax.errorbar(curves["az"]["az"], curves["az"]["mst_mean"], yerr=curves["az"]["mst_std"],
                    marker="o", capsize=3)
        ax.set_title("MST-like: Population Activity vs Azimuth (±SD)")
        ax.set_xlabel("Azimuth (deg)"); ax.set_ylabel("Population activity")
        ax.set_xticks([0, 90, 180, 270, 360]); ax.grid(True, linestyle=":", alpha=0.4)

        # Row 2: vs Elevation
        ax = axs[1, 0]
        ax.errorbar(curves["el"]["el"], curves["el"]["mt_mean"], yerr=curves["el"]["mt_std"],
                    marker="o", capsize=3)
        ax.set_title("MT: Population Activity vs Elevation (±SD)")
        ax.set_xlabel("Elevation (deg)"); ax.set_ylabel("Population activity")
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90]); ax.grid(True, linestyle=":", alpha=0.4)

        ax = axs[1, 1]
        ax.errorbar(curves["el"]["el"], curves["el"]["mst_mean"], yerr=curves["el"]["mst_std"],
                    marker="o", capsize=3)
        ax.set_title("MST-like: Population Activity vs Elevation (±SD)")
        ax.set_xlabel("Elevation (deg)"); ax.set_ylabel("Population activity")
        ax.set_xticks([-90, -60, -30, 0, 30, 60, 90]); ax.grid(True, linestyle=":", alpha=0.4)

        fig.suptitle(title, fontsize=13)
        plt.tight_layout()
        plt.savefig(save_to, dpi=200)
        print(f"[INFO] Saved: {save_to}")
        return fig

    # Determine filenames
    base = Path(save_path)
    if base.suffix:
        base = base.with_suffix("")  # strip ".png" if provided
    sum_path  = base.with_name(base.name + "_sum.png")
    mean_path = base.with_name(base.name + "_mean.png")

    fig_sum  = _plot_four_panel(curves_sum,  "Population SUM vs heading",  sum_path)
    fig_mean = _plot_four_panel(curves_mean, "Population MEAN vs heading", mean_path)

    figs = {"sum": fig_sum, "mean": fig_mean}
    curves = {"sum": curves_sum, "mean": curves_mean}
    return figs, curves


def analyze_tuning_width_vs_noise(W_all, mt_model, condition, top_k=50, n_noise_levels=30, noise_max=5.0):
    """
    Analyze how MST tuning width changes as Gaussian noise is added to optic flow inputs
    generated from azimuthal heading directions using a 3D motion vector.

    Parameters:
    - W_all: [n_units, D] MST basis vectors
    - mt_model: callable that maps [H, W, 2] optic flow to [H, W, C] MT responses
    - generate_flow: function (v, w) → optic flow [H, W, 2]
    - az_el_to_vector: function (az_deg, el_deg) → 3D translation vector v
    - top_k: number of MST units to track
    - n_noise_levels: number of noise levels to test
    - noise_max: maximum std of Gaussian noise added to optic flow
    """

    import numpy as np
    import matplotlib.pyplot as plt

    azimuths = np.arange(0, 360, 15)
    elevation = 0  # fixed
    w = np.zeros(3)  # no rotation

    # --- Get clean MT responses ---
    mt_responses = []
    for az in azimuths:
        v = az_el_to_vector(az, elevation)
        flow = generate_optic_flow(v, w)
        mt = mt_model(flow).reshape(-1)
        mt_responses.append(mt)
    mt_responses = np.stack(mt_responses)  # [n_az, D]

    mst_activations = mt_responses @ W_all.T  # [n_az, n_units]
    peak_activations = mst_activations.max(axis=0)
    top_indices = np.argsort(peak_activations)[-top_k:]

    noise_levels = np.linspace(0, noise_max, n_noise_levels)
    all_widths = np.zeros((top_k, n_noise_levels))

    for i, unit_idx in enumerate(top_indices):
        for j, sigma in enumerate(noise_levels):
            noisy_responses = []
            for az in azimuths:
                v = az_el_to_vector(az, elevation)
                flow_clean = generate_optic_flow(v, w)
                noise = np.random.normal(0, sigma, size=flow_clean.shape)
                noisy_flow = flow_clean + noise
                mt = mt_model(noisy_flow).reshape(-1)
                response = np.dot(mt, W_all[unit_idx])
                noisy_responses.append(response)

            width = compute_tuning_width(azimuths, np.array(noisy_responses))
            all_widths[i, j] = width

    # --- Plotting ---
    plt.figure(figsize=(10, 6))
    for i in range(top_k):
        plt.plot(noise_levels, all_widths[i], label=f"Unit {top_indices[i]}")
    plt.xlabel("Flow Noise Std (σ)")
    plt.ylabel("Tuning Width (°)")
    plt.title("Effect of Flow Noise on MST Tuning Width")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("mst_tuning_width_vs_flow_noise_"+condition+".png")
    print("[INFO] Saved: mst_tuning_width_vs_flow_noise.png")

    return all_widths



import os
import numpy as np
import matplotlib.pyplot as plt
import cv2

def save_flow_field_samples(
    save_dir="flow_field_samples",
    azimuths_beyeler=np.arange(-180, 181, 30),
    elevation=0,
    grid_size=(32, 32),
    magnitude=4.0
):
    os.makedirs(save_dir, exist_ok=True)
    
    for az_beyeler in azimuths_beyeler:
        # Convert Beyeler azimuth (0=forward) → internal azimuth (90=forward)
        az_internal = (az_beyeler + 90) % 360
        v = az_el_to_vector(az_internal, elevation, magnitude=magnitude)
        w = [0, 0, 0]
        
        flow = generate_optic_flow(v, w, grid_size=grid_size, add_noise=False)
        #flow = generate_optic_flow_beyeler(v, w, grid_size=grid_size, add_noise=False)

        # Save raw flow field
        np.save(os.path.join(save_dir, f"flow_{az_beyeler:+03d}.npy"), flow)

        # Quiver plot visualization
        H, W = flow.shape[:2]
        step = 2
        x = np.arange(0, W, step)
        y = np.arange(0, H, step)
        X, Y = np.meshgrid(x, y)
        fx = flow[::step, ::step, 0]
        fy = flow[::step, ::step, 1]  # flip y for plotting

        plt.figure(figsize=(4, 4))
        plt.quiver(X, Y, fx, fy, scale=1, scale_units='xy', angles='xy')
        plt.title(f"Azimuth {az_beyeler}° (Beyeler)")
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f"flow_{az_beyeler:+03d}.png"))
        plt.close()

    print(f"Saved {len(azimuths_beyeler)} flow fields to: {save_dir}")

def _sanity_check_local_stretch():
    import numpy as np
    from anisotropy_utils import local_geodesic_stretch
    n_el, n_az = 3, 4
    az = np.linspace(0, 360, n_az, endpoint=False)
    el = np.linspace(-60, 60, n_el)
    A, E = np.meshgrid(az, el)
    idx = np.arange(A.size).reshape(A.shape)
    N = n_el * n_az
    # fake pairwise dists with increasing numbers so indexing throws if wrong
    base = np.arange(N*N, dtype=float).reshape(N, N)
    H = local_geodesic_stretch(base, base, az, el, DEBUG_STRETCH=True)
    print("[SANITY] H shape:", H.shape)


def plot_unit_activity_for_headings(
    mt_model,
    W_all,
    headings_deg=(90.0, 0.0),   # forward=90, right=0 (generator convention)
    el_fixed=0.0,
    n_reps=5,
    flow_mag_range=(3.0, 6.0),
    add_rot_noise=False,
    rot_noise_std=0.05,
    grid_size=(15, 15),
    save_prefix="unit_activity",
    mt_unit_mode="channel_sum",  # 'channel_sum' | 'channel_mean' | 'flatten'
    mt_max_units=None,           # only used when mt_unit_mode='flatten'
    normalize_each_panel=False,  # visualize raw magnitude; set True to scale each panel by its max
    # optional azimuth mapping (if your generator uses a different "forward")
    real_forward_deg=None,       # leave None if headings_deg are already in generator convention
    gen_forward_deg=90.0,
    invert_ccw=False,
):
    """
    Plot individual unit activity distributions for MT and MST-like populations at
    specific headings (e.g., forward=90°, right=0°). For each heading, creates a figure:
        Left subplot  = MT units (per-channel or flattened)
        Right subplot = MST-like units (W_all-projected)
    Error bars show mean ± SD across 'n_reps' random magnitude/rotation draws.

    Returns:
      figs: dict mapping heading -> Figure
      stats: dict mapping heading -> {'MT': {'mean':..., 'std':..., 'idx_sort':...},
                                      'MST': {'mean':..., 'std':..., 'idx_sort':...}}
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from pathlib import Path

    def _map_az_for_generator(az_real_deg, real_forward_deg, gen_forward_deg, invert_ccw):
        az = np.asarray(az_real_deg, float)
        if real_forward_deg is None:
            # headings already in generator's convention
            return az
        az_shifted = (az - real_forward_deg) % 360.0
        if invert_ccw:
            az_shifted = (-az_shifted) % 360.0
        return (az_shifted + gen_forward_deg) % 360.0

    # Probe MT shape once
    v0 = az_el_to_vector(headings_deg[0] if real_forward_deg is None
                         else _map_az_for_generator([headings_deg[0]], real_forward_deg, gen_forward_deg, invert_ccw)[0],
                         el_fixed, magnitude=np.mean(flow_mag_range))
    w0 = [0.0, 0.0, 0.0]
    mt0 = mt_model(generate_optic_flow(v0, w0, grid_size=grid_size, add_noise=False))
    if hasattr(mt0, "cpu"): mt0 = mt0.cpu().numpy()
    H, W, C = mt0.shape
    D = H * W * C
    assert W_all.shape[1] == D, f"W_all expects D={W_all.shape[1]} but MT has D={D}"

    rng = np.random.default_rng(123)
    figs, stats = {}, {}

    def _collapse_mt_units(mt, mode):
        if mode == "channel_sum":
            # one value per channel (sum over space)
            return mt.sum(axis=(0, 1)).astype(np.float64)         # [C]
        elif mode == "channel_mean":
            return mt.mean(axis=(0, 1)).astype(np.float64)        # [C]
        elif mode == "flatten":
            flat = mt.reshape(-1).astype(np.float64)              # [D]
            if (mt_max_units is not None) and (len(flat) > mt_max_units):
                # deterministic sub-sampling for reproducibility
                idx = np.linspace(0, len(flat)-1, mt_max_units, dtype=int)
                flat = flat[idx]
            return flat
        else:
            raise ValueError("mt_unit_mode must be 'channel_sum', 'channel_mean', or 'flatten'")

    def _panel_norm(xm, xs):
        if not normalize_each_panel: return xm, xs
        m = np.max(np.abs(xm))
        if not np.isfinite(m) or m <= 0: m = 1.0
        return xm/m, xs/m

    for az in map(float, headings_deg):
        # Map to generator convention if needed (titles keep the original 'az')
        az_gen = az#_map_az_for_generator([az], real_forward_deg, gen_forward_deg, invert_ccw)[0]

        # Accumulate per-unit responses across reps
        MT_units = []
        MST_units = []

        for r in range(n_reps):
            mag = rng.uniform(*flow_mag_range)
            v = az_el_to_vector(az_gen, el_fixed, magnitude=mag)
            w = rng.normal(0.0, rot_noise_std, size=3).tolist() if add_rot_noise else [0.0, 0.0, 0.0]
            flow = generate_optic_flow(v, w, grid_size=grid_size, add_noise=False)

            mt = mt_model(flow)
            if hasattr(mt, "cpu"): mt = mt.cpu().numpy()

            # MT per-unit vector
            mt_vec = _collapse_mt_units(mt, mt_unit_mode)               # [U_mt]
            MT_units.append(mt_vec)

            # MST per-unit vector
            mt_flat = mt.reshape(-1).astype(np.float64)                  # [D]
            mst_vec = mt_flat @ W_all.T                                  # [K]
            MST_units.append(mst_vec)

        MT_units = np.stack(MT_units, axis=0)     # [n_reps, U_mt]
        MST_units = np.stack(MST_units, axis=0)   # [n_reps, K]

        # Mean ± SD across reps
        mt_mean, mt_std = MT_units.mean(axis=0), MT_units.std(axis=0)
        ms_mean, ms_std = MST_units.mean(axis=0), MST_units.std(axis=0)

        # Optional per-panel normalization
        mt_mean, mt_std = _panel_norm(mt_mean, mt_std)
        ms_mean, ms_std = _panel_norm(ms_mean, ms_std)

        # Sort by mean (descending) so spread is easy to see
        idx_mt = np.argsort(-mt_mean)
        idx_ms = np.argsort(-ms_mean)

        # Plot figure for this heading
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

        # MT subplot
        x = np.arange(len(idx_mt))
        axs[0].errorbar(x, mt_mean[idx_mt], yerr=mt_std[idx_mt], fmt='o', markersize=3, capsize=3)
        axs[0].set_title(f"MT units @ azimuth {az:.0f}° (elev {el_fixed:.0f}°)")
        axs[0].set_xlabel("Unit (sorted by mean)"); axs[0].set_ylabel("Response")
        axs[0].grid(True, linestyle=":", alpha=0.4)

        # MST subplot
        x = np.arange(len(idx_ms))
        axs[1].errorbar(x, ms_mean[idx_ms], yerr=ms_std[idx_ms], fmt='o', markersize=3, capsize=3)
        axs[1].set_title(f"MST-like units @ azimuth {az:.0f}° (elev {el_fixed:.0f}°)")
        axs[1].set_xlabel("Unit (sorted by mean)"); axs[1].set_ylabel("Response")
        axs[1].grid(True, linestyle=":", alpha=0.4)

        plt.tight_layout()
        out_path = Path(f"{save_prefix}_heading{int(round(az))}_{mt_unit_mode}.png")
        fig.savefig(out_path, dpi=200)
        print(f"[INFO] Saved: {out_path}")

        figs[az] = fig
        stats[az] = {
            "MT":  {"mean": mt_mean, "std": mt_std, "idx_sort": idx_mt},
            "MST": {"mean": ms_mean, "std": ms_std, "idx_sort": idx_ms},
        }

    return figs, stats




if __name__ == "__main__":

    _sanity_check_local_stretch()

    # === Run full pipeline for both models ===
    # === Parameters ===
    save_flow_field_samples()
    azimuths = np.linspace(0, 361, 27, endpoint=False)
    elevations = np.linspace(-90, 91, 18)
    yaws = np.linspace(-3.5, 3.5, 11)
    n_components = 64
    n_nmf_runs = 15
    grid_size = (15, 15)
    depth_planes = [1, 2, 4, 8, 16, 32, 64]


    eval_azimuths = np.linspace(0, 361, 24, endpoint=False)
    eval_elevations = np.linspace(-90, 90, 19)

    # === Instantiate both MT models ===
    #beyeler_mt = lambda flow: compute_mt_beyeler(flow)
    beyeler_mt = BeyelerMTModel(num_dirs=8, speeds=[2, 4, 8, 16, 32])
    simoncelli_mt_model = SimoncelliApproxMT().to("cpu")

    def compute_mt_simoncelli(flow_np):
        with torch.no_grad():
            response = simoncelli_mt_model(flow_np)  # Pass raw NumPy flow (H, W, 2)
        return response

    # === Dictionary of models to run analysis for ===
    mt_models = {
        "beyeler": beyeler_mt
        #,"simoncelli": compute_mt_simoncelli
    }

    conditions = ["flow+noise", "real", "bias", "flow", "noise"]
    fi_dict = {}
    widths_dict = {}
    azimuths_dict = {}

    for name, mt_model in mt_models.items():
        # (2) MT feature space
        prefix = f"{name}_"
        def motion_fn(azimuth_deg, T=1):
            """
            Generate a flow stack corresponding to a particular azimuth heading.
            Returns a [T, H, W, 2] numpy array.
            """
            v = az_el_to_vector(azimuth_deg, elevation_deg=0.0, magnitude=4.0)
            w = np.zeros(3)  # No rotation (yaw/pitch/roll)

            flow_stack = np.stack([
                generate_optic_flow(v=v, w=w, grid_size=(15, 15), focal_length=16, depth_planes=[2, 4, 8, 16, 32], add_noise=False)
                #generate_optic_flow_beyeler(v=v, w=w, grid_size=(15, 15), focal_length=0.01, depth_planes=[2, 4, 8, 16, 32], add_noise=False)
                for _ in range(T)
            ], axis=0)  # Shape: [T, H, W, 2]

            return flow_stack
        '''offsets = np.arange(0.01, 5, 0.25)
        res_mt = test_heading_discrimination(
            motion_fn, mt_model, W_all=None,
            feature_space="mt", trials=50, jnd_thresh=0.75
        )
        plot_heading_discrimination(res_mt, offsets, save_path=f"{prefix}_JND_mt.png", title_suffix="MT")

        # (3) Raw optic flow feature space
        res_flow = test_heading_discrimination(
            motion_fn, mt_model, W_all=None,
            feature_space="flow", trials=50, jnd_thresh=0.75
        )
        plot_heading_discrimination(res_flow, offsets, save_path=f"{prefix}_JND_flow.png", title_suffix="Flow")'''

        for condition in conditions:
            print(f"\n--- Processing {name.upper()} model | Condition: {condition} ---")

            # === TRAINING SET ===
            if condition == 'real':
                samples_train = generate_real_retinal_dataset("../npfoot1", beyeler_mt)
            else:
                samples_train, headings_train = generate_dataset(mt_model, mode=condition)
            #samples_train, headings_train = generate_dataset_beyeler(mt_model, mode=condition)
            print("Training dataset shape:", samples_train.shape)

            X_flat = samples_train.reshape(samples_train.shape[0], -1)  # (N_samples, D)
            #X_flat = X_flat.astype(np.float32)  # save memory
            #X_flat /= np.linalg.norm(X_flat, axis=1, keepdims=True) + 1e-8  # per-sample L2 norm

            print (X_flat.shape)
            if condition == "real":
                W_all, _, contrib = run_nmf_analysis(
                    X_flat, headings=None, n_components=64, n_runs=14,  ###################################################
                    compute_strict_delta=True, delta_on='train'         ###################################################
                )
            else:
                W_all, _, contrib = run_nmf_analysis(
                        X_flat, headings_train, n_components=64, n_runs=14,  ###################################################
                        compute_strict_delta=True, delta_on='train'         ###################################################
                    )
            np.save(f"{condition}_W_all_nmf_runs.npy", W_all)
            print(f"[INFO] Saved all {W_all.shape[1]} NMF basis vectors to W_all_nmf_runs.npy")
            # === Visualize Receptive Fields ===
            visualize_rf_shapes(W_all, output_file=f"{name}_{condition}.png")
            quantify_rf_shapes(W_all, save_path=f"{name}_{condition}_rf_metrics.csv")

            # === TEST SET (EVALUATION) ===
            test_samples, test_headings = generate_test_dataset(mt_model, eval_azimuths, eval_elevations)
            test_X_flat = test_samples.reshape(test_samples.shape[0], -1)
            #test_X_flat = test_X_flat.astype(np.float32)  # save memory
            #test_X_flat /= np.linalg.norm(test_X_flat) + 1e-8  # L2 normalization
            preferred_dirs, hti_vals = compute_heading_and_hti(W_all, test_X_flat, test_headings)
            print(f"Preferred directions shape: {preferred_dirs.shape}, HTIs: {hti_vals.shape}")
            prefix = f"{name}_{condition}"
            plot_mst_population_tuning(preferred_dirs, hti_vals, prefix=prefix)
            plot_mst_population_tuning_mollweide(
                                        preferred_dirs,
                                        hti_vals,
                                        prefix=prefix,
                                        center_azimuth_deg=90.0,   # 0° centered; use 90.0 if you want "forward" in the middle
                                        s=18,
                                        cmap="viridis",
                                        edgecolor="k",
                                        alpha=0.9,
                                    )
            # indices of the eval stimulus that maximally drives each MST unit (matches preferred_dirs grid)
            R_eval   = test_X_flat @ W_all.T            # [N_eval, K]
            pref_idx = np.argmax(R_eval, axis=0)        # [K]
            # === Anisotropy analysis (MT geometry + overlay MST prefs) ===
            # Build a matching az×el evaluation grid of optic flows, and the corresponding MT responses.
            #eval_elevations = [-60, 0, 60]#np.linspace(-90, 91, 15)
            az_grid = np.array(eval_azimuths)
            el_grid = np.array(eval_elevations)

            flows_eval = []
            mt_eval = []
            for el in el_grid:
                for az in az_grid:
                    v = az_el_to_vector(az, el)       # 3D translation vector
                    w = [0, 0, 0]                      # no rotation for anisotropy map
                    flow = generate_optic_flow(v, w, add_noise=False)   # [H, W, 2]
                    flows_eval.append(flow)
                    mt_eval.append(mt_model(flow))                        # [H, W, C]

            flows_eval = np.stack(flows_eval, axis=0)                     # [N_eval, H, W, 2]
            mt_eval    = np.stack(mt_eval,    axis=0)                     # [N_eval, H, W, C]
            X_eval_flat = mt_eval.reshape(mt_eval.shape[0], -1)           # [N_eval, D]

            # Heading 3D unit vectors for this grid (for population-vector readout)
            A, E = np.meshgrid(az_grid, el_grid)
            heads_grid = np.stack([A.ravel(), E.ravel()], axis=1)         # [N_eval, 2] (az, el)
            heading_vecs3 = headings_to_vectors(heads_grid, magnitude=4.0)

            # Run the geometry suite (makes 4 figures + optional MST overlay)
            out_prefix = f"{name}_{condition}_anis"
            out = run_anisotropy_suite(
                    flows_eval=flows_eval,
                    mt_eval=mt_eval,
                    az_list=az_grid,
                    el_list=el_grid,
                    W_all=W_all,                      # stacked NMF bases (all runs)
                    X_eval_flat=X_eval_flat,
                    heading_vecs3=heading_vecs3,
                    out_prefix=out_prefix
                )
            stretch_map = out["stretch"]
            # ---- Build features for evaluation grid ----
            # MT (flattened)
            X = test_X_flat                           # [N_eval, D]

            # MST
            Y = X @ W_all.T                           # [N_eval, K]

            # ---- Choose ONE normalization and apply to BOTH ----
            # mode = "zscore"  (recommended)  or "l2"
            mode = "zscore"
            Xn = normalize_features(X, mode=mode)
            Yn = normalize_features(Y, mode=mode)

            # (Optional sanity check: should be tiny, ~1e-8..1e-5)
            err = mst_distance_consistency(Xn, W_all)
            print(f"[CHECK] MST distance consistency (Y vs M) after norm → rel. err {err:.2e}")

            # ---- Geodesic vs Great-circle with scaling ----
            mt_comp = geodesic_vs_gc_with_scaling(
                Z_norm=Xn, az_list=eval_azimuths, el_list=eval_elevations,
                n_neighbors=8,
                out_path=f"{prefix}_MT_geodesic_vs_gc_scaled.png"
            )
            mst_comp = geodesic_vs_gc_with_scaling(
                Z_norm=Yn, az_list=eval_azimuths, el_list=eval_elevations,
                n_neighbors=8,
                out_path=f"{prefix}_MST_geodesic_vs_gc_scaled.png"
            )

            # MT feature space (test_X_flat): Z_eval = MT; MST space: Z_eval = MT @ W_all.T
            iso_mt  = jacobian_isotropy(test_X_flat, az_grid, el_grid)
            sqrt_detG = iso_mt["area_gain"] 
            plot_isotropy_maps(iso_mt, az_grid, el_grid, prefix=f"{name}_{condition}_MT_jacob")

            iso_mst = jacobian_isotropy(Y, az_grid, el_grid)
            plot_isotropy_maps(iso_mst, az_grid, el_grid, prefix=f"{name}_{condition}_MST_jacob")

            # === Local-vs-Global MST preference stats ===
            coords_3d = mds3d_of_mt(Xn, az_grid, el_grid, out_prefix=f"{prefix}_MT", make_gif=False)
            stats = mst_pref_local_vs_global_stats(
                pref_az_el=preferred_dirs,   # [n_units, 2]
                hti=hti_vals,
                sqrt_detG=sqrt_detG,
                az_list=az_grid, el_list=el_grid,
                mds_coords=coords_3d
            )
            print(f"[{prefix}] Median sqrt(detG) @ MST prefs: {stats['median_local_at_prefs']:.3f} (global median {stats['median_local_global']:.3f})")
            print(f"[{prefix}] Median boundary @ MST prefs: {stats['median_boundary_at_prefs']:.3f} (global median {stats['median_boundary_global']:.3f})")
            print(f"[{prefix}] Spearman corr(HTI, local sqrt(detG)): {stats['corr_local_HTI']}")
            print(f"[{prefix}] Spearman corr(HTI, boundary score): {stats['corr_boundary_HTI']}")

            # === Reconstruction contribution analysis ===
            # Quick sanity prints

            print ("Local at prefs...")
            local_at_prefs = sample_map_at_prefs(sqrt_detG, az_grid, el_grid, preferred_dirs)
            print ("Boundary score...")
            b_all = boundary_score_mds(coords_3d)
            b_grid = b_all.reshape(len(el_grid), len(az_grid), order="C")
            print ("Boundary at prefs...")
            boundary_at_prefs = sample_map_at_prefs(b_grid, az_grid, el_grid, preferred_dirs)

            print(f"[{prefix}] corr(Δ_k, local sqrt(detG)): {spearmanr(contrib, local_at_prefs, nan_policy='omit')}")
            print(f"[{prefix}] corr(Δ_k, boundary score): {spearmanr(contrib, boundary_at_prefs, nan_policy='omit')}")
            print(f"[{prefix}] corr(Δ_k, HTI): {spearmanr(contrib, hti_vals, nan_policy='omit')}")

            # Build the figure with three panels (Δ vs local/global/HTI)
            plot_contribution_correlations(
                contrib=contrib,
                local_at_prefs=local_at_prefs,
                boundary_at_prefs=boundary_at_prefs,
                hti=hti_vals,
                out_path=f"{prefix}_contrib_corrs.png",
                #log_y=True,
                bins=8
            )
            overlay_contrib_on_stretch_map(stretch_map, az_grid, el_grid,
                                preferred_dirs, contrib,
                                out_path=f"{prefix}_contrib_on_MT_stretch.png")

            overlay_contrib_on_mds3d(coords_3d, pref_idx, contrib,
                out_path=f"{prefix}_contrib_on_MDS3D.png", title_suffix="(argmax)")

            # Optional: histogram comparing MST-preference locations vs global map
            plot_pref_vs_global_hist(
                local_map=sqrt_detG,
                az_list=az_grid, el_list=el_grid,
                local_at_prefs=local_at_prefs,
                label="√det(G)",
                out_path=f"{prefix}_prefs_vs_global_sqrtDetG_hist.png"
            )

            coords_mst = mds3d_of_mst(
                Y_eval_flat=Yn,
                az_list=az_grid, el_list=el_grid,
                out_prefix=f"{prefix}_MST",
                make_gif=True
            )
            az_list  = np.arange(0.0, 360.0, 10.0)   # every 10°, adjust as desired
            el_list = np.arange(-90.0, 90.0, 10.0)
            #coords2 = mds2d_of_mt(Xn, az_list, el_list, out_prefix="anis_demo2", random_state=0)

            # 1) MT metric (Wei)
            wei_mt  = wei_metric_from_responses(Xn, az_grid, el_grid, deg=True)
            plot_wei_metric_maps(wei_mt, az_grid, el_grid, prefix=f"{prefix}_MT", title_suffix="(MT)")

            # 2) MST metric (Wei)
            wei_mst = wei_metric_from_responses(Yn, az_grid, el_grid, deg=True)
            plot_wei_metric_maps(wei_mst, az_grid, el_grid, prefix=f"{prefix}_MST", title_suffix="(MST)")

            # Choose ring parameters
            el_fixed_list = [-60, -20, 0.0, 20, 60]
            az_list  = np.arange(0.0, 360.0, 10.0)   # every 10°, adjust as desired
            # MT space:  Xn  (normalized MT features, shape [N_eval, D])
            # MST space: Yn  (normalized MST features, shape [N_eval, K])
            Z_for_circularity = Yn   # <- or Xn if you want MT instead

            # Angles must match the *row order* used to build Z_for_circularity.
            # Your eval loop is: for el in el_grid: for az in az_grid: ...
            print (az_grid, el_grid)

            stim_az_deg, stim_el_deg = grid_angles(az_grid, el_grid, order="C")

            print (stim_az_deg, stim_el_deg)


            # Sanity: shapes should agree
            assert Z_for_circularity.shape[0] == stim_az_deg.shape[0] == stim_el_deg.shape[0], \
                f"Shape mismatch: Z={Z_for_circularity.shape[0]}, az={stim_az_deg.shape[0]}, el={stim_el_deg.shape[0]}"

            # Build the RDM in the chosen space (use 'cosine' if you want scale/offset invariance)
            RDM_all = build_rdm(Z_for_circularity, metric="euclidean")
            # RDM_all = build_rdm(Z_for_circularity, metric="cosine")  # optional alternative

            # Now run the elevation-wise MDS circularity analysis
            metrics = plot_mds_circularity_by_elevation(
                RDM_all,
                stim_az_deg,
                stim_el_deg,
                prefix=f"{prefix}_MST",                 # or _MT if you used Xn
                bin_edges=np.arange(-90, 100, 10)       # 10° bins
            )

            Z_for_circularity = Xn   # <- or Xn if you want MT instead

            # Angles must match the *row order* used to build Z_for_circularity.
            # Your eval loop is: for el in el_grid: for az in az_grid: ...
            stim_az_deg, stim_el_deg = grid_angles(az_grid, el_grid, order="C")

            # Sanity: shapes should agree
            assert Z_for_circularity.shape[0] == stim_az_deg.shape[0] == stim_el_deg.shape[0], \
                f"Shape mismatch: Z={Z_for_circularity.shape[0]}, az={stim_az_deg.shape[0]}, el={stim_el_deg.shape[0]}"

            # Build the RDM in the chosen space (use 'cosine' if you want scale/offset invariance)
            RDM_all = build_rdm(Z_for_circularity, metric="euclidean")
            # RDM_all = build_rdm(Z_for_circularity, metric="cosine")  # optional alternative

            # Now run the elevation-wise MDS circularity analysis
            metrics = plot_mds_circularity_by_elevation(
                RDM_all,
                stim_az_deg,
                stim_el_deg,
                prefix=f"{prefix}_MT",                 # or _MT if you used Xn
                bin_edges=np.arange(-90, 100, 10)       # 10° bins
            )



            for el_fixed in el_fixed_list:
                # (A) MT ring 2D MDS
                X_ring_MT, RDM_MT, coords2_MT = mds2d_ring_MT(
                    get_mt_fn=get_mt_vec,
                    az_list=az_list,
                    el_fixed_deg=el_fixed,
                    out_prefix="ring_MT_el_"+str(el_fixed),
                    rdm_metric="euclidean",
                    random_state=10
                )

                # (B) MST(NMF) ring 2D MDS  (requires trained W, shape [K, D_MT])
                # e.g., W = np.load("flow_W_all_nmf_runs.npy")[:K,:] or from your pipeline
                H_ring, RDM_H, coords2_H = mds2d_ring_MST_NMF(
                    get_mt_fn=get_mt_vec,
                    W=W_all,
                    az_list=az_list,
                    el_fixed_deg=el_fixed,
                    out_prefix=condition+"_ring_MSTNMF_el_"+str(el_fixed),
                    rdm_metric="euclidean",
                    random_state=0
                )

            # Quick scalar summaries you can print:
            def summarize_metric(m):
                ag = m["area_gain"]
                iso = m["isotropy"]
                return dict(
                    area_gain_mean=float(np.nanmean(ag)),
                    area_gain_var=float(np.nanvar(ag)),
                    isotropy_mean=float(np.nanmean(iso)),
                    isotropy_med=float(np.nanmedian(iso))
                )

            print("[Wei/MT]", summarize_metric(wei_mt))
            print("[Wei/MST]", summarize_metric(wei_mst))

            # --- FIXED: Use azimuths from test headings ---
            azimuths_eval = np.degrees(np.arctan2(test_headings[:, 2], test_headings[:, 0])) % 360
            R = test_X_flat @ W_all.T  # [n_stimuli, n_units]

            _ = plot_population_activity_vs_heading(
                    mt_model,
                    W_all,
                    az_list=np.arange(0, 360, 15),
                    el_list=np.arange(-90, 91, 15),
                    n_reps=5,
                    add_rot_noise=False,              # set True if you want rotation jitter
                    save_path="population_activity_vs_heading.png",
                    normalize_each_panel=False
                )
            figs, stats = plot_unit_activity_for_headings(
                mt_model=mt_model,
                W_all=W_all,
                headings_deg=(90.0, 0.0),   # forward, right (generator convention)
                el_fixed=0.0,
                n_reps=5,
                flow_mag_range=(3.0, 6.0),
                add_rot_noise=False,
                grid_size=(15, 15),
                save_prefix="unit_activity",
                mt_unit_mode="channel_sum",   # or "channel_mean" / "flatten"
                normalize_each_panel=False,   # set True to scale each panel to its own max
                real_forward_deg=None         # angles already match generator (90° is forward)
            )

            save_model_mst_responses(
                mt_model=mt_model,          # your normalized MT
                W_all=W_all,                # [K, D] basis you already trained
                ring_npz_path="../NeuralComparison/bio_MST_vis_ring_bundle.npz",
                out_prefix="model_mst_MTnorm",
            )
        
            export_model_fullspace_to_csv(
                    mt_model,
                    W_all,                   # [K, D]
                    np.arange(0, 361, 15), np.arange(-90, 91, 45),        # lists of ints/floats
                    f"norm_activity_{condition}.csv",                 # path to write
                    flow_mag=4.0, grid_size=(15,15), yaw=0.0,
                    real_forward_deg=0.0, gen_forward_deg=90.0, invert_ccw=False,
                    dtype=np.float32,
                )

            '''saved_norm = save_model_mst_responses_multi_elev(
                mt_model=mt_model,
                W_all=W_all,
                elevations=np.arange(-90, 91, 45),
                out_prefix="model_mst_MTnorm",
                ring_base=f"../NeuralComparison/3D_Translation_Tuning_MSTd/mstd_vis_interp",
                ring_kind="norm",      # usually "raw" for real data
                yaw=0.0,
                flow_mag=4.0,
                grid_size=(15, 15),
                real_forward_deg=0.0,
                gen_forward_deg=90.0,
                invert_ccw=False,
            )'''

            # --- Compute Fisher Information with azimuths_eval ---
            fi_vals, unique_azimuths = compute_fisher_information(R, azimuths_eval)
            plot_fisher_information(fi_vals, prefix=prefix)

            fi_dict[prefix] = fi_vals
            azimuths_dict[prefix] = unique_azimuths
            widths_dict[prefix] = compute_fisher_widths(fi_vals, unique_azimuths)

            # === Linear Decoding with JND Estimation ===
            print("Estimating heading JNDs...")
            base_azimuths = [0, 45, 90, 135, 215, 270, 315]
            offsets = np.arange(0.01, 5, 0.25)  # e.g., 1° to 31° in 2° steps

            def mt_response_fn(flow_stack):
                mt = mt_model(flow_stack)
                return mt  # [T, H, W, D]

            res_mst = test_heading_discrimination(
                motion_fn, mt_model, W_all=W_all,
                feature_space="mst", trials=50, jnd_thresh=0.75
            )
            plot_heading_discrimination(res_mst, offsets, save_path=f"{prefix}_JND_mst.png", title_suffix="MST")

            plot_mst_heading_tuning_curves_multiple(
                W_all=W_all,
                heading_vectors=test_headings,
                test_data=test_X_flat,
                save_path=f"{name}_{condition}_tuning_curves.png"
            )
            plot_tuning_width_vs_pref_dir_multiple(
                mt_model=mt_response_fn,
                W_all=W_all,
                save_path=f"{name}_{condition}_mst_tuning_widths.png",
                debug_plot_dir=f"{name}_{condition}_mst_tuning_curves"
            )
            pref_az, widths = plot_tuning_width_vs_pref_dir_el0(
                W_all, mt_model,
                n_units_per_run=64,
                el_fixed=0.0,
                grid_size=(15,15),
                flow_mag=4.0,
                save_path=f"{name}_{condition}_mst_tuning_widths_el0.png",
                debug_plot_dir="debug_tuning_curves_el0"
            )

            '''pref_az, widths = plot_tuning_width_vs_pref_dir_el0_vectorsum(
                W_all, mt_model,
                n_units_per_run=64,
                el_fixed=0.0,
                grid_size=(64,64),
                flow_mag=5.0,
                rectify="clip0",
                save_path=f"{name}_{condition}_mst_tuning_widths_el0_vectorsum.png",
                debug_plot_dir="debug_tuning_curves_el0_vectorsum"
            )'''


            #_ = analyze_tuning_width_vs_noise(W_all, test_headings, test_X_flat, top_k=5)
            #analyze_tuning_width_vs_noise(W_all, beyeler_mt, condition)
            

            
            #print("JNDs:")
            #for az, res in results.items():
            #    print(f"Az {az}° → JND: {res['jnd']}")

    '''quit()
    # === Analysis using real optic flow data ===
    beyeler_mt = BeyelerMTModel(num_dirs=16, speeds=[2, 4, 8, 16, 32])
    real_samples = generate_real_retinal_dataset("../npfoot1", beyeler_mt)
    X_real = real_samples.reshape(real_samples.shape[0], -1)
    print("Training dataset shape:", real_samples.shape)
    #X_real = X_real.flatten()
    #X_real /= np.linalg.norm(X_real) + 1e-8  # L2 normalization
    W_real, _, contrib = run_nmf_analysis(X_real, headings=None, n_components=64, n_runs=15)
    visualize_rf_shapes(W_real, output_file="real_data.png")
    condition = "real"
    name = "beyeler"
    # === TEST SET (EVALUATION) ===
    test_samples, test_headings = generate_test_dataset(mt_model, eval_azimuths, eval_elevations)
    test_X_flat = test_samples.reshape(test_samples.shape[0], -1)
    #test_X_flat = test_X_flat.astype(np.float32)  # save memory
    #test_X_flat /= np.linalg.norm(test_X_flat) + 1e-8  # L2 normalization
    preferred_dirs, hti_vals = compute_heading_and_hti(W_real, test_X_flat, test_headings)
    print(f"Preferred directions shape: {preferred_dirs.shape}, HTIs: {hti_vals.shape}")
    prefix = f"{name}_{condition}"
    plot_mst_population_tuning(preferred_dirs, hti_vals, prefix=prefix)

    plot_mst_heading_tuning_curves_multiple(
        W_all=W_real,
        heading_vectors=test_headings,
        test_data=test_X_flat,
        save_path=f"{name}_{condition}_tuning_curves.png"
    )
    plot_tuning_width_vs_pref_dir_multiple(
        mt_model=mt_response_fn,
        W_all=W_real,
        save_path=f"{name}_{condition}_mst_tuning_widths.png",
        debug_plot_dir=f"{name}_{condition}_mst_tuning_curves"
    )

    #_ = analyze_tuning_width_vs_noise(W_all, test_headings, test_X_flat, top_k=5)
    analyze_tuning_width_vs_noise(W_real, beyeler_mt, condition)


    # === Linear Decoding with JND Estimation ===
    print("Estimating heading JNDs...")
    base_azimuths = [45, 90, 135, 215, 270, 315]
    offsets = np.arange(0.01, 5, 0.1)  # e.g., 1° to 31° in 2° steps
    results = test_heading_discrimination(
        motion_fn=motion_fn,
        mt_model=mt_response_fn,
        W_all=W_real,
        base_azimuths=base_azimuths,
        offsets=offsets,
        T=1,
        trials=50,
        jnd_thresh=0.75
    )

    plot_heading_discrimination(results, offsets, save_path="real_heading_discrimination.png")
    print("JNDs:")
    for az, res in results.items():
        print(f"Az {az}° → JND: {res['jnd']}")
    quantify_rf_shapes(W_all, save_path="real_rf_metrics.csv")


    quit()
    # === Summary Plots ===
    plot_aligned_population_fisher(fi_dict, azimuths_dict)
    plot_total_fisher_histogram(fi_dict)
    plot_fisher_widths_histogram(widths_dict)

    # === Analysis with biased MT preference distributions ===
    modify_mt_preference_distribution(beyeler_mt, direction_bias_fn=cosine_bias)
    samples_biased, headings_biased = generate_dataset(beyeler_mt, azimuths, elevations, yaws, mode="flow")
    X_biased = samples_biased.reshape(samples_biased.shape[0], -1)
    X_biased = X_biased.flatten()
    X_biased /= np.linalg.norm(X_biased) + 1e-8  # L2 normalization
    W_biased, _, contrib = run_nmf_analysis(X_biased, headings_biased, n_components=64, n_runs=1)
    visualize_rf_shapes(W_biased, output_file="biased_beyler.png")
    quantify_rf_shapes(W_all, save_path="biased_beyeler_rf_metrics.csv")

    # === Analysis using real optic flow data ===
    beyeler_mt = BeyelerMTModel(num_dirs=24, speeds=[1, 2, 4, 8])
    real_samples = generate_real_retinal_dataset("npfoot1", beyeler_mt)
    X_real = real_samples.reshape(real_samples.shape[0], -1)
    X_real = X_real.flatten()
    X_real /= np.linalg.norm(X_real) + 1e-8  # L2 normalization
    W_real, _ = run_nmf_analysis(X_real, headings=None, n_components=64, n_runs=15)
    visualize_rf_shapes(W_real, output_file="real_data.png")
    # === Linear Decoding with JND Estimation ===
    print("Estimating heading JNDs...")
    base_azimuths = [45, 90, 135, 215, 270, 315]
    offsets = np.arange(0.01, 5, 0.1)  # e.g., 1° to 31° in 2° steps
    results = test_heading_discrimination(
        motion_fn=motion_fn,
        mt_model=mt_response_fn,
        W_all=W_all,
        base_azimuths=base_azimuths,
        offsets=offsets,
        T=1,
        trials=50,
        jnd_thresh=0.75
    )

    plot_heading_discrimination(results, offsets, save_path="real_heading_discrimination.png")
    print("JNDs:")
    for az, res in results.items():
        print(f"Az {az}° → JND: {res['jnd']}")
    quantify_rf_shapes(W_all, save_path="real_rf_metrics.csv")

    # === Efficient coding diagnostic ===
    summarize_efficient_coding_insights(W_real, X_real @ W_real.T)'''

