# anisotropy_utils.py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances
from sklearn.manifold import Isomap
from sklearn.metrics import pairwise_distances
from sklearn.manifold import MDS
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D projection)
from scipy.stats import spearmanr, pearsonr
def make_rotating_gif(fig, ax, out_path,
                      elev=None, azim_start=0, azim_end=360,
                      n_frames=72, fps=12, dpi=150):
    """
    Rotate a 3D matplotlib axis and save as a GIF with fixed frame size.
    """
    import io, imageio.v3 as iio
    import numpy as np

    # Lock axis limits/aspect so content doesn't rescale
    xlim = ax.get_xlim3d()
    ylim = ax.get_ylim3d()
    zlim = ax.get_zlim3d()
    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect((1, 1, 1))

    # Keep current elevation if not specified
    if elev is None:
        elev = ax.elev

    # IMPORTANT: fix layout so figure size is constant across frames
    try:
        fig.set_tight_layout(False)
    except Exception:
        pass
    # Also avoid auto-adjust changing the canvas
    try:
        fig.subplots_adjust(left=0.06, right=0.94, bottom=0.06, top=0.94)
    except Exception:
        pass

    azims = np.linspace(azim_start, azim_end, n_frames, endpoint=False)
    frames = []

    for az in azims:
        ax.view_init(elev=elev, azim=az)
        ax.set_xlim3d(xlim); ax.set_ylim3d(ylim); ax.set_zlim3d(zlim)
        fig.canvas.draw()  # render with current view

        # Save to PNG buffer with a **fixed** bbox (no 'tight')
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)  # <- no bbox_inches='tight'
        buf.seek(0)
        frames.append(iio.imread(buf))
        buf.close()

    # All frames now have identical shape
    iio.imwrite(out_path, frames, loop=0, fps=fps)
    print(f"[GIF] Saved: {out_path}")
def mst_pref_from_W(W_all, X_eval_flat, heading_vecs3):
    """
    Compute MST-like unit preferences (az, el) and HTI from NMF bases.

    W_all: [n_units, D]
    X_eval_flat: [N_eval, D] flattened MT responses for eval grid
    heading_vecs3: [N_eval, 3] unit vectors for (az, el) grid (same order as X_eval_flat)

    Returns:
      pref_az_el: [n_units, 2] (az, el) in degrees
      hti:        [n_units]
      pref_idx:   [n_units] index (0..N_eval-1) of argmax stimulus
      R_all:      [N_eval, n_units] activations (for optional reuse)
    """
    R_all = X_eval_flat @ W_all.T                             # [N_eval, n_units]
    pref_idx = np.argmax(R_all, axis=0)                      # [n_units]

    # population vector preference (more robust than argmax)
    vec = R_all.T @ heading_vecs3                            # [n_units, 3]
    vec = vec / (np.linalg.norm(vec, axis=1, keepdims=True) + 1e-8)
    az = (np.degrees(np.arctan2(vec[:, 2], vec[:, 0])) % 360)
    el = -np.degrees(np.arcsin(vec[:, 1]))                   # sign to match your convention
    pref_az_el = np.stack([az, el], axis=1)

    # HTI per unit
    r_max = R_all.max(axis=0)
    r_avg = R_all.mean(axis=0)
    hti = (r_max - r_avg) / (r_max + r_avg + 1e-8)

    return pref_az_el, hti, pref_idx, R_all


def overlay_mst_on_mds3d(
    mds_coords,                 # [N_eval, 3]
    az_list, el_list,           # 1D grids used to build X_eval_flat
    W_all, X_eval_flat, heading_vecs3,
    out_prefix="anis",
    base_alpha=0.15,
    make_gif=True,
    gif_frames=90,
    gif_fps=15,
    gif_dpi=140,
    gif_elev=None               # None -> use current elevation
):
    """
    Plot MST 'units' on top of the 3D MDS of MT space.
    - Background: all eval stimuli (faint), colored by azimuth.
    - Overlay: MST units (one per NMF basis), colored and sized by HTI.

    Produces:
      *_mds3d_overlay_max.png/.gif        (MST at argmax stimulus)
      *_mds3d_overlay_centroid.png/.gif   (MST at response-weighted centroid)
    """
    # labels in same flattened order (el-major, az-minor)
    A, E = np.meshgrid(az_list, el_list)
    az_flat = A.ravel(order="C")
    # el_flat = E.ravel(order="C")  # not used here

    # get preferences, HTI, indices, and activations
    pref_az_el, hti, pref_idx, R_all = mst_pref_from_W(W_all, X_eval_flat, heading_vecs3)

    # --- background scatter (all eval points) ---
    def _background(ax):
        p_bg = ax.scatter(
            mds_coords[:, 0], mds_coords[:, 1], mds_coords[:, 2],
            c=az_flat, cmap="hsv", s=15, alpha=base_alpha
        )
        cb = plt.colorbar(p_bg, ax=ax, fraction=0.03, pad=0.08)
        cb.set_label("Azimuth (deg)")
        ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2"); ax.set_zlabel("MDS3")

    # size + color by HTI
    sizes = 40 + 120 * np.clip(hti, 0, 1)       # 40–160 pts
    colors = hti

    # 1) Plot at stimulus of max response
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    _background(ax)
    mst_xyz = mds_coords[pref_idx]              # [n_units, 3]
    p = ax.scatter(mst_xyz[:, 0], mst_xyz[:, 1], mst_xyz[:, 2],
                   c=colors, s=sizes, cmap="viridis", edgecolor="k", linewidth=0.3)
    ax.scatter(0, 0, 0, c="k", s=140, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    cb2 = plt.colorbar(p, ax=ax, fraction=0.03, pad=0.02)
    cb2.set_label("HTI")
    ax.set_title("MST units on MT MDS (argmax location)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_mds3d_overlay_max.png", dpi=150)

    if make_gif:
        make_rotating_gif(
            fig, ax,
            f"{out_prefix}_mds3d_overlay_max.gif",
            elev=(ax.elev if gif_elev is None else gif_elev),
            azim_start=0, azim_end=360,
            n_frames=gif_frames, fps=gif_fps, dpi=gif_dpi
        )
    plt.close(fig)

    # 2) Plot at response-weighted centroid in MDS space
    #    (uses soft argmax over the grid for each MST unit)
    R_pos = np.maximum(R_all, 0)
    w = R_pos / (R_pos.sum(axis=0, keepdims=True) + 1e-8)    # [N_eval, n_units]
    centroid = (w.T @ mds_coords)                             # [n_units, 3]

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    _background(ax)
    p = ax.scatter(centroid[:, 0], centroid[:, 1], centroid[:, 2],
                   c=colors, s=sizes, cmap="viridis", edgecolor="k", linewidth=0.3)
    ax.scatter(0, 0, 0, c="k", s=140, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    cb2 = plt.colorbar(p, ax=ax, fraction=0.03, pad=0.02)
    cb2.set_label("HTI")
    ax.set_title("MST units on MT MDS (response-weighted centroid)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_mds3d_overlay_centroid.png", dpi=150)

    if make_gif:
        make_rotating_gif(
            fig, ax,
            f"{out_prefix}_mds3d_overlay_centroid.gif",
            elev=(ax.elev if gif_elev is None else gif_elev),
            azim_start=0, azim_end=360,
            n_frames=gif_frames, fps=gif_fps, dpi=gif_dpi
        )
    plt.close(fig)

    return {
        "pref_az_el": pref_az_el,
        "hti": hti,
        "pref_idx": pref_idx,
        "centroid_xyz": centroid
    }

def _labels_for_grid(az_list, el_list):
    """
    Make az/elev label vectors in the same flattened order as the stimuli:
      for el in el_list:
        for az in az_list:
           ...
    Returns:
        az_flat: (N,) degrees in [0,360)
        el_flat: (N,) degrees
        shape: (n_el, n_az)
    """
    A, E = np.meshgrid(az_list, el_list)         # shape: (n_el, n_az)
    az_flat = A.ravel(order="C")                  # el-major, az-minor
    el_flat = E.ravel(order="C")
    return az_flat, el_flat, A.shape


def mds3d_of_mt(
    X_eval_flat,
    az_list,
    el_list,
    stretch_map=None,
    out_prefix="anis",
    random_state=0, make_gif=True
):
    """
    3D MDS of MT population responses.

    Args
    ----
    X_eval_flat : [N, D]  flattened MT responses for the eval grid,
                           built in el-major, az-minor order
    az_list, el_list : 1D arrays of eval azimuth/elevation (degrees)
    stretch_map : optional (n_el, n_az) array of local geodesic stretch
                  used to scale marker sizes; low stretch = larger markers
    out_prefix : filename prefix for saved figures
    """
    # Pairwise dissimilarities (Euclidean in MT space)
    D = pairwise_distances(X_eval_flat, metric="euclidean")

    # MDS to 3D
    mds = MDS(n_components=3, dissimilarity="precomputed", random_state=random_state)
    coords = mds.fit_transform(D)  # [N,3]

    # Flattened labels in the same order as X_eval_flat
    az_flat, el_flat, grid_shape = _labels_for_grid(az_list, el_list)
    n_el, n_az = grid_shape

    # Optional size scaling from stretch (low stretch → larger markers)
    if stretch_map is not None:
        assert stretch_map.shape == (n_el, n_az), \
            f"stretch_map must be {(n_el, n_az)}, got {stretch_map.shape}"
        s_flat = stretch_map.ravel(order="C")
        s = 50.0 * (1.0 / (s_flat + 1e-6))       # inverse stretch
        s = np.clip(s, 10.0, 120.0)
    else:
        s = 40.0

    # --- Plot 1: color by azimuth ---
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    p = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                   c=az_flat, s=s, cmap="hsv", alpha=0.95)
    ax.scatter(0, 0, 0, c="k", s=140, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    ax.set_title("MDS(3D) of MT responses (color = azimuth)")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2"); ax.set_zlabel("MDS3")
    cb = fig.colorbar(p, ax=ax, fraction=0.03, pad=0.08)
    cb.set_label("Azimuth (deg)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_mds3d_az.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: color by elevation ---
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    p = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                   c=el_flat, s=s, cmap="coolwarm", alpha=0.95)
    ax.scatter(0, 0, 0, c="k", s=140, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    ax.set_title("MDS(3D) of MT responses (color = elevation)")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2"); ax.set_zlabel("MDS3")
    cb = fig.colorbar(p, ax=ax, fraction=0.03, pad=0.08)
    cb.set_label("Elevation (deg)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_mds3d_el.png", dpi=150)
    plt.close(fig)

    if make_gif:
        # Recreate one compact 3D scatter (e.g., color by azimuth) and rotate it
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        p = ax.scatter(coords[:,0], coords[:,1], coords[:,2],
                       c=az_flat, s=25, cmap="hsv", alpha=0.9)
        cb = plt.colorbar(p, ax=ax, fraction=0.03, pad=0.08)
        cb.set_label("Azimuth (deg)")
        ax.set_title("MDS(3D) – rotating")
        ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2"); ax.set_zlabel("MDS3")
        plt.tight_layout()

        make_rotating_gif(fig, ax, f"{out_prefix}_mds3d_az_rotate.gif",
                          elev=ax.elev, azim_start=0, azim_end=360,
                          n_frames=90, fps=15, dpi=140)
        plt.close(fig)

    return coords  # in case you want to reuse
# ---------- helpers ----------
def headings_to_vectors(headings_deg, magnitude=1.0):
    """headings_deg: [(az, el), ...]  (deg, Beyeler convention) → R^3 unit vectors"""
    az = np.deg2rad(headings_deg[:, 0])
    el = np.deg2rad(headings_deg[:, 1])
    x =  np.cos(el) * np.cos(az)
    y = -np.sin(el)
    z =  np.cos(el) * np.sin(az)
    v = np.stack([x, y, z], axis=1)
    v = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    return v * magnitude

def great_circle_dist_deg(v1, v2):
    """Great-circle distance (deg) between two sets of R^3 unit vectors."""
    dot = np.clip(v1 @ v2.T, -1.0, 1.0)
    return np.rad2deg(np.arccos(dot))

def grid_from(az_list, el_list):
    """Return (A,E,index) where index maps (i,j)→flat index for matrices."""
    A, E = np.meshgrid(az_list, el_list)
    index = np.arange(A.size).reshape(A.shape)
    return A, E, index

# ---------- anisotropy measures ----------
def pairwise_flow_distance(flow_bank, metric="euclidean"):
    """
    flow_bank: [N, H, W, 2] → flatten to [N, H*W*2], return DxD matrix.
    """
    X = flow_bank.reshape(len(flow_bank), -1)
    return pairwise_distances(X, metric=metric)

def pairwise_mt_distance(mt_bank, metric="euclidean"):
    """
    mt_bank: [N, H, W, C] → flatten to [N, H*W*C], return DxD matrix.
    """
    X = mt_bank.reshape(len(mt_bank), -1)
    return pairwise_distances(X, metric=metric)

def isomap_geodesics(X, n_neighbors=8):
    """
    X: [N, D] data matrix (use flattened MT responses).
    Returns: (geo_dists[N,N], embedding[N,2])
    """
    iso = Isomap(n_neighbors=n_neighbors, n_components=2, metric="euclidean")
    emb = iso.fit_transform(X)
    # sklearn stores the geodesic distance graph internally:
    geo = iso.dist_matrix_
    return geo, emb

def local_geodesic_stretch(geo_mat, gc_mat, az_grid, el_grid, DEBUG_STRETCH=True):
    """
    Compute local 'stretch' ≈ geodesic / great-circle to 4-neighbors
    on the (elevation × azimuth) grid. Azimuth wraps; elevation is clamped.
    geo_mat, gc_mat: [N,N] pairwise matrices for the SAME flattened order
    az_grid: 1D azimuths of length n_az
    el_grid: 1D elevations of length n_el
    Returns: stretch heatmap with shape (n_el, n_az)
    """
    import numpy as np

    # A, E, idx have shape (n_el, n_az)
    A, E = np.meshgrid(az_grid, el_grid)
    idx = np.arange(A.size).reshape(A.shape)   # idx[e, a] → flat index
    n_el, n_az = A.shape

    if DEBUG_STRETCH:
        print("[DEBUG] local_geodesic_stretch: n_el, n_az =", n_el, n_az)
        print("[DEBUG] idx shape:", idx.shape, "geo_mat shape:", getattr(geo_mat, "shape", None), "gc_mat shape:", getattr(gc_mat, "shape", None))
        print("[DEBUG] flat N expected:", n_el * n_az)

    # Quick consistency check
    N = n_el * n_az
    assert geo_mat.shape == (N, N) and gc_mat.shape == (N, N), \
        f"Pairwise matrices must be {N}×{N}; got {geo_mat.shape} and {gc_mat.shape}"

    H = np.zeros((n_el, n_az), dtype=np.float64)

    for e in range(n_el):            # row = elevation index
        for a in range(n_az):        # col = azimuth index
            center = idx[e, a]
            nbrs = []
            # azimuth neighbors (wrap on az axis)
            nbrs.append((center, idx[e, (a - 1) % n_az]))
            nbrs.append((center, idx[e, (a + 1) % n_az]))
            # elevation neighbors (no wrap on el axis)
            if e - 1 >= 0:
                nbrs.append((center, idx[e - 1, a]))
            if e + 1 < n_el:
                nbrs.append((center, idx[e + 1, a]))

            g = np.array([geo_mat[p, q] for (p, q) in nbrs], dtype=np.float64)
            c = np.array([gc_mat[p, q]  for (p, q) in nbrs], dtype=np.float64)

            # Avoid 0/0
            H[e, a] = np.nanmedian(g / (c + 1e-9))

            if DEBUG_STRETCH and (e == 0 and a == 0):
                print("[DEBUG] Example center idx:", center, "nbrs:", nbrs)
                print("[DEBUG] Example g:", g[:4], "c:", c[:4], "ratio:", (g[:4] / (c[:4] + 1e-9)))

    return H

def plot_contribution_correlations(
    contrib, local_at_prefs, boundary_at_prefs, hti,
    out_path="contrib_correlations.png",
    eps=None,           # if None, will choose from data (5th percentile of |Δ|, min 1e-9)
    clip_pct=99.0,      # clip |Δ| to this percentile before transforming
    bins=8
):
    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr, linregress

    contrib = np.asarray(contrib, dtype=float)

    # Robust epsilon from data scale
    finite = np.isfinite(contrib)
    absΔ = np.abs(contrib[finite])
    if eps is None:
        if absΔ.size:
            eps = max(1e-9, np.percentile(absΔ, 5))
        else:
            eps = 1e-9

    # Clip |Δ| to reduce leverage of extreme outliers in display
    hi = np.percentile(absΔ, clip_pct) if absΔ.size else 1.0

    def signed_log_display(y):
        y = np.asarray(y, dtype=float)
        m = np.isfinite(y)
        yd = np.zeros_like(y, dtype=float)
        if m.any():
            yclip = np.clip(np.abs(y[m]), 0.0, hi)
            yd[m] = np.sign(y[m]) * np.log10(1.0 + yclip / eps)
        return yd

    def _panel(ax, x, y_raw, xlabel):
        x = np.asarray(x, dtype=float)
        y_raw = np.asarray(y_raw, dtype=float)
        m = np.isfinite(x) & np.isfinite(y_raw)
        x = x[m]; y_raw = y_raw[m]
        y_disp = signed_log_display(y_raw)

        pos = y_raw > 0
        neg = ~pos

        if np.any(pos):
            ax.scatter(x[pos], y_disp[pos], s=22, alpha=0.7, edgecolor='k', linewidth=0.2, label="Δ>0")
        if np.any(neg):
            ax.scatter(x[neg], y_disp[neg], s=28, alpha=0.7, edgecolor='k', linewidth=0.2, marker='v', label="Δ≤0")

        # Stats on RAW Δ (not the transformed display)
        rho_all, p_all = spearmanr(x, y_raw, nan_policy="omit")
        rho_pos, p_pos = (np.nan, np.nan)
        if np.any(pos):
            rho_pos, p_pos = spearmanr(x[pos], y_raw[pos], nan_policy="omit")
            # trend line drawn in display space (visual aid)
            lr = linregress(x[pos], y_disp[pos])
            xx = np.linspace(np.min(x[pos]), np.max(x[pos]), 200)
            ax.plot(xx, lr.intercept + lr.slope * xx, linestyle='--', linewidth=2)

            # binned median trend (positives)
            try:
                edges = np.quantile(x[pos], np.linspace(0, 1, bins+1))
                centers, meds = [], []
                for i in range(len(edges)-1):
                    sel = pos & (x >= edges[i]) & (x < edges[i+1])
                    if sel.sum() >= 3:
                        centers.append(np.median(x[sel]))
                        meds.append(np.median(y_disp[sel]))
                if centers:
                    ax.plot(centers, meds, linewidth=2, alpha=0.9)
            except Exception:
                pass

        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"signed log$_{10}$(1 + |Δ|/ε)  (robust)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=9, frameon=True)
        ax.set_title(f"Spearman ρ={rho_all:.3f}, p={p_all:.1e}  |  ρ⁺={rho_pos:.3f}, p⁺={p_pos:.1e}")

    fig, axs = plt.subplots(1, 3, figsize=(18, 4.8), constrained_layout=True)
    _panel(axs[0], local_at_prefs,    contrib, r"Local area gain  $\sqrt{\det G}$  @ preference")
    _panel(axs[1], boundary_at_prefs, contrib, "Global boundary score (MDS)")
    _panel(axs[2], hti,               contrib, "HTI")

    m_fin = np.isfinite(contrib)
    n = int(m_fin.sum())
    n_neg = int((m_fin & (contrib <= 0)).sum())
    fig.suptitle(f"Reconstruction contribution Δ (K={n}; ε={eps:g}, clip={clip_pct}%) — circles: Δ>0, triangles: Δ≤0",
                 y=1.02, fontsize=13)
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {out_path}  |  {n_neg} units with Δ≤0 (shown as triangles)")


def _grid_edges(vals):
    vals = np.asarray(vals)
    d = np.diff(vals)
    step = float(np.median(d)) if len(d) else 1.0
    edges = np.empty(len(vals) + 1, dtype=float)
    edges[1:-1] = 0.5 * (vals[:-1] + vals[1:])
    edges[0]    = vals[0] - 0.5 * step
    edges[-1]   = vals[-1] + 0.5 * step
    return edges

def overlay_contrib_on_stretch_map(stretch_map, az_list, el_list, pref_dirs, contrib, out_path):
    """
    Plot the MT local-stretch heatmap with MST-unit contributions overlaid.
    Uses imshow+extent (robust) instead of pcolormesh.

    stretch_map : (n_el, n_az) array in el-major, az-minor order
    az_list     : (n_az,) increasing azimuth samples in deg (e.g., 0..345 step 15)
    el_list     : (n_el,) increasing elevation samples in deg (e.g., -90..90)
    pref_dirs   : (K, 2) array of (az, el) preferred headings for MST-like units
    contrib     : (K,) leave-one-out Δ reconstruction errors (can be any real numbers)
    out_path    : output filename
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # --- Validate / coerce shape ---
    C = np.asarray(stretch_map, dtype=float)
    n_el, n_az = len(el_list), len(az_list)
    if C.shape != (n_el, n_az):
        if C.shape == (n_az, n_el):
            C = C.T  # auto-fix common transpose
        else:
            raise ValueError(f"stretch_map shape {C.shape} != (len(el_list), len(az_list)) = {(n_el, n_az)}")

    # --- Cell sizes & extent for imshow ---
    # (we assume roughly uniform sampling)
    if n_az > 1:
        daz = float(np.diff(az_list).mean())
    else:
        daz = 1.0
    if n_el > 1:
        delv = float(np.diff(el_list).mean())
    else:
        delv = 1.0

    # extent = [xmin, xmax, ymin, ymax] in data coords
    extent = [az_list.min(), az_list.max() + daz, el_list.min(), el_list.max() + delv]

    fig, ax = plt.subplots(figsize=(10, 6))

    # Background heatmap
    im = ax.imshow(
        C, origin="lower", extent=extent, aspect="auto",
        cmap="viridis", interpolation="nearest"
    )
    cb = plt.colorbar(im, ax=ax)
    cb.set_label("Local stretch (MT geodesic / great-circle)")

    # --- Overlay contributions ---
    azp = np.mod(pref_dirs[:, 0], 360.0)
    # push exact 360 back to 0 to avoid plotting on the right border
    azp[azp == 360.0] = 0.0
    elp = pref_dirs[:, 1]

    # clip to visible area (inside imshow extent)
    azp = np.clip(azp, extent[0] + 1e-6, extent[1] - 1e-6)
    elp = np.clip(elp, extent[2] + 1e-6, extent[3] - 1e-6)

    contrib = np.asarray(contrib, dtype=float)
    pos = np.isfinite(contrib) & (contrib > 0)

    ax.scatter(azp[pos], elp[pos], s=60, c="orange", edgecolor="k", lw=0.4, label="Δ>0", zorder=3)
    ax.scatter(azp[~pos], elp[~pos], s=60, marker="v", facecolor="white", edgecolor="k", lw=0.4, label="Δ≤0", zorder=3)

    # Tidy axes
    ax.set_xlabel("Azimuth (deg)")
    ax.set_ylabel("Elevation (deg)")
    # lock azimuth to [0, 360] to remove extra half-cell at the right edge
    ax.set_xlim(0.0, 360.0)
    ax.set_ylim(el_list.min(), el_list.max() + delv)
    ax.legend(loc="upper right")
    ax.set_title("MST unit contributions over MT local stretch")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)




def plot_pref_vs_global_hist(local_map, az_list, el_list, local_at_prefs,
                             label="√det(G)", out_path="pref_vs_global_hist.png"):
    """
    local_map: (n_el, n_az) full grid (e.g., sqrt(det G) over headings)
    local_at_prefs: [K] sampled at MST preferred headings
    """
    import numpy as np, matplotlib.pyplot as plt
    all_vals = local_map[np.isfinite(local_map)].ravel()

    plt.figure(figsize=(6.5,4.2))
    bins = np.histogram_bin_edges(all_vals, bins='auto')
    plt.hist(all_vals, bins=bins, alpha=0.5, label="Global (all headings)")
    plt.hist(local_at_prefs, bins=bins, alpha=0.6, label="MST prefs")
    plt.xlabel(label); plt.ylabel("Count")
    plt.title(f"MST preferences vs global distribution ({label})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVE] {out_path}")


# ---------- MST preference from NMF basis ----------
def mst_pref_and_hti(W, X_eval, heading_vecs3):
    """
    W: [K, D] basis (stacked from NMF runs)
    X_eval: [N_eval, D] MT responses for grid headings
    heading_vecs3: [N_eval, 3] R^3 unit vectors of headings (vector convention)
    Returns:
      pref: [K,2] as (az_deg, el_deg)
      hti:  [K]
    """
    R = X_eval @ W.T   # [N_eval, K] MST activity
    pref = []
    hti  = []
    for k in range(R.shape[1]):
        r = R[:, k]
        v = (r[:, None] * heading_vecs3).sum(0)
        v = v / (np.linalg.norm(v) + 1e-9)
        az = (np.degrees(np.arctan2(v[2], v[0])) % 360.0)
        el = -np.degrees(np.arcsin(v[1]))
        pref.append((az, el))
        r_max, r_mean = r.max(), r.mean()
        hti.append((r_max - r_mean) / (r_max + r_mean + 1e-9))
    return np.array(pref), np.array(hti)

import numpy as np
from sklearn.metrics import pairwise_distances
from scipy.optimize import nnls   # if unavailable, see fallback note below


def sample_map_at_prefs(map2d, az_list, el_list, pref_az_el):
    """
    map2d: (n_el, n_az) like sqrt(det G) or anisotropy.
    az_list, el_list: 1D grids (match eval order: for el in el_list, for az in az_list).
    pref_az_el: [N_units, 2] degrees.
    Returns vector of sampled values (nearest-neighbor indexing).
    """
    n_el, n_az = len(el_list), len(az_list)
    vals = []
    for az, el in pref_az_el:
        # nearest indices
        ai = int(np.argmin(np.abs((az_list - az + 180) % 360 - 180)))  # circular
        ei = int(np.argmin(np.abs(el_list - el)))
        vals.append(map2d[ei, ai])
    return np.array(vals)

def boundary_score_mds(mds_coords):
    """
    Simple global 'edge-ness': radial distance from centroid, normalized to [0,1].
    """
    c = mds_coords.mean(axis=0, keepdims=True)
    r = np.linalg.norm(mds_coords - c, axis=1)
    r_min, r_max = np.min(r), np.max(r)
    return (r - r_min) / (r_max - r_min + 1e-12)

def mst_pref_local_vs_global_stats(
    pref_az_el, hti, sqrt_detG, az_list, el_list, mds_coords
):
    """
    Returns dict with summaries:
      - local_values at MST prefs (sqrt(detG))
      - global boundary scores at MST prefs
      - correlations with HTI
    """
    local_at_prefs = sample_map_at_prefs(sqrt_detG, az_list, el_list, pref_az_el)
    b_all = boundary_score_mds(mds_coords)  # per heading
    # map heading -> boundary score
    A, E = np.meshgrid(az_list, el_list)         # (n_el, n_az)
    b_grid = b_all.reshape(E.shape, order="C")
    b_at_prefs = sample_map_at_prefs(b_grid, az_list, el_list, pref_az_el)

    out = {
        "local_at_prefs": local_at_prefs,
        "boundary_at_prefs": b_at_prefs,
        "corr_local_HTI": spearmanr(local_at_prefs, hti, nan_policy="omit"),
        "corr_boundary_HTI": spearmanr(b_at_prefs, hti, nan_policy="omit"),
        "median_local_at_prefs": np.nanmedian(local_at_prefs),
        "median_boundary_at_prefs": np.nanmedian(b_at_prefs),
        "median_local_global": np.nanmedian(sqrt_detG),
        "median_boundary_global": np.nanmedian(b_all),
    }
    return out

from sklearn.linear_model import ElasticNet

from scipy.optimize import lsq_linear
import numpy as np

def solve_codes(X, W, solver='lsq', lam=1e-4, max_iter=2000, tol=1e-6):
    """
    Solve H >= 0 for X ≈ H W (rows of W are bases).
    solver:
      'lsq'   -> lsq_linear with Tikhonov (recommended, robust, positive)
      'nnls'  -> scipy.nnls per row (no ridge, slower)
      'elastic' -> ElasticNet(positive=True) fallback
    Returns H: [N, K]
    """
    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)
    N, D = X.shape
    K, Dw = W.shape
    assert D == Dw

    if solver == 'lsq':
        WT = W.T  # shape D x K
        # build augmented design once
        A = np.vstack([WT, np.sqrt(lam) * np.eye(K)])
        H = np.zeros((N, K), dtype=np.float64)
        zeroK = np.zeros(K, dtype=np.float64)
        for i in range(N):
            b = np.concatenate([X[i], zeroK])
            res = lsq_linear(A, b, bounds=(0.0, np.inf), max_iter=max_iter, tol=tol, verbose=0)
            H[i] = res.x
        return H

    # --- keep your other solvers as fallbacks, if you like ---
    if solver == 'nnls':
        from scipy.optimize import nnls
        WT = W.T.copy(order='F')
        H = np.zeros((N, K), dtype=np.float64)
        for i in range(N):
            hi, _ = nnls(WT, X[i])
            H[i] = hi
        return H

    if solver == 'elastic':
        # See Option B below for a better-behaved ElasticNet setup
        from sklearn.linear_model import ElasticNet
        en = ElasticNet(alpha=1e-6, l1_ratio=1e-6, positive=True,
                        fit_intercept=False, max_iter=5000, tol=1e-5)
        H = np.zeros((N, K), dtype=np.float64)
        WT = W.T
        # column-scale WT to unit norm for faster convergence
        col_norm = np.linalg.norm(WT, axis=0, keepdims=True) + 1e-12
        WTn = WT / col_norm
        for i in range(N):
            en.fit(WTn, X[i])
            H[i] = en.coef_ / col_norm.squeeze()  # undo scaling
        return H

    raise ValueError(f"Unknown solver: {solver}")


def reconstruction_contributions(
    X, W, H=None, take_subset=None, solver='elastic',
    rel_tol=1e-12, active_thresh='auto', elastic_alpha=1e-6
):
    """
    Robust leave-one-out contributions with consistent base/ablated solves.

    Returns:
      contrib_abs: [K] mean absolute Δ (MSE_-k - MSE_base)
      summary: dict with base_err, rel (Δ_rel), active_only, strict_abs, scales
    """
    import numpy as np
    X = np.asarray(X, dtype=np.float64)
    W = np.asarray(W, dtype=np.float64)

    # Solve base H with chosen solver (ignore provided H to keep consistency)
    if solver == 'elastic':
        H = solve_codes(X, W, solver='elastic', alpha=elastic_alpha)
    elif solver in ('nnls', 'ridge', 'lsq'):
        H = solve_codes(X, W, solver=solver)
    else:
        raise ValueError("solver must be 'elastic', 'nnls', or 'ridge'")

    N, D = X.shape
    K = W.shape[0]

    base_rec  = H @ W
    base_errs = np.sum((X - base_rec)**2, axis=1)  # [N]
    base_err  = float(np.mean(base_errs))
    eps = 1e-12

    # Active threshold per unit
    if active_thresh == 'auto':
        thr = np.zeros(K)
        for k in range(K):
            hk = H[:, k]
            nz = hk[hk > 0]
            thr[k] = np.percentile(nz, 25) if nz.size else np.inf
    elif isinstance(active_thresh, (int, float)):
        thr = float(active_thresh) * np.ones(K)
    else:
        thr = np.zeros(K)

    idx_units = np.arange(K) if take_subset is None else np.array(list(take_subset))
    contrib_abs   = np.full(K, np.nan)
    contrib_rel   = np.full(K, np.nan)
    contrib_active= np.full(K, np.nan)

    for k in idx_units:
        print("MST unit reconstruction contributions:", k)
        W_k = np.delete(W, k, axis=0)
        # re-solve codes with the same solver
        if solver == 'elastic':
            H_k = solve_codes(X, W_k, solver='elastic', alpha=elastic_alpha)
        else:
            H_k = solve_codes(X, W_k, solver=solver)
        rec_k = H_k @ W_k
        err_k = np.sum((X - rec_k)**2, axis=1)
        delta_i = err_k - base_errs

        contrib_abs[k] = float(np.mean(delta_i))
        contrib_rel[k] = float(np.mean(delta_i / (base_errs + eps)))

        mask = H[:, k] > thr[k]
        contrib_active[k] = float(np.mean(delta_i[mask])) if np.any(mask) else np.nan

    # Clip only numerical negatives
    tol = rel_tol * max(base_err, 1.0)
    small_neg = np.isfinite(contrib_abs) & (contrib_abs < tol)
    if np.any(small_neg):
        print(f"[reconstruction_contributions] Clipping {small_neg.sum()} tiny Δ_abs to 0 (tol={tol:.3e})")
        contrib_abs[small_neg] = 0.0

    # Strict (no-refit) using the same base H; should be ≥0 if H≈LS optimum
    strict_abs, _ = reconstruction_contributions_strict(X, W, H)

    summary = dict(
        base_err=base_err,
        rel=contrib_rel,
        active_only=contrib_active,
        strict_abs=strict_abs,
        scales=dict(
            mean_norm_X=float(np.mean(np.linalg.norm(X, axis=1))),
            mean_norm_W=float(np.mean(np.linalg.norm(W, axis=1))),
            mean_act=float(np.mean(H)),
            frac_active=float(np.mean(H > 0))
        ),
        solver=solver
    )
    return contrib_abs, summary



# ---------- plotting ----------
def plot_geodesic_vs_gc(geo, gc, path="geodesic_vs_gc.png"):
    import scipy.stats as st
    iu = np.triu_indices_from(geo, k=1)
    x = gc[iu].ravel()
    y = geo[iu].ravel()
    r, _ = st.pearsonr(x, y)
    plt.figure(figsize=(7.2,5.4))
    plt.scatter(x, y, s=6, alpha=0.35)
    lim = max(x.max(), y.max())
    plt.plot([0,lim],[0,lim],'k--',lw=1)
    plt.xlabel("Great-circle distance (deg)")
    plt.ylabel("MT geodesic distance (Isomap graph)")
    plt.title(f"Geodesic vs Great-circle (r={r:.2f})")
    plt.tight_layout(); plt.savefig(path); plt.close()
    return r

def plot_isomap(emb, az, el, tag="az", path="isomap.png"):
    plt.figure(figsize=(7.8,6.4))
    c = az if tag=="az" else el
    cmap = "turbo" if tag=="az" else "coolwarm"
    sc = plt.scatter(emb[:,0], emb[:,1], c=c, s=35, cmap=cmap)
    cb = plt.colorbar(sc); cb.set_label("Azimuth (deg)" if tag=="az" else "Elevation (deg)")
    plt.title(f"Isomap embedding (color={'Azimuth' if tag=='az' else 'Elevation'})")
    plt.tight_layout(); plt.savefig(path); plt.close()

def plot_stretch_heatmap(stretch, az_grid, el_grid, path="local_stretch_heatmap.png"):
    plt.figure(figsize=(12,7))
    plt.imshow(stretch, origin="lower", aspect="auto",
               extent=[az_grid.min(), az_grid.max(), el_grid.min(), el_grid.max()],
               cmap="viridis")
    plt.xlabel("Azimuth (deg)"); plt.ylabel("Elevation (deg)")
    plt.title("Local geodesic stretch in MT space")
    cb = plt.colorbar(); cb.set_label("Local stretch (MT geodesic / Great-circle)")
    plt.tight_layout(); plt.savefig(path); plt.close()

def overlay_pref_on_stretch(pref, hti, az_grid, el_grid, stretch, path="pref_overlay.png"):
    plt.figure(figsize=(12,7))
    plt.imshow(stretch, origin="lower", aspect="auto",
               extent=[az_grid.min(), az_grid.max(), el_grid.min(), el_grid.max()],
               cmap="viridis")
    plt.colorbar(label="Local stretch (MT geodesic / Great-circle)")
    plt.scatter(pref[:,0], pref[:,1], c=hti, s=30, cmap="magma", edgecolor="k")
    plt.xlim(az_grid.min(), az_grid.max()); plt.ylim(el_grid.min(), el_grid.max())
    plt.xlabel("Preferred Azimuth (deg)"); plt.ylabel("Preferred Elevation (deg)")
    plt.title("MST preferences over MT geodesic stretch")
    plt.tight_layout(); plt.savefig(path); plt.close()

# ---------- feature-space normalization ----------
def normalize_features(Z, mode="zscore"):
    """
    Z: [N, D] features (MT or MST). Returns normalized copy.
    mode='zscore': per-dimension z-score (zero mean, unit std)
    mode='l2':     per-sample L2 normalization
    """
    import numpy as np
    Z = np.asarray(Z, dtype=np.float64)
    if mode == "zscore":
        mu = Z.mean(axis=0, keepdims=True)
        sd = Z.std(axis=0, keepdims=True) + 1e-8
        return (Z - mu) / sd
    elif mode == "l2":
        nrm = np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
        return Z / nrm
    else:
        raise ValueError(f"Unknown mode: {mode}")

# ---------- distance consistency check for MST ----------
def mst_distance_consistency(X_norm, W_all):
    """
    Sanity check: distances in MST feature space (Y=XW^T)
    vs. distances induced by M = W^T W on X (should match).
    Returns relative error.
    """
    import numpy as np
    from sklearn.metrics import pairwise_distances

    Y = X_norm @ W_all.T               # [N,K]
    D_Y = pairwise_distances(Y, metric="euclidean")

    M = W_all.T @ W_all                # [D,D]
    XM = X_norm @ M
    Q  = X_norm @ XM.T
    d2 = np.maximum(0, np.diag(Q)[:,None] + np.diag(Q)[None,:] - 2*Q)
    D_M = np.sqrt(d2)

    rel_err = np.linalg.norm(D_Y - D_M) / (np.linalg.norm(D_Y) + 1e-12)
    return rel_err

# ---------- geodesic vs great-circle with scaling ----------
def geodesic_vs_gc_with_scaling(Z_norm, az_list, el_list, n_neighbors=8, out_path=None):
    """
    Compute Isomap geodesics in normalized feature space Z_norm and compare
    to great-circle distances. Also compute an optimal scalar alpha (through-origin)
    to rescale geodesics into 'degree-like' units for visualization.
    Returns dict with r, alpha, and (optionally) saves a plot.
    """
    import numpy as np
    from sklearn.metrics import pairwise_distances
    from sklearn.manifold import Isomap
    import matplotlib.pyplot as plt

    # labels → great-circle matrix (in degrees)
    A, E = np.meshgrid(az_list, el_list)
    heads = np.stack([A.ravel(order="C"), E.ravel(order="C")], axis=1)
    v3 = headings_to_vectors(heads, magnitude=1.0)
    D_gc = great_circle_dist_deg(v3, v3)  # [N,N], degrees

    # feature space distances + geodesics (Isomap graph distances)
    iso = Isomap(n_neighbors=n_neighbors, n_components=2, metric="euclidean")
    _ = iso.fit_transform(Z_norm)
    D_geo = iso.dist_matrix_  # [N,N], in normalized feature units

    # vectorize upper triangle (avoid zeros on diagonal)
    iu = np.triu_indices_from(D_gc, k=1)
    x = D_gc[iu].astype(np.float64)
    y = D_geo[iu].astype(np.float64)

    # Correlation (shape only)
    r = np.corrcoef(x, y)[0, 1]

    # Best scalar alpha so that alpha * D_geo ≈ D_gc in least-squares sense
    # (through-origin linear regression): alpha = <x, y> / <y, y>  (with x=D_gc, y=D_geo)
    # We scale geodesic to degree-like units for plotting only.
    denom = np.dot(y, y) + 1e-12
    alpha = float(np.dot(x, y) / denom)

    if out_path:
        plt.figure(figsize=(6, 4.5))
        plt.scatter(x, alpha * y, s=6, alpha=0.5)
        maxv = max(x.max(), (alpha * y).max())
        plt.plot([0, maxv], [0, maxv], 'k--', lw=1)
        plt.xlabel("Great-circle distance (deg)")
        plt.ylabel("Geodesic distance (scaled to deg)")
        plt.title(f"Geodesic vs Great-circle (r={r:.2f}, α={alpha:.3g})")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

    return {"r": r, "alpha": alpha, "D_gc": D_gc, "D_geo": D_geo}

def run_anisotropy_in_feature_space(
    Z_eval,                 # [N_eval, Dz] features per heading (here: MST activations)
    az_list, el_list,       # 1D grids defining the N_eval order (el-major, az-minor)
    out_prefix="anis_mst",
    make_isomap=True, n_neighbors=8
):
    """
    Reuse the same pipeline (geodesic vs GC, local stretch, Isomap)
    but on arbitrary features Z_eval (e.g., MST activations).
    """
    import numpy as np
    from sklearn.metrics import pairwise_distances
    from sklearn.manifold import Isomap

    # Great-circle matrix (ground truth)
    A, E = np.meshgrid(az_list, el_list)
    heads = np.stack([A.ravel(order="C"), E.ravel(order="C")], axis=1)
    v3 = headings_to_vectors(heads, 1.0)
    D_gc = great_circle_dist_deg(v3, v3)

    # Pairwise in feature space, and Isomap geodesics
    D_feat = pairwise_distances(Z_eval, metric="euclidean")
    if make_isomap:
        iso = Isomap(n_neighbors=n_neighbors, n_components=2, metric="euclidean")
        emb = iso.fit_transform(Z_eval)
        G = iso.dist_matrix_
    else:
        emb, G = None, D_feat  # fallback (not ideal)

    # Plots: geodesic vs GC + Isomap (if available)
    r = plot_geodesic_vs_gc(G, D_gc, path=f"{out_prefix}_geodesic_vs_gc.png")
    if emb is not None:
        plot_isomap(emb, heads[:,0], heads[:,1], tag="az", path=f"{out_prefix}_isomap_az.png")
        plot_isomap(emb, heads[:,0], heads[:,1], tag="el", path=f"{out_prefix}_isomap_el.png")

    # Local stretch heatmap
    stretch = local_geodesic_stretch(G, D_gc, az_list, el_list)
    plot_stretch_heatmap(stretch, az_list, el_list, path=f"{out_prefix}_local_stretch.png")

    # Return summary metrics for quantitative comparison
    meanS = np.nanmean(stretch); stdS = np.nanstd(stretch)
    cvS = stdS / (meanS + 1e-12)
    return {"r_gc_geo": r, "stretch": stretch, "meanS": meanS, "stdS": stdS, "cvS": cvS}

def _grid_index_helpers(az_list, el_list):
    A, E = np.meshgrid(az_list, el_list)  # shape (n_el, n_az)
    idx = np.arange(A.size).reshape(A.shape)
    return A, E, idx

def _central_diff_1d(values, step, wrap=False):
    # values: 1D array along az OR el; returns central diff per index.
    n = len(values)
    dv = np.zeros(n, dtype=np.float64)
    for i in range(n):
        im1 = (i-1) % n if wrap else max(i-1, 0)
        ip1 = (i+1) % n if wrap else min(i+1, n-1)
        denom = (2*step if (wrap or (0<i<n-1)) else (step if i==0 or i==n-1 else 2*step))
        dv[i] = (values[ip1] - values[im1]) / denom
    return dv

def jacobian_isotropy(
    Z_eval,                 # [N_eval, Dz], el-major, az-minor order
    az_list, el_list,       # 1D arrays (deg)
    deg_step_az=None, deg_step_el=None
):
    """
    Finite-difference Jacobians in feature space Z (MT or MST).
    Returns dict with maps (n_el, n_az): lambda1, lambda2, isotropy, area_gain.
    """
    import numpy as np

    n_el, n_az = len(el_list), len(az_list)
    assert Z_eval.shape[0] == n_el * n_az, "Z_eval must match el-major, az-minor order"

    # default steps: grid spacings (degrees)
    if deg_step_az is None: deg_step_az = float(np.mean(np.diff(az_list)))
    if deg_step_el is None: deg_step_el = float(np.mean(np.diff(el_list)))

    # reshape features to (n_el, n_az, Dz)
    Dz = Z_eval.shape[1]
    Z = Z_eval.reshape(n_el, n_az, Dz)

    # ∂Z/∂θ (azimuth), wrap in az; ∂Z/∂φ (elevation), clamp
    dZ_daz = np.zeros_like(Z)
    for e in range(n_el):
        # vectorize over feature dim: central diff along az axis
        dZ_daz[e, :, :] = np.vstack([
            _central_diff_1d(Z[e, :, d], deg_step_az, wrap=True) for d in range(Dz)
        ]).T

    dZ_del = np.zeros_like(Z)
    for a in range(n_az):
        dZ_del[:, a, :] = np.vstack([
            _central_diff_1d(Z[:, a, d], deg_step_el, wrap=False) for d in range(Dz)
        ]).T

    # build G = J^T J per cell; get eigvals
    lambda1 = np.zeros((n_el, n_az))
    lambda2 = np.zeros((n_el, n_az))
    area_gain = np.zeros((n_el, n_az))
    isotropy = np.zeros((n_el, n_az))

    for e in range(n_el):
        for a in range(n_az):
            g11 = np.dot(dZ_daz[e,a], dZ_daz[e,a])
            g22 = np.dot(dZ_del[e,a], dZ_del[e,a])
            g12 = np.dot(dZ_daz[e,a], dZ_del[e,a])
            G = np.array([[g11, g12],[g12, g22]], dtype=np.float64)
            # eigvals sorted descending
            w = np.linalg.eigvalsh(G)
            l1, l2 = float(w[1]), float(w[0])
            lambda1[e,a], lambda2[e,a] = l1, l2
            area_gain[e,a] = np.sqrt(max(l1*l2, 0.0))
            isotropy[e,a] = (l1 / (l2 + 1e-12)) if l2>0 else np.inf

    return {
        "lambda1": lambda1, "lambda2": lambda2,
        "isotropy": isotropy, "area_gain": area_gain,
        "deg_step_az": deg_step_az, "deg_step_el": deg_step_el
    }

def plot_isotropy_maps(iso_dict, az_list, el_list, prefix):
    import matplotlib.pyplot as plt
    import numpy as np
    A, E = np.meshgrid(az_list, el_list)
    cmn = dict(origin="lower", aspect="auto")

    plt.figure(figsize=(12,4))
    plt.subplot(1,3,1); plt.title("Isotropy ratio λ1/λ2")
    im = plt.imshow(iso_dict["isotropy"], **cmn,
                    extent=[az_list[0], az_list[-1], el_list[0], el_list[-1]])
    plt.colorbar(im); plt.xlabel("Az (deg)"); plt.ylabel("El (deg)")

    plt.subplot(1,3,2); plt.title("λ1 (major stretch)")
    im = plt.imshow(iso_dict["lambda1"], **cmn,
                    extent=[az_list[0], az_list[-1], el_list[0], el_list[-1]])
    plt.colorbar(im); plt.xlabel("Az (deg)"); plt.ylabel("El (deg)")

    plt.subplot(1,3,3); plt.title("Area gain √det(G)")
    im = plt.imshow(iso_dict["area_gain"], **cmn,
                    extent=[az_list[0], az_list[-1], el_list[0], el_list[-1]])
    plt.colorbar(im); plt.xlabel("Az (deg)"); plt.ylabel("El (deg)")

    plt.tight_layout()
    fn = f"{prefix}_jacobian_isotropy.png"
    plt.savefig(fn, dpi=150)
    print(f"[SAVE] {fn}")

def overlay_contrib_on_mds3d(mds_coords, pref_idx, contrib, out_path, title_suffix=""):
    """
    mds_coords : (N_eval,3) 3D MDS coordinates of MT responses (for the same eval grid)
    pref_idx   : (K,) index into eval grid of each MST unit's argmax stimulus
    contrib    : (K,) leave-one-out Δ (float)
    """
    import numpy as np, matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa

    K = len(pref_idx)
    c = np.asarray(contrib, float)
    m = np.isfinite(c); idx = np.asarray(pref_idx)[m]; c = c[m]

    # z-score Δ just for color scaling; size on |Δ|
    cz = (c - c.mean())/(c.std()+1e-9)
    sizes = 40 + 140*(np.abs(c)/ (np.percentile(np.abs(c), 95)+1e-9))

    fig = plt.figure(figsize=(10,7))
    ax = fig.add_subplot(111, projection="3d")
    # faint background
    ax.scatter(mds_coords[:,0], mds_coords[:,1], mds_coords[:,2], s=6, alpha=0.08, c="k")
    # overlay
    sc = ax.scatter(mds_coords[idx,0], mds_coords[idx,1], mds_coords[idx,2],
                    c=cz, s=sizes, cmap="coolwarm", edgecolor="k", linewidth=0.3)
    ax.scatter(0, 0, 0, c="k", s=140, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    cb = plt.colorbar(sc, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Δ (z-scored)")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2"); ax.set_zlabel("MDS3")
    ax.set_title(f"MST contributions on MT MDS {title_suffix}")
    plt.tight_layout(); plt.savefig(out_path, dpi=150); plt.close(fig)
    print(f"[SAVE] {out_path}")

# ---------- Wei metric from tuning curves on an az×el grid ----------

def _finite_diffs_grid(F, az_list, el_list, deg=True):
    """
    Central differences on an el-major, az-minor grid.
    F: [n_el, n_az, Nfeat] responses.
    Returns dF_daz, dF_del with same shape.
    """
    F = np.asarray(F, dtype=np.float64)
    n_el, n_az, N = F.shape
    az = np.asarray(az_list, dtype=np.float64)
    el = np.asarray(el_list, dtype=np.float64)

    # Convert spacings to radians (Wei metric is in coordinates' units)
    daz = np.diff(az).mean()
    delv = np.diff(el).mean()
    if deg:
        daz *= np.pi/180.0
        delv *= np.pi/180.0

    # wrap in azimuth, clamp in elevation
    dF_daz = np.zeros_like(F)
    dF_del = np.zeros_like(F)

    # central diff in az with wrap
    F_roll_p = np.roll(F, -1, axis=1)
    F_roll_m = np.roll(F,  1, axis=1)
    dF_daz = (F_roll_p - F_roll_m) / (2.0 * daz)

    # central diff in el without wrap; one-sided at edges
    dF_del[1:-1] = (F[2:] - F[:-2]) / (2.0 * delv)
    dF_del[0]    = (F[1]  - F[0])   / (1.0 * delv)
    dF_del[-1]   = (F[-1] - F[-2])  / (1.0 * delv)

    return dF_daz, dF_del


def wei_metric_from_responses(Z_eval, az_list, el_list, grid_order="C", deg=True):
    """
    Compute Wei metric g = J^T J from responses Z_eval on az×el grid.

    Z_eval: [N_eval, Nfeat] with el-major, az-minor flattening (your convention).
    Returns dict with g11, g22, g12, area_gain, isotropy, lam1, lam2 (all [n_el, n_az]).
    """
    n_az = len(az_list)
    n_el = len(el_list)
    Z = np.asarray(Z_eval, dtype=np.float64)

    # reshape to [n_el, n_az, Nfeat] in row-major ("C") = el-major, az-minor
    F = Z.reshape(n_el, n_az, -1, order=grid_order)

    dF_daz, dF_del = _finite_diffs_grid(F, az_list, el_list, deg=deg)  # [n_el, n_az, Nfeat]

    # g_ab = sum_i dF_i/da * dF_i/db
    g11 = np.sum(dF_daz * dF_daz, axis=2)     # [n_el, n_az]
    g22 = np.sum(dF_del * dF_del, axis=2)
    g12 = np.sum(dF_daz * dF_del, axis=2)

    # eigenvalues of 2x2 SPD at each grid cell
    tr = g11 + g22
    det = g11 * g22 - g12 * g12
    det = np.maximum(det, 0.0)  # numeric guard
    disc = np.sqrt(np.maximum(tr*tr - 4.0*det, 0.0))
    lam1 = 0.5 * (tr + disc)
    lam2 = 0.5 * (tr - disc)

    area_gain = np.sqrt(det)
    isotropy  = np.divide(lam2, lam1 + 1e-12)

    return dict(g11=g11, g22=g22, g12=g12,
                area_gain=area_gain, isotropy=isotropy,
                lam1=lam1, lam2=lam2)

def mds2d_of_mt(
    X_eval_flat,
    az_list,
    el_list,
    out_prefix="anis",
    random_state=0
):
    """
    2D MDS of MT population responses.

    Args
    ----
    X_eval_flat : [N, D]  flattened MT responses for the eval grid
    az_list, el_list : 1D arrays of eval azimuth/elevation (degrees)
    out_prefix : filename prefix for saved figures

    Saves:
      {out_prefix}_mds2d_az.png   (color by azimuth, origin at (0,0))
      {out_prefix}_mds2d_el.png   (color by elevation, origin at (0,0))

    Returns:
      coords2 : [N,2] MDS coordinates
    """
    from sklearn.metrics import pairwise_distances
    from sklearn.manifold import MDS
    import numpy as np
    import matplotlib.pyplot as plt

    # Pairwise dissimilarities (Euclidean in MT space)
    D = pairwise_distances(X_eval_flat, metric="euclidean")

    # 2D MDS
    mds = MDS(n_components=2, dissimilarity="precomputed", random_state=random_state)
    coords2 = mds.fit_transform(D)  # [N,2]

    # Labels in same flattened order as X_eval_flat (el-major, az-minor)
    A, E = np.meshgrid(az_list, el_list)
    az_flat = A.ravel(order="C")
    el_flat = E.ravel(order="C")

    # --- Plot 1: color by azimuth ---
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    p = ax.scatter(coords2[:, 0], coords2[:, 1], c=az_flat, cmap="hsv", s=25, alpha=0.95)
    # mark origin reference
    ax.scatter([0], [0], c="k", s=90, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    ax.axhline(0, lw=0.6, alpha=0.5); ax.axvline(0, lw=0.6, alpha=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2")
    ax.set_title("MDS(2D) of MT responses (color = azimuth)")
    cb = plt.colorbar(p, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Azimuth (deg)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_mds2d_az.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: color by elevation ---
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    p = ax.scatter(coords2[:, 0], coords2[:, 1], c=el_flat, cmap="coolwarm", s=25, alpha=0.95)
    ax.scatter([0], [0], c="k", s=90, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    ax.axhline(0, lw=0.6, alpha=0.5); ax.axvline(0, lw=0.6, alpha=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2")
    ax.set_title("MDS(2D) of MT responses (color = elevation)")
    cb = plt.colorbar(p, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Elevation (deg)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_mds2d_el.png", dpi=150)
    plt.close(fig)

    return coords2

# --- Fixed-elevation (ring) utilities for MT & MST(NMF) ----------------------
def build_ring_responses(get_vec_fn, az_list, el_fixed_deg):
    """
    Generic ring sampler.
    get_vec_fn: callable (az_deg, el_deg) -> 1D vector in that representational space
    az_list   : 1D array of azimuths (deg)
    el_fixed_deg: elevation (deg)
    Returns: X_ring [N_az, D]
    """
    import numpy as np
    X = [get_vec_fn(float(az), float(el_fixed_deg)) for az in az_list]
    X = np.stack(X, axis=0).astype(np.float64)
    return X

def rdm_from_matrix(X, metric="cosine"):
    """
    Pairwise dissimilarity (RDM) across conditions (rows of X).
    metric in {"cosine","euclidean"}.
    """
    import numpy as np
    from sklearn.metrics import pairwise_distances
    if metric == "correlation":
        N = X.shape[0]
        RDM = np.zeros((N, N), dtype=float)
        for i in range(N):
            for j in range(i, N):
                r, _ = pearsonr(X[i], X[j])
                d = 1.0 - r
                RDM[i, j] = RDM[j, i] = d
        return RDM
    if metric == "cosine":
        # cosine distance = 1 - cosine similarity
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        D = 1.0 - (Xn @ Xn.T)
    else:
        D = pairwise_distances(X, metric="euclidean")
    return D

def mds2d_from_rdm(RDM, random_state=0):
    """
    Metric MDS in 2D from a precomputed RDM. Returns coords [N,2].
    """
    from sklearn.manifold import MDS
    mds = MDS(n_components=2, dissimilarity="precomputed",
              random_state=random_state, n_init=4, max_iter=1000)
    X2 = mds.fit_transform(RDM)
    return X2

def plot_mds2_ring(coords2, az_list, out_path, title="MDS(2D) — fixed elevation"):
    """
    2D MDS plot for ring; shows points in az order and marks origin (0,0).
    """
    import matplotlib.pyplot as plt
    import numpy as np
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.plot(coords2[:,0], coords2[:,1], "-o", alpha=0.95, ms=4)
    # label sparsely to avoid clutter (every 30° if dense)
    step = max(1, len(az_list)//12)
    for i in range(0, len(az_list), step):
        ax.text(coords2[i,0], coords2[i,1], f"{az_list[i]:.0f}°", fontsize=8)
    # origin reference
    ax.scatter([0],[0], c="k", s=90, marker="*", edgecolor="w", linewidth=1.5, label="Origin (0,0)")
    ax.axhline(0, lw=0.6, alpha=0.5); ax.axvline(0, lw=0.6, alpha=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

# --- MT ring MDS2 ------------------------------------------------------------
def mds2d_ring_MT(get_mt_fn, az_list, el_fixed_deg, out_prefix="ring_MT", rdm_metric="cosine", random_state=0):
    """
    Build MT responses along azimuth ring at fixed elevation, compute RDM and 2D MDS, and save PNG.
    Returns (X_ring, RDM, coords2).
    """
    X_ring = build_ring_responses(get_mt_fn, az_list, el_fixed_deg)   # [N_az, D_MT]
    RDM = rdm_from_matrix(X_ring, metric=rdm_metric)
    coords2 = mds2d_from_rdm(RDM, random_state=random_state)
    plot_mds2_ring(coords2, az_list, f"{out_prefix}_mds2.png",
                   title=f"MT MDS(2D) — elev {el_fixed_deg}°")
    return X_ring, RDM, coords2

# --- MST (NMF) ring MDS2 -----------------------------------------------------
def mds2d_ring_MST_NMF(get_mt_fn, W, az_list, el_fixed_deg, out_prefix="ring_MST_NMF",
                       rdm_metric="cosine", random_state=0):
    """
    Project MT ring responses onto NMF codes (H via NNLS), then compute RDM and 2D MDS in H-space.
    Returns (H_ring, RDM, coords2).
    """
    import numpy as np
    from scipy.optimize import nnls

    # 1) MT ring
    X_ring = build_ring_responses(get_mt_fn, az_list, el_fixed_deg)   # [N_az, D_MT]

    # 2) Align W to MT dimensionality if needed (integer multiple collapse)
    K, Dw = W.shape
    Dx = X_ring.shape[1]
    if Dw != Dx:
        if Dw % Dx != 0:
            raise ValueError(f"W has D={Dw} but MT has D={Dx}; cannot align.")
        m = Dw // Dx
        W = W.reshape(K, m, Dx).sum(axis=1)

    # 3) Codes via NNLS per azimuth
    WT = W.T
    H = np.zeros((X_ring.shape[0], K), dtype=np.float64)
    for i in range(X_ring.shape[0]):
        H[i], _ = nnls(WT, X_ring[i])

    # (optional but recommended) normalize W/H column-scale ambiguity
    col_norms = np.linalg.norm(W, axis=1, keepdims=True) + 1e-12
    Wn = W / col_norms
    Hn = H * col_norms.squeeze(1)

    # 4) RDM + MDS2 in H-space
    RDM = rdm_from_matrix(Hn, metric=rdm_metric)
    coords2 = mds2d_from_rdm(RDM, random_state=random_state)

    # 5) Plot
    plot_mds2_ring(coords2, az_list, f"{out_prefix}_mds2.png",
                   title=f"MST(NMF) MDS(2D) — elev {el_fixed_deg}°")
    return Hn, RDM, coords2


def plot_mds2_coords(coords2, az_list, el_list, out_path="mds2_overlay.png", title="MDS(2D)"):
    """
    Convenience plotter if you already computed coords2 elsewhere.
    Always marks (0,0).
    """
    import numpy as np, matplotlib.pyplot as plt
    A, E = np.meshgrid(az_list, el_list)
    az_flat = A.ravel(order="C")

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    p = ax.scatter(coords2[:, 0], coords2[:, 1], c=az_flat, cmap="hsv", s=25, alpha=0.95)
    ax.scatter([0], [0], c="k", s=90, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    ax.axhline(0, lw=0.6, alpha=0.5); ax.axvline(0, lw=0.6, alpha=0.5)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2")
    ax.set_title(title)
    cb = plt.colorbar(p, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Azimuth (deg)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_wei_metric_maps(metric, az_list, el_list, prefix, title_suffix=""):
    def _imshow(ax, M, label, cmap="viridis"):
        daz = float(np.diff(az_list).mean())
        delv = float(np.diff(el_list).mean())
        extent = [az_list.min(), az_list.max()+daz, el_list.min(), el_list.max()+delv]
        im = ax.imshow(M, origin="lower", extent=extent, aspect="auto", cmap=cmap)
        cb = plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label(label)
        ax.set_xlabel("Azimuth (deg)")
        ax.set_ylabel("Elevation (deg)")
        ax.set_xlim(0, 360)

    fig, axs = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True)
    _imshow(axs[0,0], metric["g11"], "g11 (∂/∂az)^2")
    _imshow(axs[0,1], metric["g22"], "g22 (∂/∂el)^2")
    _imshow(axs[0,2], metric["g12"], "g12 (cross)")

    _imshow(axs[1,0], metric["area_gain"], "√det g (area gain)")
    _imshow(axs[1,1], metric["isotropy"],  "λ2 / λ1")
    _imshow(axs[1,2], np.log10(metric["lam1"]+1e-12), "log10 λ1")

    fig.suptitle(f"Wei metric maps {title_suffix}", y=1.02)
    out = f"{prefix}_wei_metric_maps.png"
    plt.savefig(out, dpi=150)
    plt.close(fig)
    print(f"[SAVE] {out}")

def mds3d_of_mst(
    Y_eval_flat,         # [N_eval, K]  (MST responses for the eval az×el grid)
    az_list, el_list,    # 1D arrays defining the grid (same order you used to build Y_eval_flat)
    out_prefix="mst",
    random_state=0,
    make_gif=True
):
    """
    3D MDS of MST responses (exact analog of mds3d_of_mt, but operating on Y).
    Produces two static plots colored by azimuth/elevation, and optionally a rotating GIF.

    Notes:
    - Assumes Y_eval_flat rows are ordered in el-major, az-minor (your current convention).
    - Works even if K << N_eval; MDS is run on pairwise distances between stimuli.
    """

    # Pairwise dissimilarities (Euclidean in MST space)
    D = pairwise_distances(Y_eval_flat, metric="euclidean")

    # 3D MDS
    mds = MDS(n_components=3, dissimilarity="precomputed", random_state=random_state)
    coords = mds.fit_transform(D)  # [N_eval, 3]

    # Flattened labels in the same row order as Y_eval_flat
    A, E = np.meshgrid(az_list, el_list)                 # shapes (n_el, n_az)
    az_flat = A.ravel(order="C")                         # [N_eval]
    el_flat = E.ravel(order="C")                         # [N_eval]
    n_el, n_az = len(el_list), len(az_list)

    # --- Plot 1: color by azimuth ---
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    p = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                   c=az_flat, s=40, cmap="hsv", alpha=0.95)
    ax.scatter(0, 0, 0, c="k", s=140, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    ax.set_title("MDS(3D) of MST responses (color = azimuth)")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2"); ax.set_zlabel("MDS3")
    cb = fig.colorbar(p, ax=ax, fraction=0.03, pad=0.08)
    cb.set_label("Azimuth (deg)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_mds3d_az.png", dpi=150)
    plt.close(fig)

    # --- Plot 2: color by elevation ---
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    p = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                   c=el_flat, s=40, cmap="coolwarm", alpha=0.95)
    ax.scatter(0, 0, 0, c="k", s=140, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
    ax.set_title("MDS(3D) of MST responses (color = elevation)")
    ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2"); ax.set_zlabel("MDS3")
    cb = fig.colorbar(p, ax=ax, fraction=0.03, pad=0.08)
    cb.set_label("Elevation (deg)")
    plt.tight_layout()
    plt.savefig(f"{out_prefix}_mds3d_el.png", dpi=150)
    plt.close(fig)

    # Optional: rotating GIF (same look as your MT version)
    if make_gif:
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        p = ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2],
                       c=az_flat, s=25, cmap="hsv", alpha=0.9)
        ax.scatter(0, 0, 0, c="k", s=140, marker="*", edgecolor="w", linewidth=1.5, label="Origin")
        cb = plt.colorbar(p, ax=ax, fraction=0.03, pad=0.08)
        cb.set_label("Azimuth (deg)")
        ax.set_title("MDS(3D) – MST (rotating)")
        ax.set_xlabel("MDS1"); ax.set_ylabel("MDS2"); ax.set_zlabel("MDS3")
        plt.tight_layout()
        try:
            #from anisotropy_utils import make_rotating_gif
            make_rotating_gif(fig, ax, f"{out_prefix}_mds3d_MST_az_rotate.gif",
                              elev=ax.elev, azim_start=0, azim_end=360,
                              n_frames=90, fps=15, dpi=140)
        finally:
            plt.close(fig)

    return coords  # [N_eval,3]

# ---------- one-shot wrapper you call from main ----------
def run_anisotropy_suite(
    flows_eval,            # [N_eval, H, W, 2] optic flows for an az×el grid
    mt_eval,               # [N_eval, H, W, C] MT responses for same grid
    az_list, el_list,      # 1D arrays (deg) ordering of flows_eval/mt_eval
    W_all=None,            # [K, D] (optional) stacked NMF bases
    X_eval_flat=None,      # [N_eval, D] flattened MT eval (if W_all is given)
    heading_vecs3=None,    # [N_eval, 3] unit vectors of headings, if W_all set
    out_prefix="anis"
):
    # pairwise metrics
    D_flow = pairwise_flow_distance(flows_eval, metric="euclidean")
    D_mt   = pairwise_mt_distance(mt_eval, metric="euclidean")

    # spherical ground truth (great-circle) matrix
    A, E = np.meshgrid(az_list, el_list)
    heads = np.stack([A.ravel(), E.ravel()], axis=1)
    v3 = headings_to_vectors(heads, 1.0)
    D_gc = great_circle_dist_deg(v3, v3)

    # isomap on MT
    X = mt_eval.reshape(len(mt_eval), -1)
    G, Z = isomap_geodesics(X, n_neighbors=8)

    # plots
    r = plot_geodesic_vs_gc(G, D_gc, path=f"{out_prefix}_geodesic_vs_gc.png")
    plot_isomap(Z, heads[:,0], heads[:,1], tag="az", path=f"{out_prefix}_isomap_az.png")
    plot_isomap(Z, heads[:,0], heads[:,1], tag="el", path=f"{out_prefix}_isomap_el.png")

    # local stretch heatmap
    stretch = local_geodesic_stretch(G, D_gc, az_list, el_list)
    plot_stretch_heatmap(stretch, az_list, el_list, path=f"{out_prefix}_local_stretch.png")
    # 3D MDS view of MT geometry (sizes reflect inverse local stretch)
    try:
        coords = mds3d_of_mt(
            X_eval_flat=X_eval_flat,
            az_list=az_list,
            el_list=el_list,
            stretch_map=stretch,                 # or None if you prefer uniform size
            out_prefix=f"{out_prefix}",
            random_state=0,
        )
    except Exception as e:
        print("[WARN] mds3d_of_mt failed:", e)

    try:
        overlay_mst_on_mds3d(
            mds_coords=coords,                # returned by mds3d_of_mt(...)
            az_list=az_list,
            el_list=el_list,
            W_all=W_all,
            X_eval_flat=X_eval_flat,
            heading_vecs3=heading_vecs3,
            out_prefix=f"{out_prefix}"
        )
    except Exception as e:
        print("[WARN] overlay_mst_on_mds3d failed:", e)
    # overlay MST preferences if bases given
    if W_all is not None and X_eval_flat is not None and heading_vecs3 is not None:
        pref, hti = mst_pref_and_hti(W_all, X_eval_flat, heading_vecs3)
        overlay_pref_on_stretch(pref, hti, az_list, el_list, stretch,
                                path=f"{out_prefix}_pref_overlay.png")
        return {"r_gc_geo": r, "stretch": stretch, "pref": pref, "hti": hti}
    return {"r_gc_geo": r, "stretch": stretch}
