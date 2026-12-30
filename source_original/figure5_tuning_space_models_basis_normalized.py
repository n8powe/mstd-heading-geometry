#!/usr/bin/env python3
"""Figure 5 variant rebuilt after L2-normalizing NMF basis/readout vectors."""
from __future__ import annotations

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
PUB = ROOT / "final_figures_common_run_20260818" / "publication_quality_recent"
OUT = PUB / "reworked_manuscript_figures"
WEIGHTS = ROOT / "weights"

sys.path.insert(0, str(SCRIPT_DIR))
import figure5_tuning_space_models_with_uniform_l2_20260919 as fig5  # noqa: E402
import reworked_manuscript_figures as rw  # noqa: E402
from combined_pd_widths_publication import preferred_directions_poledup  # noqa: E402
from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix  # noqa: E402
from mstd_model_actual_w_receptive_fields_publication import (  # noqa: E402
    build_mt_grid,
    import_pipeline,
    safe_project,
)
from stimulus_space_2d_flow_mt_model_real_mstd import (  # noqa: E402
    build_activity_matrix_for_stim,
    load_model_csv,
    model_stim_grid_from_csv,
)
from widths_only_from_csv_preferredel_or_fixedel_with_inputG import fwhm_beyeler_style  # noqa: E402


MODEL_SPECS = [
    ("Macaque", "MacaqueFlow", "macaque_W_all_nmf_runs.npy", "l2_global", "#D95F02", "norm_activity_macaque.csv"),
    ("Uniform-L2", "NormUniformFlow", "flow_W_all_nmf_runs.npy", "l2_global", "#1B9E77", "norm_activity_flow.csv"),
    ("Uniform", "UnnormUniformFlow", "real_W_all_nmf_runs.npy", "none", "#7570B3", "unnorm_activity_flow.csv"),
    ("Noise", "NoiseFlow", "noise_W_all_nmf_runs.npy", "l2_global", "#555555", "norm_activity_noise.csv"),
]


def normalize_rows(W: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    W = np.asarray(W, float)
    norms = np.linalg.norm(W, axis=1)
    return W / np.maximum(norms[:, None], 1e-12), norms


def model_response_from_basis(pipe, az_vals: np.ndarray, el_vals: np.ndarray, w_file: str, mt_norm: str) -> tuple[np.ndarray, np.ndarray]:
    mt_model = pipe.BeyelerMTModel(num_dirs=8, speeds=[2, 4, 8, 16, 32], norm_mode=mt_norm)
    X_mt, _headings = build_mt_grid(pipe, mt_model, az_vals, el_vals)
    W = np.load(WEIGHTS / w_file, allow_pickle=False)
    W_norm, row_norms = normalize_rows(W)
    return safe_project(X_mt, W_norm), row_norms


def cached_csv_response(csv_name: str) -> np.ndarray:
    path = SCRIPT_DIR / csv_name
    stim_az, stim_el, _az_vals, _el_vals = model_stim_grid_from_csv(path)
    return build_activity_matrix_for_stim(load_model_csv(path), stim_az, stim_el)[0]


def fisher_dict_from_response(X: np.ndarray, az_vals: np.ndarray, el_vals: np.ndarray) -> dict[str, np.ndarray]:
    maps = fisher_maps_from_matrix(
        X,
        az_vals,
        el_vals,
        noise_model="const",
        fano=1.0,
        rate_floor_abs=1e-9,
        rate_floor_frac=0.02,
        rectify_for_fi=False,
        tuning_smooth_sigma_deg=7.5,
    )
    return {"az_vals": az_vals, "el_vals": el_vals, "X": X, **maps, "tuning_smooth_sigma_deg": np.array(7.5)}


def rdm_at_elevation(X: np.ndarray, az_vals: np.ndarray, el_vals: np.ndarray, elevation: float) -> dict[str, np.ndarray]:
    cube = np.asarray(X, float).reshape(len(el_vals), len(az_vals), -1)
    mat = cube[int(np.argmin(np.abs(el_vals - elevation)))]
    return {
        "azimuths": az_vals,
        "elevation": float(elevation),
        "X": mat,
        "RDM": squareform(pdist(mat, metric="cosine")),
    }


def stimulus_grid(az_vals: np.ndarray, el_vals: np.ndarray) -> np.ndarray:
    return np.asarray([(float(az), float(el)) for el in el_vals for az in az_vals], float)


def tuning_frame_from_response(
    X: np.ndarray,
    az_vals: np.ndarray,
    el_vals: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Compute preferred directions and 0-elevation FWHM widths from rebuilt responses."""
    stim = stimulus_grid(az_vals, el_vals)
    pd_az, pd_el = preferred_directions_poledup(stim, X, baseline_subtract="none")
    widths = fwhm_beyeler_style(
        stim,
        X,
        width_method="fixed_el",
        fixed_elevation=0.0,
        fine_deg=0.5,
        rectify=True,
        use_baseline=True,
        baseline_mode="p10",
        baseline_pct=10.0,
        min_dynamic_range=1e-3,
    )
    n_units = X.shape[1]
    return pd.DataFrame(
        {
            "model": model_name,
            "NeuronID": np.arange(n_units, dtype=int),
            "PD_az_deg": pd_az % 360.0,
            "PD_el_deg": pd_el,
            "PD_az_plot_deg": pd_az % 360.0,
            "PD_el_plot_deg": pd_el,
            "FWHM_width_deg": widths,
            "width_method": "fixed_0_elevation_recomputed_from_basis_normalized_response",
            "preferred_direction_method": "pole_duplicated_vector_sum_recomputed_from_basis_normalized_response",
        }
    )


def make_figure(*, preferred_panel: str = "scatter") -> Path:
    rw.setup_style()
    az_vals = np.arange(0.0, 360.0, 15.0)
    el_vals = np.asarray([-90, -45, 0, 45, 90], float)
    pipe = import_pipeline()

    fig, axes = plt.subplots(5, 4, figsize=(15.9, 17.5))
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.055, top=0.965, wspace=0.42, hspace=0.58)

    summary_rows = []
    assignment_rows = []
    tuning_rows = []
    source_arrays = {}
    for col, (name, key, w_file, mt_norm, color, csv_name) in enumerate(MODEL_SPECS):
        X, row_norms = model_response_from_basis(pipe, az_vals, el_vals, w_file, mt_norm)
        fisher = fisher_dict_from_response(X, az_vals, el_vals)
        rdm0 = rdm_at_elevation(X, az_vals, el_vals, 0)
        rdm45 = rdm_at_elevation(X, az_vals, el_vals, 45)
        frame = tuning_frame_from_response(X, az_vals, el_vals, name)
        width_frame, assignments = fig5.width_frame_with_argmax_el0(
            frame,
            fisher,
            name,
            use_spline=True,
        )
        tuning_rows.append(width_frame.assign(key=key, source_weight_file=w_file))
        summary = fig5.plot_model_column(
            fig,
            list(axes[:, col]),
            frame,
            width_frame,
            fisher,
            rdm0,
            rdm45,
            name,
            color,
            show_ylabels=(col == 0),
            show_fi_legend=(col == 0),
            rdm_metric_label="Cosine distance",
            preferred_panel=preferred_panel,
        )
        cached = cached_csv_response(csv_name)
        summary_rows.append({
            "model": name,
            "key": key,
            "source_weight_file": w_file,
            "mt_norm_mode": mt_norm,
            "basis_row_norm_min_before_normalization": float(np.nanmin(row_norms)),
            "basis_row_norm_max_before_normalization": float(np.nanmax(row_norms)),
            "basis_row_norm_median_before_normalization": float(np.nanmedian(row_norms)),
            "correlation_with_cached_csv_before_basis_normalization_not_applicable": np.nan,
            "rebuilt_normalized_basis_vs_cached_csv_corr": float(np.corrcoef(X.ravel(), cached.ravel())[0, 1]),
            "rebuilt_normalized_basis_vs_cached_csv_median_abs_diff": float(np.nanmedian(np.abs(X - cached))),
            **summary,
        })
        assignment_rows.append(assignments)
        source_arrays[f"{key}_X_basis_normalized"] = X.astype(np.float32)
        source_arrays[f"{key}_basis_row_norms_before_normalization"] = row_norms.astype(np.float32)

    for label, ax in zip("ABCDEFGHIJKLMNOPQRST", axes.ravel(order="C")):
        ax.text(-0.16, 1.13, label, transform=ax.transAxes, fontsize=17,
                fontweight="bold", va="top", ha="left")

    suffix = "_preferred_2d_scatter" if preferred_panel == "scatter" else ""
    stem = f"figure5_tuning_space_models_basis_normalized_cosine_rdm_width_argmax_el0_spline{suffix}"
    base = fig5.save(fig, stem)
    pd.DataFrame(summary_rows).to_csv(base.with_name(base.name + "_summary.csv"), index=False)
    pd.concat(assignment_rows, ignore_index=True).to_csv(
        base.with_name(base.name + "_width_argmax_assignments.csv"),
        index=False,
    )
    pd.concat(tuning_rows, ignore_index=True).to_csv(
        base.with_name(base.name + "_recomputed_tuning_frame.csv"),
        index=False,
    )
    np.savez_compressed(
        base.with_name(base.name + "_source_data.npz"),
        az_vals=az_vals,
        el_vals=el_vals,
        **source_arrays,
    )
    print(f"[saved] {base.with_suffix('.png')}")
    return base


if __name__ == "__main__":
    make_figure(preferred_panel="scatter")
