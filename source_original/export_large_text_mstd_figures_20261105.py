#!/usr/bin/env python3
"""Re-layout the requested cached manuscript figures with doubled text sizes.

Existing generators are imported, their figures captured before export, and their
auxiliary writes redirected to a separate staging directory. No models are fitted.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mstd-large-text-mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Text
from matplotlib.legend import Legend
import numpy as np
import pandas as pd

import reworked_manuscript_figures as rw

ROOT = Path(__file__).resolve().parents[1]
PUB = rw.PUB
PREVIOUS = PUB / "reworked_manuscript_figures"
OUT = PREVIOUS / "larger_text_20261105"
STAGE = ROOT / "analysis/manuscript_large_text_20261105"
ORIGINAL_SAVE = Figure.savefig
STEMS = [
    "figure2_mstd_tuning_puzzle_two_elevation_centroid_joint_dense_none",
    "figure3_macaque_heading_histogram_fisher_and_joint_distribution_larger_fonts",
    "figure4_flow_mt_mst_geometry_overview_0_elevation",
    "figure7_fi_forward_backward_1d485_0_elevation",
    "gu2010_mstd_forward_bias_stats",
    "figure6_fullspace_rdms_pairwise_similarity_split_vmin05_no_mt_large_top",
    "figure5_tuning_space_models_with_uniform_l2_cosine_nozscore_rdm_colorbars_preferred_2d_scatter",
    "toy_model_nnmf_1d_and_2d_ellipsoid_compact_manifold_with_geometry_allocation",
    "toy_model_architecture_pyvista",
]


@contextmanager
def capture():
    """Capture live Matplotlib figures; redirect all generator CSV side effects."""
    figures = {}
    original_csv = pd.DataFrame.to_csv
    def save(fig, destination, *args, **kwargs):
        stem = Path(destination).stem
        figures[stem] = fig
    def csv(frame, destination=None, *args, **kwargs):
        if isinstance(destination, (str, Path)):
            destination = STAGE / Path(destination).name
        return original_csv(frame, destination, *args, **kwargs)
    Figure.savefig = save
    pd.DataFrame.to_csv = csv
    try:
        yield figures
    finally:
        Figure.savefig = ORIGINAL_SAVE
        pd.DataFrame.to_csv = original_csv


def cached_fi_figure():
    import figure7_fi_forward_backward_1d485 as fi
    curves = pd.read_csv(PREVIOUS / (STEMS[3] + "_curves.csv"))
    stats = pd.read_csv(PREVIOUS / (STEMS[3] + "_statistics.csv"))
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.45))
    fig.subplots_adjust(left=.075, right=.985, bottom=.19, top=.82, wspace=.34)
    for ax, (_, row), letter in zip(axes, stats.iterrows(), "abc"):
        d = curves[curves.population == row.population]
        fi.plot_curve_panel(ax, d.azimuth_deg.to_numpy(), d.normalized_FI.to_numpy(),
                            row.population, letter,
                            row.signflip_p_one_sided_forward_gt_backward,
                            ylabel="FI at 0 elevation" if letter == "a" else "")
    return fig


def cached_preference_figure():
    import gu2010_mstd_forward_bias_stats as gu
    stats = pd.read_csv(PUB / (STEMS[4] + "_population_stats.csv"))
    data = pd.read_csv(PUB / "gu2010_mstd_tuning_widths_converted.csv")
    populations = [data.preferred_azimuth_deg.to_numpy()]
    for key in ["MacaqueFlow", "NormUniformFlow"]:
        populations.append(rw.load_frames([key])[key].PD_az_plot_deg.to_numpy(float))
    # Preserve the original plotting implementation and the saved statistics.
    rows = iter(stats.to_dict("records"))
    old = gu.population_stats
    gu.population_stats = lambda *a, **k: next(rows)
    try:
        gu.plot_forward_bias(populations[0], pd.DataFrame(), STAGE/STEMS[4], 45,
                             model_populations=list(zip(stats.population.iloc[1:], populations[1:])),
                             panel_start="D")
    finally:
        gu.population_stats = old


def build(index):
    rw.setup_style()
    rw.OUT = STAGE
    with capture() as captured:
        if index == 0:
            rw.figure2_centroid_distance(centroid_scope="joint", sample="dense", fit_mode="none")
        elif index == 1:
            rw.figure3_larger_fonts()
        elif index == 2:
            rw.figure4b()
        elif index == 3:
            return cached_fi_figure()
        elif index == 4:
            cached_preference_figure()
        elif index == 5:
            import figure6_fullspace_rdms_with_geometry_allocation_20260919 as g
            g.OUT = STAGE
            g.make_split_top_rdm_similarity_figure()
        elif index == 6:
            import figure5_tuning_space_models_with_uniform_l2_20260919 as f
            f.OUT = STAGE
            f.make_figure(rdm_mode="cosine", preferred_panel="scatter")
        elif index == 7:
            import toy_model_compact_manifold_geometry_allocation as t
            import figure6_fullspace_rdms_with_geometry_allocation_20260919 as g
            t.OUT = STAGE
            g.OUT = PREVIOUS
            shutil.copyfile(PREVIOUS / "figure6_fine_optic_flow_centroid_distance_step5.npz",
                            STAGE / "figure6_fine_optic_flow_centroid_distance_step5.npz")
            t.main()
        elif index == 8:
            import toy_model_architecture_pyvista as t
            data = dict(np.load(PUB / (STEMS[8] + ".npz")))
            renders = [PUB / ".toy_model_architecture_pyvista_renders" / f"stage_{i}.png"
                       for i in range(1, 5)]
            t.compose_figure(data, renders, STAGE / STEMS[8])
    return captured[STEMS[index]]


def double_text(fig):
    """Double original point sizes, retaining Helvetica and lowercase lettering."""
    # Materialize ticks before resizing: otherwise newly created ticks retain the
    # generator's small default font rather than receiving the size multiplier.
    fig.canvas.draw()
    def tick_size(axis):
        ticks = axis.get_major_ticks()
        return ticks[0].label1.get_fontsize() if ticks else 12
    tick_sizes = {ax: (tick_size(ax.xaxis), tick_size(ax.yaxis))
                  for ax in fig.axes}
    original_size = fig.get_size_inches().copy()
    fig.set_size_inches(original_size * [1.75, 1.85], forward=True)
    for text in fig.findobj(Text):
        if text.get_text():
            text.set_fontsize(text.get_fontsize() * 2)
            text.set_fontfamily("Helvetica")
            text.set_fontweight("normal")
            if len(text.get_text()) == 1 and text.get_text().isupper():
                text.set_text(text.get_text().lower())
    for ax in fig.axes:
        ax.xaxis.labelpad *= 1.6
        ax.yaxis.labelpad *= 1.6
        ax.tick_params(which="major", width=2.0, length=7, pad=5)
        ax.tick_params(axis="x", labelsize=tick_sizes[ax][0] * 2)
        ax.tick_params(axis="y", labelsize=tick_sizes[ax][1] * 2)
        for spine in ax.spines.values():
            spine.set_linewidth(2)
    # Legend anchor boxes otherwise retain their old point-size spacings.
    for legend in fig.findobj(Legend):
        legend._fontsize *= 2
    return original_size


def layout(fig, index):
    """Local adjustments where doubled labels need additional clearance."""
    if index in (0, 2):
        for ax in fig.axes:
            for t in ax.texts:
                if len(t.get_text()) == 1 and t.get_text() in "abcdefghi":
                    t.set_position((-.16, 1.20))
                    t.set_ha("left")
    if index == 0:
        fig.axes[1].set_ylim(0, 1.45)
        legend = fig.axes[1].get_legend()
        if legend:
            legend.set_bbox_to_anchor((1.02, 1.02))
    if index == 1:
        for ax in fig.axes:
            if ax.get_title() == "Macaque heading distribution across azimuths":
                ax.set_title("Macaque heading distribution\nacross azimuths", fontsize=37.5, pad=28)
            if ax.get_title() == "Heading frequency and MSTd discriminability":
                ax.set_title("Heading frequency and\nMSTd discriminability", fontsize=37.5, pad=28)
                legend = ax.get_legend()
                if legend:
                    legend.remove()
                    ax.legend(frameon=False, loc="upper center", fontsize=26,
                              bbox_to_anchor=(.5, 1.0), ncol=1)
                ax.set_ylim(0, 1.55)
            if ax.get_ylabel() == "Within-curve normalized value":
                ax.set_ylabel("Normalized value")
    if index == 3:
        for ax in fig.axes:
            ax.set_ylim(0, 1.22)
    if index == 4:
        for ax in fig.axes:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi * 1.2)
    if index == 6:
        # The single FI legend is placed in the open upper-middle portion.
        for ax in fig.axes:
            legend = ax.get_legend()
            if legend:
                legend.remove()
                ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, .93),
                          fontsize=20, handlelength=1.1, labelspacing=.3)
    if index == 5:
        matrix_axes = [ax for ax in fig.axes if ax.get_title() in
                       ["Optic flow", "MSTd neurons", "Uniform-L2", "Uniform", "Macaque", "Noise"]]
        for t, ax in zip([t for t in fig.texts if t.get_text() in list("abcdef")], matrix_axes):
            box = ax.get_position()
            t.set_position((box.x0-.012, box.y1+(.065 if box.y1 > .6 else .035)))
    if index == 7:
        # Statistics occupy their own clear band above the broken-axis scatter.
        for ax in fig.axes:
            for t in ax.texts:
                if "MSTd:" in t.get_text() or "Macaque-statistics:" in t.get_text():
                    t.set_fontsize(17)
        for ax in fig.axes:
            legend = ax.get_legend()
            if legend:
                for text in legend.get_texts():
                    text.set_fontsize(18)
                if [t.get_text() for t in legend.get_texts()] == ["-45 deg", "0 deg", "45 deg"]:
                    legend.set_bbox_to_anchor((.46, .56), transform=ax.transAxes)
    if index == 8:
        # Image axes have different aspect ratios, so align headings in figure
        # coordinates rather than to the differently sized image bounding boxes.
        for ax in fig.axes[:5]:
            title = ax.get_title()
            ax.set_title("")
            box = ax.get_position()
            fig.text((box.x0 + box.x1)/2, .835, title, fontsize=30,
                     ha="center", va="bottom")
            for t in ax.texts:
                if t.get_text() in "abcde" and len(t.get_text()) == 1:
                    t.set_visible(False)
                    fig.text(box.x0-.022, .865, t.get_text(), fontsize=34,
                             ha="left", va="top")
    fig.canvas.draw()


def replace_density_with_scatter(fig):
    """An additional version: native vector-sum MSTd preferences, no KDE/binning."""
    axes = [ax for ax in fig.axes if ax.get_title() == "MSTd preferred-direction\ndensity"]
    if len(axes) != 1:
        raise ValueError("Expected one bottom-row MSTd density heatmap")
    ax = axes[0]
    # Remove only the colorbar belonging to this map, keeping its neighboring map.
    for collection in list(ax.collections):
        bar = getattr(collection, "colorbar", None)
        if bar is not None:
            bar.remove()
    ax.clear()
    frame = rw.load_frames(["RealMSTd"])["RealMSTd"]
    az = frame.PD_az_plot_deg.to_numpy(float) % 360
    el = frame.PD_el_plot_deg.to_numpy(float)
    keep = np.isfinite(az) & np.isfinite(el)
    ax.scatter(az[keep], el[keep], s=66, alpha=.65, color="#2C6DB2",
               linewidths=.4, edgecolors="white", rasterized=True)
    ax.set(xlim=(0,360), ylim=(-90,90), xticks=[0,90,180,270,360],
           yticks=[-90,-45,0,45,90], xlabel="Preferred azimuth (deg)",
           ylabel="Preferred elevation (deg)")
    ax.set_title("MSTd preferred\nheadings", fontsize=25, pad=10)
    ax.xaxis.label.set_size(23)
    ax.yaxis.label.set_size(23)
    ax.tick_params(labelsize=21, width=2, length=7)
    rw.style_axis(ax)
    ax.set_box_aspect(1)
    pd.DataFrame({"preferred_azimuth_deg":az[keep], "preferred_elevation_deg":el[keep]}).to_csv(
        STAGE/"mstd_preferred_heading_scatter_source.csv", index=False)
    return int(keep.sum())


def export(fig, stem):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    unpainted = set()
    for ax in fig.axes:
        if not ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                for t in axis.findobj(Text):
                    unpainted.add(id(t))
            continue
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks()+axis.get_minor_ticks():
                if not lo-1e-10 <= tick.get_loc() <= hi+1e-10:
                    unpainted.update((id(tick.label1), id(tick.label2)))
    texts = []
    for t in fig.findobj(Text):
        if id(t) not in unpainted and t.get_visible() and t.get_text().strip():
            box = t.get_window_extent(renderer)
            if box.width > 0 and box.height > 0:
                texts.append((t, box))
    collisions = []
    for i, (a, box_a) in enumerate(texts):
        for b, box_b in texts[i+1:]:
            dx = min(box_a.x1, box_b.x1)-max(box_a.x0, box_b.x0)
            dy = min(box_a.y1, box_b.y1)-max(box_a.y0, box_b.y0)
            if dx > 2 and dy > 2 and dx*dy > .12*min(box_a.width*box_a.height, box_b.width*box_b.height):
                collisions.append([a.get_text(), b.get_text()])
    (STAGE/(stem+"_text_overlap_review.json")).write_text(json.dumps(collisions, indent=2)+"\n")
    for ext in ("png", "pdf", "svg"):
        ORIGINAL_SAVE(fig, OUT / (stem + "." + ext), dpi=220 if ext == "png" else None,
                      bbox_inches="tight", pad_inches=.22)
    # A compact preview supports review without loading the full publication PNG.
    ORIGINAL_SAVE(fig, STAGE / (stem + "_preview.png"), dpi=55,
                  bbox_inches="tight", pad_inches=.12)
    print("EXPORTED", stem, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, nargs="*")
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    rw.setup_style()
    OUT.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index in args.only if args.only is not None else range(len(STEMS)):
        stem = STEMS[index]
        cache = STAGE / (stem + ".pickle")
        if cache.exists() and not args.rebuild:
            with cache.open("rb") as stream:
                fig = pickle.load(stream)
        else:
            print("BUILD", stem, flush=True)
            fig = build(index)
            with cache.open("wb") as stream:
                pickle.dump(fig, stream)
        FigureCanvasAgg(fig)
        original_size = double_text(fig)
        layout(fig, index)
        export(fig, stem)
        if index == 7:
            n = replace_density_with_scatter(fig)
            export(fig, stem + "_mstd_preferred_heading_scatter")
            print("Additional MSTd scatter: n =", n, flush=True)
        manifest.append(dict(figure=stem, original_size_inches=original_size.tolist(),
                             exported_size_inches=fig.get_size_inches().tolist(),
                             text_scale=2, font="Helvetica", panel_labels="lowercase"))
        plt.close(fig)
    (STAGE / "export_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (STAGE / "README.md").write_text(
        "# Larger-text manuscript figures, 2026-11-05\n\n"
        "Nine requested figures, plus a second compact-toy figure with the bottom-row "
        "MSTd density heatmap (letter l in the existing lowercase figure) replaced by "
        "the 255-neuron 2D preferred-heading scatter. The 2D ellipsoid row i is retained.\n\n"
        "Each original text point size is doubled, with local adjustments to fit titles, "
        "legends and annotations. Canvas widths grow 1.75-fold and heights 1.85-fold "
        "to accommodate the text. Helvetica, normal-weight titles, lowercase labels, "
        "and the existing axis-spine conventions are retained. Vector PDF/SVG and "
        "220-dpi PNG exports are in `"+str(OUT)+"`. That folder contains figures only.\n\n"
        "Original generators and cached data are reused. No training, bootstrap, "
        "permutation test, smoothing specification, response normalization or model "
        "selection is changed. FI and preference-test statistics are read from their "
        "existing CSV files. Auxiliary numerical exports, cached Matplotlib objects, "
        "previews, and text-overlap reviews are stored here instead of overwriting "
        "original manuscript outputs. The added scatter uses the existing pole-" 
        "compensated vector-sum preferences from `rw.load_frames(['RealMSTd'])`.\n")


if __name__ == "__main__":
    main()
