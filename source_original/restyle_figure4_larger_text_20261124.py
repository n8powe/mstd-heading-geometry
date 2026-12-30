#!/usr/bin/env python3
"""Enlarge Figure 4 typography while retaining the saved model results."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-thick-20261124')
from pathlib import Path
import json,shutil
import numpy as np
from matplotlib.text import Text,Annotation
from matplotlib.legend import Legend
from matplotlib.transforms import ScaledTranslation
import export_manuscript_updates_20261121 as previous

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figure2_larger_text_thicker_lines_20261124'
STEM='figure4_flow_mt_mst_geometry_overview_0_elevation'

def main():
    OUT.mkdir(exist_ok=True);(OUT/'review').mkdir(exist_ok=True)
    fig=previous.load(2)
    axes=list(fig.axes)
    lines=[(l,np.array(l.get_xdata(),copy=True),np.array(l.get_ydata(),copy=True)) for ax in axes for l in ax.lines]
    images=[(im,np.array(im.get_array(),copy=True)) for ax in axes for im in ax.images]
    moved={}
    for text in fig.findobj(Text):
        text.set_fontsize(text.get_fontsize()*1.5)
        text.set_fontfamily('Helvetica');text.set_fontweight('normal')
        label=text.get_text().strip()
        shift=10 if label in ('g','h','i') else -10 if label=='f' else 0
        if shift:
            text.set_transform(text.get_transform()+ScaledTranslation(0,shift/72,fig.dpi_scale_trans))
            moved[label]=shift
        if label=='decomposition':
            x,y=text.get_position()
            text.set_position((x+.012,y))
    for ax in axes:
        for name,axis in [('x',ax.xaxis),('y',ax.yaxis)]:
            ticks=axis.get_major_ticks()
            if ticks:ax.tick_params(axis=name,labelsize=ticks[0].label1.get_fontsize())
        for line in ax.lines:line.set_linewidth(line.get_linewidth()*2.5)
        for annotation in ax.findobj(Annotation):
            if annotation.arrow_patch is not None:
                annotation.arrow_patch.set_linewidth(annotation.arrow_patch.get_linewidth()*2)
    for legend in fig.findobj(Legend):
        legend._fontsize*=1.5
        for line in legend.get_lines():line.set_linewidth(line.get_linewidth()*2.5)
    fig.set_size_inches(27,30,forward=True)
    # Enlarge scatter points without changing the underlying tuning measurements.
    for collection in axes[2].collections:
        sizes=collection.get_sizes() if hasattr(collection,'get_sizes') else np.array([])
        if sizes.size:
            collection.set_sizes(sizes*2)
    for ax in axes:
        if 'Fisher metric' in ax.get_title():
            position=ax.get_position()
            ax.set_position([position.x0,.055,position.width,.155])
            title=ax.get_title().replace(' Fisher metric','\nFisher metric')
            ax.set_title(title,fontsize=45,pad=18)
    # Panel a spans the diagram; align its label to the narrower panel b below.
    fig.canvas.draw()
    labels={text.get_text():text for text in fig.findobj(Text)
            if text.get_text() in ('a','b')}
    a,b=labels['a'],labels['b']
    a_display=a.get_transform().transform(a.get_position())
    b_display=b.get_transform().transform(b.get_position())
    a.set_position(a.get_transform().inverted().transform([b_display[0],a_display[1]]))
    for line,x,y in lines:
        np.testing.assert_array_equal(x,line.get_xdata());np.testing.assert_array_equal(y,line.get_ydata())
    for im,arr in images:np.testing.assert_array_equal(arr,im.get_array())
    previous.large.OUT=OUT;previous.large.STAGE=OUT/'review'
    previous.large.export(fig,STEM)
    (OUT/(STEM+'_style_manifest.json')).write_text(json.dumps(dict(
        text_scale=1.5,panel_label_offsets_points=moved,font='Helvetica',
        plotted_linewidth_scale=2.5,diagram_arrow_linewidth_scale=2,
        decomposition_shift_right_axes_fraction=.012,
        tuning_width_scatter_area_scale=2,panel_a_horizontally_aligned_with_b=True,
        canvas_inches=[27,30],scientific_arrays_unchanged=True,
        verified_lines=len(lines),verified_RDM_arrays=len(images),
        source='manuscript_figure_updates_20261121/figures/'+STEM),indent=2)+'\n')
    dest=OUT/'source_data';dest.mkdir(exist_ok=True)
    for f in (ROOT/'manuscript_figure_updates_20261121/source_data').glob(STEM+'*'):
        shutil.copy2(f,dest/f.name)
    print('SAVED',OUT,flush=True)

if __name__=='__main__':main()
