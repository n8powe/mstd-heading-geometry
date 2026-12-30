#!/usr/bin/env python3
"""Two Figure 6 variants; change only similarity colors and outlined-block key."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-thick-20261124')
from pathlib import Path
import json,pickle
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle
from matplotlib.text import Text
import clarify_figure6_rdm_order_20261121 as original

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'figure2_larger_text_thicker_lines_20261124'
STEM='figure6_fullspace_rdms_pairwise_similarity_split_vmin05_no_mt_large_top_explicit_heading_order'

def main():
    OUT.mkdir(exist_ok=True);(OUT/'review').mkdir(exist_ok=True)
    revision=original.revision
    captured=[]
    old_save,old_out=revision.save,revision.OUT
    revision.save=lambda fig,stem:captured.append(fig)
    revision.OUT=OUT
    try:original.main()
    finally:revision.save,revision.OUT=old_save,old_out
    snapshot=pickle.dumps(captured[0])
    records=[]
    for no_outline in (False,True):
        fig=pickle.loads(snapshot);FigureCanvasAgg(fig)
        panels=[a for a in fig.axes if a.images and a.images[0].get_array().shape==(26,26)]
        source=[np.array(a.images[0].get_array(),copy=True) for a in panels]
        similarity=next(a for a in fig.axes if a.get_title()=='Pairwise RDM similarity')
        image=similarity.images[0]
        matrix=np.array(image.get_array(),copy=True)
        image.set_clim(0,1)
        bar=image.colorbar
        bar.update_normal(image)
        bar.set_ticks([0,.25,.5,.75,1.])
        bar.set_ticklabels(['0.00','0.25','0.50','0.75','1.00'])
        # Restrict typography changes to panel g and its own colorbar.
        for ax in (similarity,bar.ax):
            for text in ax.findobj(Text):
                text.set_fontsize(text.get_fontsize()*1.2)
            for name,axis in [('x',ax.xaxis),('y',ax.yaxis)]:
                ticks=axis.get_major_ticks()
                if ticks:ax.tick_params(axis=name,labelsize=ticks[0].label1.get_fontsize())
        # The panel letter lives at figure level in this cached layout.
        for text in fig.texts:
            if text.get_text().strip()=='g':
                text.set_fontsize(text.get_fontsize()*1.2)
        # Preserve the lower triangle while ensuring cell values stay readable.
        for text in similarity.texts:
            try:value=float(text.get_text())
            except ValueError:continue
            rgba=image.cmap(image.norm(value))
            luminance=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
            text.set_color('black' if luminance>.55 else 'white')
        removed=0
        if no_outline:
            for patch in list(panels[0].patches):
                if isinstance(patch,Rectangle) and np.allclose(patch.get_xy(),[8.5,8.5]) and np.isclose(patch.get_width(),8):
                    patch.remove();removed+=1
            zoom=next(a for a in fig.axes if a.images and a.images[0].get_array().shape==(8,8))
            zoom.remove()
            assert removed==2
        for ax,values in zip(panels,source):np.testing.assert_array_equal(values,ax.images[0].get_array())
        np.testing.assert_array_equal(matrix,image.get_array())
        name=STEM+'_similarity_vmin00'+('_no_outline_or_inset' if no_outline else '')
        revision.large.OUT=OUT;revision.large.STAGE=OUT/'review'
        revision.large.export(fig,name)
        records.append(dict(figure=name,similarity_color_limits=[0,1.],
                            panel_g_text_scale=1.2,
                            outlined_region_and_zoom=not no_outline,scientific_values_unchanged=True))
        if no_outline:
            caption=(OUT/'FIGURE6_ORDERING_CAPTION.txt').read_text()
            caption=caption.replace('The bottom-right key enlarges the outlined 0°-by-0° block of the optic-flow RDM in panel a, retaining its color scale and showing every azimuth label. ', '')
            (OUT/(name+'_ordering_caption.txt')).write_text(caption+'Panel g uses a display range of 0.00–1.00; similarity values are unchanged.\n')
        np.savez_compressed(OUT/'source_data'/f'{name}_RDMs.npz',
                            pairwise_similarity=matrix,**{f'RDM_{i}':a for i,a in enumerate(source)})
    (OUT/'figure6_similarity_vmin00_variants_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    print('SAVED both variants',OUT,flush=True)

if __name__=='__main__':main()
