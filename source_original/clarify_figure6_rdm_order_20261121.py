#!/usr/bin/env python3
"""Clarify the two nested heading indices without changing RDM values."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-revision-20261121')
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import export_manuscript_updates_20261121 as revision

def main():
    fig=revision.load(5)
    panels=[a for a in fig.axes if a.images and a.images[0].get_array().shape==(26,26)]
    original=[np.asarray(a.images[0].get_array()).copy() for a in panels]
    blocks=[(0,1,'−90°\npole','#a4adb3'),(1,8,'−45° elevation','#73a9cd'),
            (9,8,'0° elevation','#e0a866'),(17,8,'+45° elevation','#af98c7'),
            (25,1,'+90°\npole','#a4adb3')]
    for a in panels:
        for edge in [.5,8.5,16.5,24.5]:
            a.axvline(edge,color='white',lw=1.1,alpha=.85)
            a.axhline(edge,color='white',lw=1.1,alpha=.85)
        for start,width,label,color in blocks:
            a.add_patch(Rectangle(((start)/26,-.026),width/26,.018,
                                 transform=a.transAxes,clip_on=False,fc=color,ec='none'))
            a.add_patch(Rectangle((-.026,start/26),.018,width/26,
                                 transform=a.transAxes,clip_on=False,fc=color,ec='none'))
        a.set_xlabel('Elevation groups (deg)',fontsize=24,labelpad=13)
        if a.get_ylabel():a.set_ylabel('Elevation groups (deg)',fontsize=24,labelpad=12)
        ticks=a.yaxis.get_major_ticks()
        if ticks:a.tick_params(axis='x',labelsize=ticks[0].label1.get_fontsize())
        a.tick_params(pad=7)
    # A single matching outlined block ties the detailed example to the full RDM.
    panels[0].add_patch(Rectangle((8.5,8.5),8,8,fill=False,ec='white',lw=3.5))
    panels[0].add_patch(Rectangle((8.5,8.5),8,8,fill=False,ec='#252525',lw=1.3,ls='--'))
    key=fig.add_axes([.045,-.18,.58,.18]);key.axis('off');key.set(xlim=(-.8,26.8),ylim=(-2.0,2.5))
    for start,width,label,color in blocks:
        key.add_patch(Rectangle((start,0),width,1,fc=color,ec='white',lw=1.2))
        key.text(start+width/2,1.45,label,ha='center',va='bottom',fontsize=19)
        if width==8:
            for j,az in enumerate(range(0,360,45)):
                key.text(start+j+.5,.5,str(az),ha='center',va='center',fontsize=16)
                if j:key.plot([start+j]*2,[0,1],color='white',lw=1)
    key.text(13,-.62,'Azimuth (deg): 0 → 45 → 90 → … → 315, repeated within each ring',ha='center',fontsize=21)
    key.text(13,-1.4,'Diagonal blocks: same elevation.  Off-diagonal blocks: different elevations.',ha='center',fontsize=22)
    zoom=fig.add_axes([.755,-.18,.18,.27])
    data=original[0][9:17,9:17]
    image=panels[0].images[0]
    zoom.imshow(data,origin='lower',cmap=image.get_cmap(),norm=image.norm,interpolation='nearest')
    zoom.set(xticks=range(8),yticks=range(8),xticklabels=range(0,360,45),yticklabels=range(0,360,45),
             xlabel='Column azimuth (deg)',ylabel='Row azimuth (deg)')
    zoom.set_title('Outlined block in a: 0° × 0° elevation',fontsize=23,pad=15)
    zoom.tick_params(labelsize=18,length=5,width=1.5)
    zoom.tick_params(axis='x',labelrotation=45)
    zoom.xaxis.label.set_size(21);zoom.yaxis.label.set_size(21)
    for side in ['top','right']:zoom.spines[side].set_visible(False)
    for a,b in zip(panels,original):np.testing.assert_array_equal(a.images[0].get_array(),b)
    stem=revision.large.STEMS[5]+'_explicit_heading_order'
    revision.save(fig,stem)
    (revision.OUT/'FIGURE6_ORDERING_CAPTION.txt').write_text(
        'RDM ordering key: On both axes, elevation defines the outer grouping; '
        'azimuth varies within each nonpolar elevation group. The order is one '
        'south pole, eight azimuths (0°,45°,…,315°) at −45°, then at 0°, then at '
        '+45°, followed by one north pole. Colored strips mark these groups; '
        'white separators identify their boundaries. These are index groups, '
        'not concentric rings drawn in the matrix. Diagonal blocks compare '
        'headings at the same elevation, while off-diagonal blocks compare '
        'different elevations. The bottom-right key enlarges the outlined '
        '0°-by-0° block of the optic-flow RDM in panel a, retaining its color '
        'scale and showing every azimuth label. All RDM values are unchanged.\n')

if __name__=='__main__':main()
