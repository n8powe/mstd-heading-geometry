"""Presentation-only larger-text exports from saved manuscript figures.

Retains every scientific array and model/dataset selection. The figure width
is retained; panel area and spacing are adjusted to accommodate 50% larger type.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-mt16-paper')
import argparse,hashlib,json,pickle,re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.legend import Legend
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_agg import FigureCanvasAgg

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'paper_figures_MT16_three_models_20261201'
OUT=ROOT/'paper_figures_MT16_three_models_large_text_20261201'
SCALE=1.5


def arrays(fig):
    values=[]
    for ax in fig.axes:
        for im in ax.images:
            a=np.ma.asarray(im.get_array());values.append(('image',a.shape,hashlib.sha256(a.data.tobytes()).hexdigest(),hashlib.sha256(np.ma.getmaskarray(a).tobytes()).hexdigest()))
        for line in ax.lines:
            components=list(zip(['line_x','line_y','line_z'],line.get_data_3d())) if hasattr(line,'get_data_3d') else [('line_x',line.get_xdata()),('line_y',line.get_ydata())]
            for name,a in components:
                a=np.asarray(a)
                values.append((name,a.shape,hashlib.sha256(a.tobytes()).hexdigest()))
        for c in ax.collections:
            if hasattr(c,'_offsets3d'):
                a=np.asarray(c._offsets3d);values.append(('offsets3d',a.shape,hashlib.sha256(a.tobytes()).hexdigest()))
            elif hasattr(c,'get_offsets'):
                a=np.asarray(c.get_offsets());values.append(('offsets',a.shape,hashlib.sha256(a.tobytes()).hexdigest()))
    return values


def enlarge(fig,scale=SCALE):
    FigureCanvasAgg(fig);fig.canvas.draw()
    ticks={ax:{name:(axis.get_major_ticks()[0].label1.get_fontsize() if axis.get_major_ticks() else 12.) for name,axis in [('x',ax.xaxis),('y',ax.yaxis)]} for ax in fig.axes}
    for text in fig.findobj(Text):
        if text.get_text():
            text.set_text(text.get_text().replace('fore-aft','forward/backward').replace('fore–aft','forward/backward'))
            text.set_fontsize(text.get_fontsize()*scale);text.set_fontfamily('Helvetica');text.set_fontweight('normal')
    for ax in fig.axes:
        for name,size in ticks[ax].items():ax.tick_params(axis=name,labelsize=size*scale)
        if hasattr(ax,'zaxis'):
            for t in ax.zaxis.get_ticklabels():t.set_fontsize(t.get_fontsize()*scale)
        ax.title.set_position((.5,1.0));ax.set_title(ax.get_title(),fontsize=ax.title.get_fontsize(),pad=max(20,ax.title.get_fontsize()*.55))
        ax.xaxis.labelpad=max(ax.xaxis.labelpad,12);ax.yaxis.labelpad=max(ax.yaxis.labelpad,12)
        if ax.axison and not ax.images and ax.name!='3d' and not ax.get_label().startswith('<colorbar>'):
            ax.spines[['top','right']].set_visible(False)
    for legend in fig.findobj(Legend):legend._fontsize*=scale


def move(ax,position):
    ax.set_axes_locator(None);ax.set_position(position)


def figure6_layout(fig):
    rdms=[ax for ax in fig.axes if ax.images and ax.images[0].get_array().shape==(26,26)]
    ratio=fig.get_figwidth()/fig.get_figheight()
    positions=[[.075,.65,.24,.24*ratio],[.43,.65,.24,.24*ratio],
               [.075,.265,.155,.155*ratio],[.34,.265,.155,.155*ratio],[.605,.265,.155,.155*ratio]]
    for i,(ax,pos) in enumerate(zip(rdms,positions)):
        move(ax,pos)
        ax.title.set_fontsize(48 if i<2 else 43.5)
        ax.set_title(ax.get_title(),fontsize=ax.title.get_fontsize(),pad=28)
        strips=[p for p in ax.patches if isinstance(p,Rectangle) and p.get_transform()!=ax.transData and p.get_width()<=1.01]
        wide=any(p.get_x()<0 and p.get_width()>.03 for p in strips)
        if wide:
            for p in strips:
                if p.get_y()<0:p.set_y(-.172);p.set_height(.14)
                elif p.get_x()<0:p.set_x(-.172);p.set_width(.14)
            for t in ax.texts:
                if '°' in t.get_text() and len(t.get_text())<7:
                    x,y=t.get_position()
                    if y<0:t.set_position((x,-.102))
                    elif x<0:t.set_position((-.102,y))
            ax.xaxis.set_label_coords(.5,-.245);ax.yaxis.set_label_coords(-.28,.5)
        for t in ax.texts:
            if len(t.get_text())==1 and t.get_text().isalpha():t.set_position((-.14,1.14));t.set_va('bottom')
        if ax.images[0].colorbar:
            p=ax.get_position();move(ax.images[0].colorbar.ax,[p.x1+.012,p.y0+p.height*.16,.009,p.height*.68])
    corr=next(ax for ax in fig.axes if ax.get_title()=='Pairwise RDM similarity')
    move(corr,[.90,.50,.24,.24*ratio]);corr.set_title(corr.get_title(),fontsize=corr.title.get_fontsize(),pad=34)
    p=corr.get_position();move(corr.images[0].colorbar.ax,[p.x1+.022,p.y0,.012,p.height])
    for t in corr.texts:
        if t.get_text()=='f':t.set_position((-.14,1.14))
    for ax in fig.axes:
        if ax.images and ax.images[0].get_array().shape==(8,8):move(ax,[.91,.075,.15,.15*ratio])
        elif not ax.images and len(ax.patches)==5:
            move(ax,[.09,.055,.61,.125])
        elif ax.images and ax.images[0].get_array().shape in [(1,26,4),(1,26,3)]:
            move(ax,[.09,.065,.61,.05])


def model_columns_layout(fig):
    plots=[a for a in fig.axes if not a.get_label().startswith('<colorbar>')]
    # Existing row-major five-row/three-model layout, plus three colorbars.
    if len(plots)!=15:return
    fig.set_size_inches(30,51)
    width=.225;xs=[.085,.415,.745];ys=[.82,.63,.44,.205,-.02];height=.10
    ratio=fig.get_figwidth()/fig.get_figheight()
    for row in range(5):
        for col in range(3):
            ax=plots[row*3+col];h=width*ratio if row>=3 else height
            move(ax,[xs[col],ys[row],width,h])
            for t in ax.texts:
                if len(t.get_text())==1 and t.get_text().isalpha():t.set_position((-.20,1.24 if row<3 else 1.12))
            ax.set_title(ax.get_title(),fontsize=ax.title.get_fontsize(),pad=27)
    for col in range(3):
        last=plots[12+col]
        if last.images and last.images[0].colorbar:
            move(last.images[0].colorbar.ax,[xs[col]+width+.013,.075,.009,.26])
    for ax in plots:
        legend=ax.get_legend()
        if legend:
            handles,labels=ax.get_legend_handles_labels();size=legend.get_texts()[0].get_fontsize()
            legend.remove();fig.legend(handles,labels,loc='center',bbox_to_anchor=(.55,.385),ncol=3,frameon=False,fontsize=size)


def basic_grid(fig,stem):
    if stem.startswith('figure6_'):return figure6_layout(fig)
    if stem.startswith('figure5_') and 'tuning_space' in stem:return model_columns_layout(fig)
    if stem.startswith('figC_fov_predictions'):
        fig.set_size_inches(19,14)
        for ax,pos in zip(fig.axes,[[.08,.59,.49,.30],[.73,.62,.24,.25],[.12,.16,.34,.25],[.66,.16,.34,.25]]):move(ax,pos)
        if fig._suptitle:fig._suptitle.set_y(1.05)
        for text in fig.texts:
            if 'Shape-only predictions' in text.get_text():text.set_position((.52,-.045))
    if stem=='toy_model_combined_with_efficient_code_rows_20260919_1d_rows_1_9_6_4':
        fig.set_size_inches(18,16)
        groups=[[0,1,3,4,5],[7,8,9,10,11],[13,14,15,16,17],[19,20,21,22,23]]
        xs=[.13,.32,.54,.76,.96];widths=[.12,.15,.15,.15,.14]
        for row,group in enumerate(groups):
            for col,index in enumerate(group):
                ax=fig.axes[index];move(ax,[xs[col],.76-.25*row,widths[col],.145])
                if col and not ax.images:ax.set_xticks([0,180,360])
                if ax.images and ax.images[0].colorbar:
                    p=ax.get_position();move(ax.images[0].colorbar.ax,[p.x1+.012,p.y0,.007,p.height])
        move(fig.axes[2],fig.axes[1].get_position().bounds)
        fig.axes[1].set_title('Preferred\ndirection\n(vector sum)',fontsize=fig.axes[1].title.get_fontsize(),pad=24)
        fig.axes[4].set_title('Fisher\ninformation',fontsize=fig.axes[4].title.get_fontsize(),pad=24)
        for legend in fig.legends:legend.set_bbox_to_anchor((.54,1.08),transform=fig.transFigure)
    if stem=='toy_model_architecture_pyvista':
        headers={'Latent Angle':'Latent\nangle','Transformed input':'Transformed\ninput',
                 'Orthonormal embedding':'Orthonormal\nembedding','NNMF decomposition':'NNMF\ndecomposition','Population tuning':'Population\ntuning'}
        for text in fig.texts:
            value=text.get_text();x,y=text.get_position()
            if value in headers:text.set_text(headers[value]);text.set_position((x,.86));text.set_va('bottom')
            elif value in list('abcde'):text.set_position((x,1.04));text.set_va('bottom')
            elif value=='Simplified manifold model architecture':text.set_position((.5,1.20))
            elif value.startswith('3D view of'):text.set_text(value.replace(' of ',' of\n'));text.set_position((x,.10))
            elif 'selected basis directions' in value:text.set_text(value.replace('; ',';\n'));text.set_position((x,.10))
            elif value=='learn nonnegative basis':text.set_text('Learn nonnegative\nbasis')
    if stem.startswith('toy_model_nnmf_1d_and_2d_ellipsoid_compact'):
        fig.set_size_inches(30.1,36)
        xs=[.115,.315,.545,.775,.98];ws=[.12,.155,.155,.14,.13];ys=[.825,.65,.475,.30]
        for row in range(4):
            for col in range(5):
                ax=fig.axes[row*5+col];move(ax,[xs[col],ys[row],ws[col],.10])
                if col==2:ax.set_ylabel('FWHM (deg)',fontsize=ax.yaxis.label.get_fontsize())
        for t in fig.texts:
            if t.get_text() in 'fghi' and len(t.get_text())==1:t.set_position((.02,ys['fghi'.index(t.get_text())]+.12))
        for ax in fig.axes:
            title=ax.get_title()
            if 'Optic-flow' in title:move(ax,[.30,.035,.15,.18])
            elif 'MSTd preferred-direction' in title:move(ax,[.565,.035,.15,.18])
            elif 'Preferred density' in title:
                move(ax,[.88,.035,.20,.18]);ax.set_xlabel('Optic-flow centroid\ndistance',fontsize=ax.xaxis.label.get_fontsize())
                lo,hi=ax.get_ylim();ax.set_ylim(lo,hi*1.30)
                legend=ax.get_legend()
                if legend:legend.set_bbox_to_anchor((.02,.72),transform=ax.transAxes)
        move(fig.axes[20],[.07,.035,.14,.18])
        for ax in [fig.axes[21],fig.axes[23]]:
            for obj in ax.collections:
                if getattr(obj,'colorbar',None):
                    p=ax.get_position();move(obj.colorbar.ax,[p.x1+.013,p.y0+.01,.008,p.height-.02])
        for t,x in zip([t for t in fig.texts if t.get_text() in 'jklm' and len(t.get_text())==1],[.045,.275,.54,.855]):t.set_position((x,.245))
    if stem.startswith('mt_population_mds_euclidean'):
        fig.set_size_inches(17,20)
        for i,ax in enumerate(fig.axes):
            move(ax,[.14+.52*(i%2),.64-.49*(i//2),.32,.32*17/20])
            for name in ['x','y']:
                getter=ax.get_xlim if name=='x' else ax.get_ylim;setter=ax.set_xlim if name=='x' else ax.set_ylim
                a,b=getter();m=(a+b)/2;d=(b-a)*.6;setter(m-d,m+d)
    if stem=='mt_population_normalization_methods_vector_length_and_centroid':
        rows=[.79,.55,.27,.025]
        for i,ax in enumerate(fig.axes):
            move(ax,[.13+.37*(i%3),rows[i//3],.235,.15])
            title=ax.get_title().replace('across training stimuli','across training\nstimuli').replace('across both axes','across\nboth axes').replace('divisive RMS','divisive\nRMS')
            ax.set_title(title,fontsize=ax.title.get_fontsize(),pad=24)
            if ax.get_ylabel():ax.set_ylabel('Population-vector\nlength' if i//3 in [0,2] else 'Distance to\ncentroid',fontsize=ax.yaxis.label.get_fontsize())
        for legend in fig.legends:legend.set_bbox_to_anchor((.60,1.10),transform=fig.transFigure)
    if stem.startswith('figure4_'):
        diagram,pref,width=fig.axes[:3]
        move(diagram,[.09,.88,.92,.085]);move(pref,[.09,.65,.34,.15]);move(width,[.66,.65,.34,.15])
        pref.set_title('Predicted heading\ndistribution',fontsize=pref.title.get_fontsize(),pad=28)
        width.set_title('Predicted tuning\nwidths',fontsize=width.title.get_fontsize(),pad=28)
        for j,ax in enumerate(a for a in fig.axes if a.images):
            move(ax,[.09+.35*j,.32,.22,.22])
            p=ax.get_position();move(ax.images[0].colorbar.ax,[p.x1+.014,p.y0+.025,.009,p.height-.05])
        for j,ax in enumerate(a for a in fig.axes if 'Fisher metric' in a.get_title()):move(ax,[.09+.35*j,.04,.22,.12])
    if stem.startswith('figure2_'):
        fig.set_size_inches(34,38)
        axes=fig.axes
        for ax,x in zip(axes[:3],[.07,.415,.78]):move(ax,[x,.79,.235,.16])
        axes[0].set_title('Preferred-heading\ndensity',fontsize=axes[0].title.get_fontsize(),pad=30)
        axes[1].set_title('Density–FI\nmismatch',fontsize=axes[1].title.get_fontsize(),pad=30)
        axes[0].set_ylim(axes[0].get_ylim()[0],axes[0].get_ylim()[1]*1.8)
        for i,ax in enumerate(axes[3:7]):
            col=i%2;row=i//2;move(ax,[.10+.50*col,.405-.385*row,.26,.26*34/38])
            for t in ax.texts:
                if len(t.get_text())==1:t.set_position((-.16,1.30))
        for ax in [a for a in axes if a.images]:
            if ax.images[0].colorbar:
                p=ax.get_position();move(ax.images[0].colorbar.ax,[p.x1+.018,p.y0,.01,p.height])
        for ax,title in zip(axes[3:7],['MSTd RDM, 0°','Centroid distance\n0° elevation','MSTd RDM, 45°','Centroid distance\n45° elevation']):
            ax.set_title(title,fontsize=ax.title.get_fontsize(),pad=30)
        for ax in axes[:3]:
            if ax.get_legend():ax.get_legend().set_bbox_to_anchor((.5,1.0),transform=ax.transAxes)
        for child in axes[0].child_axes:
            child.set_axes_locator(None);p=axes[0].get_position();move(child,[p.x0+p.width*.53,p.y0+p.height*.59,p.width*.43,p.height*.40])
    if stem.startswith('figure3_'):
        axes=fig.axes
        for i,ax in enumerate(axes[:3]):
            p=ax.get_position();move(ax,[.085+.36*i,.24,.25,p.height])
        for ax in axes:
            title=ax.get_title()
            if 'across azimuths' in title:ax.set_title('Macaque headings\nacross azimuths',fontsize=ax.title.get_fontsize(),pad=30)
            elif 'discriminability' in title:ax.set_title('Heading frequency\nand MSTd discriminability',fontsize=ax.title.get_fontsize(),pad=30)
            elif 'heading' in title.lower():ax.set_title('Joint heading\ndistribution',fontsize=ax.title.get_fontsize(),pad=30)
        for ax in axes[:2]:
            legend=ax.get_legend()
            if legend:legend.set_bbox_to_anchor((.5,1.02),transform=ax.transAxes)
        for ax in axes[:3]:
            for text in ax.texts:
                if text.get_text() in ['a','b','c']:
                    text.set_transform(ax.transAxes);text.set_position((-.16,1.10));text.set_va('bottom')
        p=axes[0].get_position()
        move(axes[3],[p.x0+.53*p.width,p.y0+.51*p.height,.43*p.width,.41*p.height])
        for obj in axes[2].collections:
            if getattr(obj,'colorbar',None):
                box=axes[2].get_position();move(obj.colorbar.ax,[box.x1+.02,box.y0,.012,box.height])
    # The simple FI/preference comparisons use wide, equal-sized columns.
    if ('forward_backward' in stem or stem=='gu2010_mstd_forward_bias_stats'):
        axes=list(fig.axes)
        if len(axes) in [3,6]:
            rows=len(axes)//3
            for i,ax in enumerate(axes):
                row=i//3;col=i%3
                move(ax,[.09+.34*col,.20 if rows==1 or row==1 else .64,.245,.43 if rows==1 else .22])
                for t in ax.texts:
                    if len(t.get_text())==1 and t.get_text().isalpha():t.set_position((-.19,1.24))
                ax.set_title(ax.get_title(),fontsize=ax.title.get_fontsize(),pad=35)
            if fig._suptitle:fig._suptitle.set_y(1.13)
    if stem.startswith('figure5_model_data_quantitative_comparisons_a_d_e_MT16_') and len(fig.axes)==3:
        for i,ax in enumerate(fig.axes):
            move(ax,[.22+.40*i,.22,.24,.45])
            for t in ax.texts:
                if len(t.get_text())==1 and t.get_text().isalpha():t.set_position((-.16,1.28))
        if fig._suptitle:fig._suptitle.set_y(1.12)
        for legend in fig.legends:legend.set_bbox_to_anchor((.72,-.22),transform=fig.transFigure)
    if stem.startswith('figure5_model_data_quantitative_comparisons'):
        axes=fig.axes
        for ax in axes:
            for text in ax.texts:
                if text.get_text().startswith('MSTd n ='):
                    x,_=text.get_position();text.set_position((x,-.50))
        if len(axes) in [7,11]:
            directional=len(axes)==11
            fig.set_size_inches(34,25 if directional else 20)
            for i,ax in enumerate(axes[:3]):
                move(ax,[.14+.30*i,.77 if directional else .72,.23,.17 if directional else .20])
                if i:ax.set_yticklabels(['']*len(ax.get_yticks()))
            for i,ax in enumerate(axes[3:7]):move(ax,[.075+.25*i,.40 if directional else .16,.18,.18 if directional else .24])
            if directional:
                for i,ax in enumerate(axes[7:]):
                    move(ax,[.075+.25*i,.055,.18,.17])
                    if i<3:
                        ax.set_xticklabels(['90°','270°','180°','0°'])
                        ax.set_xlabel('Heading (deg)',fontsize=30)
                    else:
                        ax.set_xticklabels(['Macaque-\nstatistics','Uniform-\nstatistics','Noise flow'],rotation=0,ha='center',fontsize=24)
                for text in fig.texts:
                    if 'directional windows' in text.get_text():text.set_position((.52,-.075))
            for i,legend in enumerate(fig.legends):
                legend.set_bbox_to_anchor((.57,(.66 if directional else .55) if i==0 else (.30 if directional else .02)),transform=fig.transFigure)
        elif len(axes)==4:
            fig.set_size_inches(23,17)
            for i,ax in enumerate(axes):
                move(ax,[.24+.45*(i%2),.64-.49*(i//2),.28,.25])
                if i%2:ax.set_yticklabels(['']*len(ax.get_yticks()))
            axes[3].set_title('Centroid distance\nforward/backward\nrelative to lateral',fontsize=axes[3].title.get_fontsize(),pad=24)


def diagnostic_overlaps(fig):
    fig.canvas.draw();r=fig.canvas.get_renderer();rows=[]
    axes=[a for a in fig.axes if a.get_visible() and a.axison and not a.get_label().startswith('<colorbar>')]
    for i,ax in enumerate(axes):
        texts=[ax.title,ax.xaxis.label,ax.yaxis.label]+[t for t in ax.texts if t.get_visible()]
        for t in texts:
            if not t.get_text().strip() or not t.get_visible():continue
            bb=t.get_window_extent(r)
            for j,other in enumerate(axes):
                if i==j:continue
                if other.bbox.contains(ax.bbox.x0,ax.bbox.y0) and other.bbox.contains(ax.bbox.x1,ax.bbox.y1):continue
                if bb.overlaps(other.bbox):
                    rows.append(dict(text=t.get_text(),source_axis=i,other_axis=j))
    return rows


def export(fig,stem,origin):
    scale=2. if stem=='toy_model_combined_with_efficient_code_rows_20260919_1d_rows_1_9_6_4' else SCALE
    before=arrays(fig);enlarge(fig,scale);basic_grid(fig,stem)
    assert before==arrays(fig),(stem,'Scientific arrays changed')
    overlaps=diagnostic_overlaps(fig)
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/'figures'/(stem+'.'+ext),dpi=120,bbox_inches='tight',pad_inches=.35)
    fig.savefig(OUT/'review'/(stem+'.png'),dpi=35,bbox_inches='tight',pad_inches=.35)
    with (OUT/'source_data'/(stem+'.pickle')).open('wb') as f:pickle.dump(fig,f,pickle.HIGHEST_PROTOCOL)
    record=dict(source=str(origin),text_scale=scale,scientific_arrays_unchanged=True,remaining_cross_panel_candidates=overlaps)
    (OUT/'source_data'/(stem+'_layout.json')).write_text(json.dumps(record,indent=2))
    plt.close(fig);print('EXPORTED',stem,'candidates',len(overlaps),flush=True)
    return record


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--family',default='cached',choices=['figure6','cached','all']);parser.add_argument('--force',action='store_true');parser.add_argument('--contains',default='');args=parser.parse_args()
    for p in [OUT/'figures',OUT/'source_data',OUT/'review',OUT/'tables']:p.mkdir(parents=True,exist_ok=True)
    manifest_path=OUT/'FIGURE_MANIFEST.json';manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for path in sorted((SOURCE/'figures').glob('*.pdf')):
        stem=path.stem
        if stem in manifest and not args.force:continue
        if args.contains and args.contains not in stem:continue
        if args.family=='figure6' and not stem.startswith('figure6_'):continue
        cache=SOURCE/'source_data'/(stem+'.pickle')
        if not cache.exists():cache=SOURCE/'source_data/unchanged_figure_sources'/(stem+'.pickle')
        if not cache.exists():cache=OUT/'recovered_sources'/(stem+'.pickle')
        if not cache.exists():continue
        with cache.open('rb') as f:fig=pickle.load(f)
        FigureCanvasAgg(fig)
        manifest[stem]=export(fig,stem,cache)
        manifest_path.write_text(json.dumps(manifest,indent=2))
    print('EXPORTED_TOTAL',len(manifest),OUT,flush=True)


if __name__=='__main__':main()
