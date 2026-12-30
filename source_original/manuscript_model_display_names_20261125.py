"""Display labels only: preserve every model identifier and numerical array."""
import re
from matplotlib.figure import Figure
from matplotlib.text import Text

NAMES={'Macaque':'Macaque-statistics','Uniform-L2':'uniform-normalized',
       'Uniform':'uniform-unnormalized','Noise':'Noise'}
TICKS={'Mac':'Macaque-statistics','U-L2':'uniform-normalized','U':'uniform-unnormalized'}

def replace(text,tick=False):
    if tick and text in TICKS:return TICKS[text]
    if text in NAMES:return NAMES[text]
    text=re.sub(r'\bUniform-L2\b','uniform-normalized',text)
    text=re.sub(r'\bU-L2\b','uniform-normalized',text)
    text=re.sub(r'\bUniform\b(?![-\w]|\s+(?:sampling|prior|distribution))','uniform-unnormalized',text)
    text=re.sub(r'\bMacaque-stat\b','Macaque-statistics',text)
    text=text.replace('Model MSTd Macaque Sampled Flow','Model MSTd Macaque-statistics')
    text=re.sub(r'\bUniform model\b','uniform-unnormalized model',text)
    text=re.sub(r'\bMacaque model\b','Macaque-statistics model',text)
    text=re.sub(r'\bMacaque(?=[:*]| MST| \(N| [+-]?\d)', 'Macaque-statistics',text)
    # Titles/legends that append a stage or sample size to the model label.
    text=re.sub(r'^Macaque(?=\n|\*|:|,| MST| \(N)', 'Macaque-statistics',text)
    text=re.sub(r'^Uniform(?=\n|\*|:|,| MST| \(N)', 'uniform-unnormalized',text)
    return text

def apply(fig):
    # Setting Tick.Text alone is undone by its Formatter during canvas.draw.
    for ax in fig.axes:
        for name in ['x','y']:
            texts=ax.get_xticklabels() if name=='x' else ax.get_yticklabels()
            before=[t.get_text() for t in texts];after=[replace(t,True) for t in before]
            if before!=after:
                locations=ax.get_xticks() if name=='x' else ax.get_yticks()
                if len(locations)==len(after):
                    if name=='x':ax.set_xticks(locations,labels=after)
                    else:ax.set_yticks(locations,labels=after)
    ticks={id(t) for ax in fig.axes for t in [*ax.get_xticklabels(),*ax.get_yticklabels()]}
    for obj in fig.findobj(Text):
        before=obj.get_text();after=replace(before,id(obj) in ticks)
        if after!=before:obj.set_text(after)
    for ax in fig.axes:
        labels=[*ax.get_xticklabels(),*ax.get_yticklabels()]
        if any(t.get_text() in NAMES.values() for t in ax.get_xticklabels()):
            for t in ax.get_xticklabels():t.set_rotation(45);t.set_ha('right')
        if ax.get_title()=='Pairwise RDM similarity':
            # Full names need room below the matrix, above the azimuth inset.
            ax.set_position([.70,.52,.28,.39])
            if ax.images and ax.images[0].colorbar:
                ax.images[0].colorbar.ax.set_position([.982,.60,.012,.23])
    # Longer names should fit their own panel without changing plotted data.
    try:
        fig.canvas.draw();renderer=fig.canvas.get_renderer()
        for ax in fig.axes:
            title=ax.title
            if any(name in title.get_text() for name in NAMES.values()):
                width=title.get_window_extent(renderer).width
                if width>ax.bbox.width*.98:
                    title.set_fontsize(max(18,title.get_fontsize()*ax.bbox.width*.98/width))
    except AttributeError:pass

def install():
    if getattr(Figure.savefig,'_mstd_names',False):return
    original=Figure.savefig
    def savefig(fig,*args,**kwargs):
        apply(fig)
        return original(fig,*args,**kwargs)
    savefig._mstd_names=True
    Figure.savefig=savefig
