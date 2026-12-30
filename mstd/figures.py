"""Recalculate manuscript analyses and render the approved publication layouts.

The Matplotlib layout snapshots preserve the many manuscript-specific spacing,
lettering and schematic edits. Numerical sources are separate NPZ/CSV files;
measured RDMs, centroid curves, model preferences, widths and FI are recalculated
and checked below. Snapshots are trusted files distributed with this package,
not external user input. Do not load untrusted pickle files.
"""
import json,pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.stats import spearmanr
from scipy.ndimage import gaussian_filter1d,gaussian_filter
from . import analysis as a
from . import circle_warped_conic_methods_compare_pubfig as toy

CHECKS=[]
def check(label,observed,expected,atol=1e-8,rtol=1e-7):
    np.testing.assert_allclose(np.ma.asarray(observed).filled(np.nan),expected,atol=atol,rtol=rtol,equal_nan=True,err_msg=label)
    CHECKS.append(dict(check=label,passed=True))

def template(n):
    with (a.DATA/f'layouts/figure_{n}.pickle').open('rb') as h:f=pickle.load(h)
    FigureCanvasAgg(f);return f

def save(f,n):
    out=a.ROOT/'Figures';out.mkdir(exist_ok=True)
    for ext in ['pdf','svg','png']:f.savefig(out/f'Figure_{n}.{ext}',dpi=140,bbox_inches='tight',pad_inches=.3)
    plt.close(f)

def finish(n):
    (a.ROOT/'results').mkdir(exist_ok=True)
    (a.ROOT/f'results/figure_{n}_validation.json').write_text(json.dumps(CHECKS,indent=2))

def figure01():
    # Conceptual geometry inheritance: no empirical response is inferred here.
    f=template('01a');save(f,'01a')
    CHECKS.append(dict(check='Conceptual hierarchy; no empirical data or inferential test',passed=True));finish('01')

def figure02():
    f=template('02');z=a.load(a.DATA/'neural/gu2006_interpolated_responses_fisher.npz');az=z['az_vals'];els=z['el_vals'];R=z['X'].reshape(len(els),len(az),-1)
    selected=np.concatenate([R[np.argmin(abs(els-e))] for e in [0,45]])
    c=selected.mean(0);arr={};rows=[]
    for e,imgidx,curveidx in [(0,3,4),(45,5,6)]:
        ring=R[np.argmin(abs(els-e))];D=a.rdm(ring);r=np.linalg.norm(ring-c,axis=1);rel=r/(r.mean()+1e-12)
        check(f'neural RDM {e}',f.axes[imgidx].images[0].get_array(),D)
        check(f'neural centroid {e}',f.axes[curveidx].lines[0].get_ydata(),rel)
        f.axes[imgidx].images[0].set_data(D);f.axes[curveidx].lines[0].set_ydata(rel)
        arr.update({f'RDM_el{e}':D,f'centroid_distance_el{e}':r,f'relative_centroid_distance_el{e}':rel})
        rows.append(dict(elevation=e,n_geometry_neurons=R.shape[-1],n_headings=len(az),centroid_scope='joint 0 and 45 elevations',distance_range=np.ptp(r)))
    U=a.fisher_units(z['X'],az,els);fi=U[els==0].sum((0,2));check('neural FI figure2',f.axes[1].lines[1].get_ydata(),fi/fi.max())
    units=pd.read_csv(a.DATA/'neural/figure2_mstd_tuning_puzzle_two_elevation_centroid_joint_dense_none_unit_data.csv')
    rows.append(dict(n_preference_neurons=int(np.isfinite(units.preferred_azimuth_deg).sum()),n_valid_widths=int(np.isfinite(units.width_deg).sum())))
    a.dump('figure02_neural_geometry',dict(azimuth_deg=az,FI=fi,**arr),rows);save(f,'02');finish('02')

def figure03():
    f=template('03');z=a.load(a.DATA/'behavior/heading_distributions.npz')
    counts,_=np.histogram(z['heading_azimuth_deg']%360,bins=np.arange(0,361,10))
    check('behavior azimuth histogram',100*counts/counts.sum(),z['heading_histogram_percent'])
    neural=a.load(a.DATA/'neural/gu2006_interpolated_responses_fisher.npz');U=a.fisher_units(neural['X'],neural['az_vals'],neural['el_vals'])[2]
    check('Figure3 FI is the246-neuron Gu2006 reference',U.sum(1),z['mstd_fisher_raw'])
    h=a.load(a.DATA/'behavior/derived_heading_statistics.npz')
    H,_,_=np.histogram2d(h['azimuth_values'],h['elevation_values'],bins=[h['joint_az_bin_edges'],h['joint_el_bin_edges']])
    check('Joint heading counts recomputed',H,h['joint_counts'])
    sm=gaussian_filter(H.astype(float),1,mode=('wrap','nearest'));sm/=sm.sum()*25
    check('Joint heading density recomputed',sm,h['joint_density'])
    # Keep exactly the approved behavior statistic/FI display scaling.
    a.dump('figure03_heading_statistics',dict(**z,FI_246_recomputed=U.sum(1)),[dict(n_moving_heading_samples=len(z['heading_azimuth_deg']),n_FI_neurons=246,raw_OMS_data_included=False)])
    save(f,'03');finish('03')

def model_panels(algorithm,n):
    f=template(n);axs=[x for x in f.axes if not x.get_label().startswith('<colorbar>')]
    # The approved templates use a row-major 5x3 panel array.
    for j,(name,key,color) in enumerate(a.SPECS):
        z,frame=a.model(algorithm,key);R=z['dense_response'].reshape(5,24,-1)
        pref=np.column_stack([frame.PD_az_plot_deg,frame.PD_el_plot_deg])
        check(name+' vector-sum preferred directions',axs[j].collections[0].get_offsets(),pref,atol=.001)
        axs[j].collections[0].set_offsets(pref)
        # Validate plotted widths, not just the separate per-unit summary.
        valid=np.isfinite(frame.FWHM_width_deg);widths=np.column_stack([frame.PD_az_plot_deg[valid],frame.FWHM_width_deg[valid]])
        check(name+' plotted tuning widths',axs[3+j].collections[0].get_offsets(),widths,atol=.001)
        axs[3+j].collections[0].set_offsets(widths)
        FI=z['unit_fi'].sum(2);selected=FI[[1,2,3]];scale=selected.max()
        for line,curve in zip(axs[6+j].lines,selected):
            check(name+' plotted FI',line.get_ydata(),curve/scale);line.set_ydata(curve/scale)
        for el,row in [(0,3),(45,4)]:
            D=a.rdm(R[np.argmin(abs(z['el_vals']-el))]);im=axs[3*row+j].images[0];check(name+f' RDM {el}',im.get_array(),D);im.set_data(D)
        # FI data are the exact recomputed saved values; smoothing is applied to
        # tuning curves, never used to create extra independent observations.
        a.dump(f'figure_{n}_{key}',dict(preferred_azimuth_deg=frame.PD_az_plot_deg,preferred_elevation_deg=frame.PD_el_plot_deg,FWHM_deg=frame.FWHM_width_deg,FI=z['unit_fi'].sum(2),azimuth_deg=z['az_vals'],elevation_deg=z['el_vals']))
    save(f,n);finish(n)

def figure04():
    from .training import Camera,mt_batch
    f=template('04');z,frame=a.model('nmf','UnnormUniformFlow')
    ev=a.load(a.DATA/'models/evaluation_raw_MT16.npz');cam=Camera()
    flow=np.array([cam(az,el) for az,el in ev['dense_headings']])
    check('analytic flow regenerated',flow,ev['dense_flow'],atol=1e-11)
    MT=mt_batch(flow);check('MT regenerated from flow',MT,ev['dense_mt'],atol=1e-10)
    image_axes=[ax for ax in f.axes if ax.images]
    F=[]
    for name,X,ax in zip(['Optic flow','MT','MST'],[flow.reshape(120,-1),MT,z['dense_response']],image_axes):
        ring=X.reshape(5,24,-1)[2];D=a.rdm(ring);check('Figure4 '+name+' RDM',ax.images[0].get_array(),D);ax.images[0].set_data(D)
        F.append(a.fisher_units(X,ev['az_vals'],ev['el_vals'])[2].sum(1))
    a.dump('figure04_flow_MT_MST',dict(azimuth_deg=ev['az_vals'],FI_flow=F[0],FI_MT=F[1],FI_MST=F[2],native_heading_grid=ev['native_headings']))
    save(f,'04');finish('04')

def figure05():
    f=template('05');source=a.load(a.DATA/'neural/gu2010_cardinal_interpolated_FI.npz');az=source['azimuth_deg'];rates=source['rates'];U=a.fisher_units(rates,az,[0],noise='poisson')[0]
    real=pd.read_csv(a.DATA/'neural/gu2010_preferences_widths_882.csv');prefs=[real.preferred_azimuth_deg.to_numpy()];pop=['MSTd population'];Us=[U]
    for name,key,col in a.SPECS[:2]:
        z,frame=a.model('nmf',key);prefs.append(a.preferred(z['native_response'],z['native_headings'],ring_only=True)[0]);Us.append(z['unit_fi'][2]);pop.append(name)
    firows=[];pdrows=[]
    for i,(name,U,P) in enumerate(zip(pop,Us,prefs)):
        firows.append(dict(population=name,**a.fi_statistics(U,az,20261126+i)))
        curve=U.sum(1);line=f.axes[i].lines[0]
        check(name+' displayed FI curve',line.get_ydata(),a.periodic(az,curve/curve.max(),line.get_xdata()))
        pdrows.append(dict(population=name,preference_method='horizontal ring vector sum',**a.preference_statistics(P,20261126+i)))
        def ptext(p):return 'p < 0.0001' if p<1e-4 else f'p = {p:.2f}'
        for t in f.axes[i].texts:
            if t.get_text().startswith('Sign-flip'):t.set_text('Sign-flip '+ptext(firows[-1]['p_one_sided']))
        for t in f.axes[3+i].texts:
            if t.get_text().startswith('Forward:'):
                ss=pdrows[-1];t.set_text(f'Forward: {ss["forward"]}; backward: {ss["backward"]}\nBinomial '+ptext(ss['binomial_p'])+'\nSign-flip '+ptext(ss['projection_signflip_p']))
        # Verify every bar count against data; do not change manuscript selection.
        counts,_=np.histogram(P,bins=np.arange(0,361,15))
        bars=[p for p in f.axes[3+i].patches if type(p).__name__=='Rectangle' and abs(p.get_width()-15)<1e-8]
        if len(bars)==24:check(name+' preferred-heading histogram',np.array([b.get_height() for b in bars]),counts)
    pd.DataFrame(firows).to_csv(a.ROOT/'results/figure05_FI_statistics.csv',index=False)
    pd.DataFrame(pdrows).to_csv(a.ROOT/'results/figure05_preference_statistics.csv',index=False)
    # The exact native26 sphere estimate remains available as a separate control.
    native=[]
    for name,key,_ in a.SPECS[:2]:
        z,_=a.model('nmf',key,False);native.append(dict(population=name,preference_method='native26 sphere vector sum',**a.preference_statistics(a.preferred(z['native_response'],z['native_headings'])[0])))
    pd.DataFrame(native).to_csv(a.ROOT/'results/figure05_native26_preference_control.csv',index=False)
    check('Gu2010 sector counts',np.array([pdrows[0]['forward'],pdrows[0]['backward']]),[213,123])
    save(f,'05');finish('05')

def figure06():
    f=template('06');ev=a.load(a.DATA/'models/evaluation_raw_MT16.npz');grid=ev['native_headings'];order=np.lexsort((grid[:,0],grid[:,1]));arrays=[];names=['Optic flow','MSTd population']
    real=a.load(a.DATA/'neural/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz')
    rg=np.column_stack([real['stim_azimuth_deg'],real['stim_elevation_deg']]);ro=np.lexsort((rg[:,0],rg[:,1]))
    arrays=[a.rdm(ev['native_flow'].reshape(26,-1)[order]),a.rdm(real['response_hz'][ro])]
    for name,key,_ in a.SPECS:
        z,_=a.model('nmf',key,False);arrays.append(a.rdm(z['native_response'][order]));names.append(name)
    rdmax=[ax for ax in f.axes if ax.images and ax.images[0].get_array().shape==(26,26)]
    for name,D,ax in zip(names,arrays,rdmax):check('Full sphere '+name,ax.images[0].get_array(),D);ax.images[0].set_data(D)
    ii=np.triu_indices(26,1);C=np.eye(5)
    for i in range(5):
        for j in range(i):C[i,j]=C[j,i]=spearmanr(arrays[i][ii],arrays[j][ii]).statistic
    corr=next(ax for ax in f.axes if ax.images and ax.images[0].get_array().shape==(5,5))
    actual=corr.images[0].get_array();mask=~np.ma.getmaskarray(actual)
    check('Pairwise Spearman RDM similarity',np.asarray(actual)[mask],C[mask]);corr.images[0].set_data(np.ma.array(C,mask=~mask))
    a.dump('figure06_fullspace_RDMs',dict(rdms=arrays,similarity=C,labels=names,headings=grid[order]))
    save(f,'06');finish('06')

def toy_tuning(R):
    finite=R[np.isfinite(R)];lo,hi=np.percentile(finite,[.1,99.9]);R=np.nan_to_num(R,nan=lo,neginf=lo,posinf=hi);R=np.clip(R,lo,hi);R-=R.min(0,keepdims=True)
    theta=np.linspace(0,2*np.pi,len(R),endpoint=False)
    pref,_,width=toy.compute_tuning(theta,R,toy.WidthCfg(baseline_mode='tailmean',tail_frac=.2,smooth_sigma=1,upsample=4))
    return np.rad2deg(pref)%360,np.rad2deg(width)

def figure08():
    f=template('08a');z=a.load(a.DATA/'toy/architecture_panel_e.npz');R=z['high_aspect_first_run_raw'];theta=z['theta_deg'];c=R-R.min(0)
    V=np.einsum('a,au->u',np.exp(1j*np.deg2rad(theta)),c,optimize=False);order=np.argsort(np.rad2deg(np.angle(V))%360,kind='stable');im=(R/(R.max(0)+1e-12))[:,order].T
    check('Architecture panel e uses trained basis projections',f.axes[4].images[0].get_array(),im);f.axes[4].images[0].set_data(im);save(f,'08a')
    f=template('08b');rows=[]
    for row,name in enumerate(['circle_ordered','ellipse_uniform_angle','ellipse_high_aspect']):
        z=a.load(a.DATA/f'toy/{name}.npz');R=z['R_pool'];pref,width=toy_tuning(R)
        sm=gaussian_filter1d(np.maximum(R,0),4,axis=0,mode='wrap');der=(np.roll(sm,-1,0)-np.roll(sm,1,0))/2
        FI=(der**2/(sm+1e-9+.02*sm.max(0,keepdims=True))).sum(1)
        check('Toy FI '+name,FI,z['FI'])
        D=a.rdm(R)[::4,::4];check('Toy RDM '+name,f.axes[row*5+4].images[0].get_array(),D,atol=1e-8)
        f.axes[row*5+4].images[0].set_data(D)
        rows.append(dict(condition=name,n_units=R.shape[1],median_width_deg=np.nanmedian(width),n_selected_runs=len(z['selected_run_indices_1based'])))
        a.dump('figure08_'+name,dict(preferred_angle_deg=pref,FWHM_deg=width,FI_x=z['FI_x'],FI=z['FI'],RDM=D,selected_run_indices_1based=z['selected_run_indices_1based']))
    ev=a.load(a.DATA/'models/evaluation_raw_MT16.npz');G=ev['native_headings'];T=a.headings(G);r=np.round(a.centroid(ev['native_flow'].reshape(26,-1)),10)
    n=a.load(a.DATA/'neural/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz');ng=np.column_stack([n['stim_azimuth_deg'],n['stim_elevation_deg']]);_,_,P=a.preferred(n['response_hz'],ng)
    z,_=a.model('nmf','MacaqueFlow',False);_,_,M=a.preferred(z['native_response'],G)
    # Verify the 5-degree flow map in its original450-dimensional feature space.
    B=np.linalg.lstsq(T,ev['native_flow'].reshape(26,-1),rcond=None)[0];gram=B@B.T
    aa,ee=np.meshgrid(np.arange(0,361,5.),np.arange(-90,91,5.));tt=a.headings(np.column_stack([aa.ravel(),ee.ravel()]))
    flowmap=np.sqrt(np.einsum('si,ij,sj->s',tt,gram,tt,optimize=False)).reshape(ee.shape)
    check('Figure8 optic-flow centroid heatmap',f.axes[23].collections[0].get_array(),flowmap)
    aa,ee=np.meshgrid(np.arange(15,360,30.),np.arange(-75,90,30.));tt=a.headings(np.column_stack([aa.ravel(),ee.ravel()]))
    densitymap=a.density(tt,P).reshape(ee.shape)
    check('Figure8 neural preferred-density heatmap',f.axes[21].collections[0].get_array(),densitymap)
    statistics=[]
    for i,(name,pts) in enumerate([('MSTd population',P),('Macaque-statistics',M)]):
        d,s=a.density_inference(pts,T,r,G[:,1],20261125+i)
        check('Figure8 headingwise density '+name,np.asarray(f.axes[25].collections[i].get_offsets())[:,1],d)
        statistics.extend(dict(population=name,**q) for q in s)
        a.dump('figure08_density_'+str(i),dict(headings=G,centroid_distance=r,density=d))
    pd.DataFrame(statistics).to_csv(a.ROOT/'results/figure08_centroid_density_statistics.csv',index=False)
    pd.DataFrame(rows).to_csv(a.ROOT/'results/figure08_toy_summary.csv',index=False)
    save(f,'08b');finish('08')

def run(number):
    CHECKS.clear();(a.ROOT/'results').mkdir(exist_ok=True)
    if number in ['07','S_ICA_ReLU','S_ICA_signed']:
        model_panels({'07':'nmf','S_ICA_ReLU':'ica_relu','S_ICA_signed':'ica_signed'}[number],number)
    else:globals()['figure'+number]()
    print('COMPLETED Figure',number,'checks:',len(CHECKS),flush=True)
