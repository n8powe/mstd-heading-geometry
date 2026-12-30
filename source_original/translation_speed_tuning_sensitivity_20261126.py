"""Fixed-weight translation-speed sensitivity of old and calibrated MT->MST."""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-speed-sensitivity')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
from pathlib import Path
import json,pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.spatial.distance import pdist,squareform
from threadpoolctl import threadpool_limits
import train_calibrated_camera90_models_20261125 as c
import old_mt_publication_training_20261126 as legacy
import figure5_tuning_space_models_with_uniform_l2_20260919 as plotting
import export_large_text_mstd_figures_20261105 as large
import manuscript_model_display_names_20261125 as names
from widths_only_from_csv_preferredel_or_fixedel_with_inputG import preferred_directions,fwhm_beyeler_style
from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix

ROOT=c.ROOT;OUT=ROOT/'translation_speed_tuning_sensitivity_20261126'
SPEEDS=[.125,.25,.5,1.,2.,4.,8.,16.]
EXAMPLES={.5:'slow',4.:'medium',16.:'fast'}
SPECS=[('Macaque-statistics','MacaqueFlow','#d95f02'),('uniform-normalized','NormUniformFlow','#1b9e77'),
       ('uniform-unnormalized','UnnormUniformFlow','#7570b3'),('Noise','NoiseFlow','#555555')]
SOURCES={'old_MT':ROOT/'publication_old_mt_bottom33_azimuth_pdf10_fi7p5_20261126',
         'calibrated_MT':ROOT/'publication_calibrated_mt_bottom33_azimuth_pdf10_fi7p5_20261126'}
KW=dict(noise_model='const',fano=1.,rate_floor_abs=1e-9,rate_floor_frac=.02,
        rectify_for_fi=False,tuning_smooth_sigma_deg=7.5)


def save(fig,stem):
    import render_publication_bottom33_20261126 as display
    display.CACHE=OUT/'source_data'
    display.clean(fig,stem)
    for text in fig.findobj(__import__('matplotlib.text',fromlist=['Text']).Text):
        text.set_fontfamily('Helvetica');text.set_fontweight('normal')
        if len(text.get_text())==1 and text.get_text().isupper():text.set_text(text.get_text().lower())
    names.apply(fig)
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'figures'/(stem+'.'+ext),dpi=145,bbox_inches='tight',pad_inches=.2)
    fig.savefig(OUT/'review'/(stem+'.png'),dpi=45,bbox_inches='tight')
    plt.close(fig)


def calculate(frontend,speed,weights,native,dense,az,el):
    folder=OUT/'source_data'/frontend/f'speed_{speed:g}';folder.mkdir(parents=True,exist_ok=True)
    if all((folder/(key+'.npz')).exists() for _,key,_ in SPECS):
        results={}
        for label,key,color in SPECS:
            with np.load(folder/(key+'.npz')) as z:results[key]={k:z[k] for k in z.files}
        return results
    camera=legacy.OldCamera() if frontend=='old_MT' else c.CalibratedCamera('pinhole90')
    Fn=np.array([camera(a,e,speed,(0,0,0)) for a,e in native])
    Fd=np.array([camera(a,e,speed,(0,0,0)) for a,e in dense])
    reference=np.array([camera(a,e,4.,(0,0,0)) for a,e in dense])
    np.testing.assert_allclose(Fd,reference*(speed/4),rtol=1e-12,atol=1e-12)
    Xn=c.calibration.mt_batch(Fn).reshape(len(native),9000)
    Xd=c.calibration.mt_batch(Fd).reshape(len(dense),9000)
    np.savez_compressed(folder/'flow_and_MT.npz',native_headings=native,dense_headings=dense,native_flow=Fn,dense_flow=Fd,
        unnormalized_native_MT=Xn,unnormalized_dense_MT=Xd,translation_speed_m_s=speed,rotation_rad_s=np.zeros(3))
    results={}
    for label,key,color in SPECS:
        N=Xn if key=='UnnormUniformFlow' else Xn/(np.linalg.norm(Xn,axis=1,keepdims=True)+1e-12)
        D=Xd if key=='UnnormUniformFlow' else Xd/(np.linalg.norm(Xd,axis=1,keepdims=True)+1e-12)
        Rn=np.einsum('sd,ud->su',N,weights[key],optimize=True)
        R=np.einsum('sd,ud->su',D,weights[key],optimize=True)
        assert np.isfinite(R).all() and np.min(R)>=0
        if speed==4:
            original=[]
            for p in sorted((SOURCES[frontend]/'models'/key).glob('nmf_run_[0-9][0-9].npz')):
                with np.load(p) as z:original.append(z['dense_response'])
            np.testing.assert_allclose(R,np.hstack(original),rtol=1e-10,atol=1e-9)
        pa,pe=preferred_directions(native,Rn)
        w=fwhm_beyeler_style(dense,R,width_method='preferred_el',fine_deg=.5,rectify=True,
            use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
        w0=fwhm_beyeler_style(dense,R,width_method='fixed_el',fixed_elevation=0.,fine_deg=.5,rectify=True,
            use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
        ring=R[dense[:,1]==0];fine=np.arange(0,360,.5)
        smooth=CubicSpline(np.r_[az,360],np.vstack([ring,ring[0]]),axis=0,bc_type='periodic')(fine)
        peak=fine[np.argmax(smooth,axis=0)]
        F=fisher_maps_from_matrix(R,az,el,**KW)['F_azimuth']
        cube=R.reshape(len(el),len(az),896)
        d=dict(native_response=Rn,dense_response=R,PD_az_plot_deg=pa,PD_el_plot_deg=pe,FWHM_width_deg=w,
            fixed0_width_deg=w0,fixed0_spline_peak_azimuth_deg=peak,F_azimuth=F,
            RDM0=squareform(pdist(cube[np.argmin(abs(el))],'cosine')),
            RDM45=squareform(pdist(cube[np.argmin(abs(el-45))],'cosine')),
            translation_speed_m_s=np.array(speed),FI_tuning_sigma_deg=np.array(7.5))
        np.savez_compressed(folder/(key+'.npz'),**d);results[key]=d
        pd.DataFrame(dict(unit=np.arange(896),run=np.repeat(np.arange(1,15),64),preferred_azimuth=pa,preferred_elevation=pe,
            preferred_elevation_width=w,fixed0_width=w0,fixed0_spline_peak_azimuth=peak)).to_csv(folder/(key+'_units.csv'),index=False)
    return results


def full_figure(frontend,speed,results,dense,az,el):
    rw=plotting.rw
    original=(rw.load_frames,rw.load_fisher_summary,rw.load_rdm_summary,plotting.save)
    def frames(keys):
        return {k:pd.DataFrame({name:results[k][name] for name in ['PD_az_plot_deg','PD_el_plot_deg','FWHM_width_deg']}) for k in keys}
    def fisher(path,key):return dict(X=results[key]['dense_response'],F_azimuth=results[key]['F_azimuth'],az_vals=az,el_vals=el)
    def rdm(path,key,elevation=0):return dict(X=results[key]['dense_response'][dense[:,1]==elevation],RDM=results[key]['RDM0' if elevation==0 else 'RDM45'],azimuths=az)
    got=[]
    def capture(fig,stem):got.append(fig);return OUT/'source_data'/f'{frontend}_{speed:g}_figure5'
    rw.load_frames=frames;rw.load_fisher_summary=fisher;rw.load_rdm_summary=rdm;plotting.save=capture
    try:plotting.make_figure(rdm_mode='cosine',preferred_panel='scatter')
    finally:rw.load_frames,rw.load_fisher_summary,rw.load_rdm_summary,plotting.save=original
    fig=got[0];large.double_text(fig);large.layout(fig,6)
    fig.suptitle(f'{EXAMPLES[speed].capitalize()} translation: {speed:g} m/s',fontsize=33,y=1.01,fontweight='normal')
    save(fig,f'{frontend}_tuning_space_{EXAMPLES[speed]}_{speed:g}mps')


def groups(a):
    a=np.asarray(a)
    forward_backward=np.minimum(abs((a-90+180)%360-180),abs((a-270+180)%360-180))<=30
    lateral=np.minimum(abs((a+180)%360-180),abs((a-180+180)%360-180))<=30
    return {'forward_backward':forward_backward,'lateral':lateral}


def summarize(all_data):
    rng=np.random.default_rng(20261126)
    picks=rng.integers(0,14,(2000,14));indices=(picks[:,:,None]*64+np.arange(64)).reshape(2000,-1)
    rows=[];globalrows=[]
    for frontend,data in all_data.items():
        for label,key,color in SPECS:
            ref=data[4.][key]
            for speed in SPEEDS:
                d=data[speed][key];F=d['F_azimuth']
                globalrows.append(dict(frontend=frontend,model=label,speed=speed,n_units=896,
                    n_finite_preferred_elevation_width=int(np.isfinite(d['FWHM_width_deg']).sum()),
                    n_finite_fixed0_width=int(np.isfinite(d['fixed0_width_deg']).sum()),
                    median_width=float(np.nanmedian(d['FWHM_width_deg'])),median_fixed0_width=float(np.nanmedian(d['fixed0_width_deg'])),
                    peak_FI0=float(F[2].max()),peak_FI45=float(F[3].max()),peak_FI0_over45=float(F[2].max()/F[3].max())))
                for method,wfield,pfield in [('preferred_el','FWHM_width_deg','PD_az_plot_deg'),
                                              ('fixed0','fixed0_width_deg','fixed0_spline_peak_azimuth_deg')]:
                    for group,mask in groups(ref[pfield]).items():
                        values=np.where(mask,d[wfield],np.nan)
                        with __import__('warnings').catch_warnings():
                            __import__('warnings').simplefilter('ignore',RuntimeWarning)
                            boot=np.nanmedian(values[indices],axis=1)
                        lo,hi=np.nanpercentile(boot,[2.5,97.5])
                        rows.append(dict(frontend=frontend,model=label,key=key,speed=speed,width_method=method,
                            heading_group_at_4mps=group,n_baseline_group=int(mask.sum()),n_finite=int(np.isfinite(values).sum()),
                            median_width=float(np.nanmedian(values)),ci_low=lo,ci_high=hi,
                            bootstrap_type='training-run cluster bootstrap,conditional on fitted dataset',bootstrap_draws=2000))
    table=pd.DataFrame(rows);table.to_csv(OUT/'width_speed_summary_cluster_bootstrap.csv',index=False)
    pd.DataFrame(globalrows).to_csv(OUT/'all_population_speed_metrics.csv',index=False)
    for method in ['preferred_el','fixed0']:summary_figure(table,method)
    return table


def summary_figure(table,method):
    plt.rcParams.update({'font.family':'Helvetica','font.size':19,'axes.titlesize':23,'axes.titleweight':'normal','svg.fonttype':'none'})
    fig,axes=plt.subplots(1,4,figsize=(28,7));fig.subplots_adjust(left=.055,right=.985,bottom=.28,top=.83,wspace=.33)
    for ax,(label,key,_) in zip(axes,SPECS):
        for frontend,color in [('old_MT','#666666'),('calibrated_MT','#d95f02')]:
            for group,style in [('forward_backward','-'),('lateral','--')]:
                d=table[(table.frontend==frontend)&(table.key==key)&(table.width_method==method)&(table.heading_group_at_4mps==group)].sort_values('speed')
                ax.plot(d.speed,d.median_width,color=color,ls=style,lw=3,marker='o',ms=6,
                    label=('Old MT' if frontend=='old_MT' else 'Calibrated MT')+'; '+group.replace('_','/'))
                ax.fill_between(d.speed,d.ci_low,d.ci_high,color=color,alpha=.10)
        ax.axvspan(3,6,color='#4676a5',alpha=.08,lw=0)
        ticks=[.125,.5,2,4,16]+([32] if max(SPEEDS)>=32 else [])
        ax.set(title=label,xscale='log',xlabel='Translation speed (m/s)',xticks=ticks)
        ax.set_xticklabels([f'{v:g}' for v in ticks])
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
    axes[0].set_ylabel('Median tuning width (deg)')
    for ax,letter in zip(axes,'abcd'):ax.text(-.15,1.13,letter,transform=ax.transAxes,fontsize=29)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',ncol=4,frameon=False,fontsize=17,bbox_to_anchor=(.5,.02))
    save(fig,'width_vs_translation_speed_'+method)


def main():
    for folder in [OUT,OUT/'figures',OUT/'source_data',OUT/'review']:folder.mkdir(exist_ok=True)
    (OUT/'CONFIGURATION.json').write_text(json.dumps(dict(speeds_m_s=SPEEDS,representative_speeds=EXAMPLES,
        training_translation_range_m_s=[3,6],reference_speed=4,depth_planes_m=c.base.DEPTH.tolist(),
        rotations='zero',training_changed=False,model_type='NMF basis projections,14runs x64units',
        macaque_prior='bottom33 azimuth-only continuous KDE,sigma10degrees; uniform-solid-angle elevation',
        FI_tuning_sigma_deg=7.5,primary_width='existing preferred-elevation FWHM',
        control_width='fixed0elevation FWHM with circular-spline argmax',
        comparison_groups='fixed at4m/s per unit; forward/backward and lateral +/-30degree sectors'),indent=2))
    all_data={}
    for frontend,source in SOURCES.items():
        with np.load(source/'models/NormUniformFlow/evaluation.npz') as z:
            native=z['native_headings'];dense=z['dense_headings'];az=z['az_vals'];el=z['el_vals']
        weights={}
        for _,key,_ in SPECS:
            files=sorted((source/'models'/key).glob('nmf_run_[0-9][0-9].npz'));assert len(files)==14
            weights[key]=np.vstack([np.load(p)['W'] for p in files])
        all_data[frontend]={}
        for speed in SPEEDS:
            results=calculate(frontend,speed,weights,native,dense,az,el);all_data[frontend][speed]=results
            if speed in EXAMPLES:full_figure(frontend,speed,results,dense,az,el)
            (OUT/'STATUS.json').write_text(json.dumps(dict(frontend=frontend,speed=speed,state='evaluating')))
            print('EVALUATED',frontend,speed,flush=True)
    table=summarize(all_data)
    (OUT/'METHODS_AND_CAPTION.txt').write_text('TRANSLATION-SPEED CONTROL\n\nAll fitted weights are held fixed. Eight evaluation speeds0.125,0.25,0.5,1,2,4,8,16m/s use the same headings,90degree pinhole,depth planes2,4,8,16,32m,and zero rotation. Slow/medium/fast figures use0.5/4/16m/s. Both old image-velocity MT and calibrated retinal-tangent MT are evaluated with their own matched saved14x64 NMF ensembles; old weights are never applied to calibrated inputs. All four models,including the current bottom33 azimuth-only continuous-PDF macaque model,are included. The training range was3-6m/s; extreme speeds are extrapolation/sensitivity tests rather than evidence of learned generalization.\n\nEach speed uses native26vector-sum preferences,the existing preferred-elevation circularFWHM estimator,and7.5degree Gaussian tuning smoothing for FI. Standard tuning figures show0/45cosineRDMs with a shared within-model scale and FI at-45/0/+45 with one common within-population maximum. Raw responses/FI/widths and MT inputs are exported.\n\nA second width estimate is measured strictly at0elevation and assigned a circular-spline argmax preferred azimuth. In both summary plots,forward/backward versus lateral unit groups are FROZEN using each unit\'s4m/s preference (+/-30degree sectors); moving preferred angles therefore do not reassign units across speeds. Undefined widths remain NaN and valid counts are reported; no outlier runs or units are discarded. Bands are2000training-run cluster bootstraps conditional on the one fitted training dataset. The baseline4m/s responses are checked against the saved evaluation responses. Pure translation flow linearity with speed is independently checked. Blue shading marks the3-6m/s training range. These are fixed-weight tests,not retraining at each speed.\n')
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(speeds=SPEEDS,frontends=list(SOURCES),models=4,
        n_units_per_model=896,retraining=False,representative_tuning_figures=6,width_summary_figures=2,
        baseline_reprojection_verified=True,flow_speed_linearity_verified=True),indent=2))


if __name__=='__main__':
    with threadpool_limits(2):main()
