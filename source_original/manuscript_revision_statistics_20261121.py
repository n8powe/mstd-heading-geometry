#!/usr/bin/env python3
"""Unit-bootstrap model comparisons and provenance audit for the manuscript revision."""
from __future__ import annotations
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/mstd-revision-20261121')
import json,pickle,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr,rankdata
from scipy.spatial.transform import Rotation
from scipy.io import loadmat
from threadpoolctl import threadpool_limits
import reworked_manuscript_figures as rw
from real_mstd_fi_forward_backward_stats import fisher_unit_contributions
from stimulus_space_2d_flow_mt_model_real_mstd import load_real_mstd,robust_outlier_keep
from gu2010_mstd_widths_publication import read_simple_xlsx

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'manuscript_figure_updates_20261121'
TABLE=OUT/'tables';CACHE=OUT/'source_data';PUB=rw.PUB
MODELS=[('Macaque','MacaqueFlow'),('Uniform-L2','NormUniformFlow'),('Uniform','UnnormUniformFlow'),('Noise','NoiseFlow')]
B=2000
RNG=np.random.default_rng(20261121)

def rho(a,b):
    good=np.isfinite(a)&np.isfinite(b)
    return float(spearmanr(np.asarray(a)[good],np.asarray(b)[good]).statistic) if good.sum()>3 else np.nan

def interval(x):return tuple(np.nanpercentile(x,[2.5,97.5]))

def multiplicities(n):return RNG.multinomial(n,np.full(n,1/n),size=B).astype(float)

def width_curve(frame,counts):
    az=frame.PD_az_plot_deg.to_numpy(float)%360;y=frame.FWHM_width_deg.to_numpy(float)
    good=np.isfinite(az)&np.isfinite(y);centers=np.arange(0,360,10)
    windows=np.abs((az[:,None]-centers[None,:]+180)%360-180)<=22.5
    windows &= good[:,None]
    den=counts@windows.astype(float);num=counts@(np.nan_to_num(y)[:,None]*windows)
    out=num/np.maximum(den,1);out[den<6]=np.nan
    return out

def weighted_rdm_vectors(ring,counts):
    """One cosine RDM per unit-resampled population, with no z-scoring."""
    outer=np.einsum('in,jn->nij',ring,ring,optimize=False).reshape(ring.shape[1],-1)
    dot=(counts@outer).reshape(len(counts),len(ring),len(ring))
    diagonal=np.diagonal(dot,axis1=1,axis2=2)
    denom=np.sqrt(np.maximum(diagonal[:,:,None]*diagonal[:,None,:],1e-30))
    D=1-np.clip(dot/denom,-1,1)
    ii,jj=np.triu_indices(len(ring),1)
    return D[:,ii,jj]

def population(key):
    z=rw.load_fisher_summary(PUB,key)
    return {k:np.asarray(v) for k,v in z.items()}

def fi_contributions(z,noise):
    return fisher_unit_contributions(z['X'],z['az_vals'],z['el_vals'],noise_model=noise,
        fano=1.,rate_floor_abs=1e-9,rate_floor_frac=.02,rectify_for_fi=False,
        tuning_smooth_sigma_deg=7.5)['F_azimuth']

def fi_ratios(z,unit_fi,counts):
    az=z['az_vals'];els=z['el_vals'];i0=np.argmin(abs(els));i45=np.argmin(abs(els-45))
    curves=np.einsum('bn,ean->bea',counts,unit_fi,optimize=False)
    fw=abs((az-90+180)%360-180)<=45;bw=abs((az-270+180)%360-180)<=45
    return dict(peak_FI_0_over_45=curves[:,i0].max(1)/curves[:,i45].max(1),
                forward_backward_FI_window45=curves[:,i0,fw].mean(1)/curves[:,i0,bw].mean(1),
                forward_backward_FI_exact=curves[:,i0,np.argmin(abs(az-90))]/curves[:,i0,np.argmin(abs(az-270))])

def comparisons():
    print('Preparing matched-grid unit bootstraps...',flush=True)
    real=population('RealMSTd');ra,re,_,ids=load_real_mstd(ROOT/'common_run_scripts/all_neurons_mstd.csv')
    frames=rw.load_frames(['RealMSTd']+[key for _,key in MODELS])
    real_frame=frames['RealMSTd'];real_frame=real_frame[real_frame.NeuronID.astype(str).isin(set(map(str,ids)))].copy()
    real_counts=multiplicities(real['X'].shape[1]);real_w_counts=multiplicities(len(real_frame))
    real_width=width_curve(real_frame,np.vstack([np.ones(len(real_frame)),real_w_counts]))
    real_cube=real['X'].reshape(len(real['el_vals']),len(real['az_vals']),-1)
    real_rdms={e:weighted_rdm_vectors(real_cube[np.argmin(abs(real['el_vals']-e))],
                  np.vstack([np.ones(real['X'].shape[1]),real_counts])) for e in [0,45]}
    real_fi={noise:fi_ratios(real,fi_contributions(real,noise),
               np.vstack([np.ones(real['X'].shape[1]),real_counts])) for noise in ['const','poisson']}
    rows=[];boot_arrays={}
    def add(model,metric,point,boots,nmodel,nreal,reference=np.nan,difference=None,noise='not applicable'):
        lo,hi=interval(boots)
        row=dict(model=model,metric=metric,estimate=point,ci_low=lo,ci_high=hi,
                 data_reference=reference,n_model=nmodel,n_data=nreal,n_boot=B,noise_model=noise)
        if difference is not None:
            row.update(model_minus_data=point-reference,difference_ci_low=interval(difference)[0],difference_ci_high=interval(difference)[1])
        rows.append(row);boot_arrays[model.replace('-','_')+'__'+metric+'__'+noise]=boots
    for name,key in MODELS:
        z=population(key);n=z['X'].shape[1];counts=multiplicities(n)
        frame=frames[key];wc=width_curve(frame,np.vstack([np.ones(len(frame)),multiplicities(len(frame))]))
        boot=np.array([rho(x,y) for x,y in zip(wc[1:],real_width[1:])])
        add(name,'width_curve_spearman',rho(wc[0],real_width[0]),boot,len(frame),len(real_frame))
        cube=z['X'].reshape(len(z['el_vals']),len(z['az_vals']),-1)
        for e in [0,45]:
            D=weighted_rdm_vectors(cube[np.argmin(abs(z['el_vals']-e))],np.vstack([np.ones(n),counts]))
            boot=np.array([rho(x,y) for x,y in zip(D[1:],real_rdms[e][1:])])
            add(name,f'cosine_RDM_spearman_el{e}',rho(D[0],real_rdms[e][0]),boot,n,real['X'].shape[1])
        for noise in ['const','poisson']:
            contrib=fi_contributions(z,noise);ratios=fi_ratios(z,contrib,np.vstack([np.ones(n),counts]))
            if noise=='const':
                error=np.max(abs(contrib.sum(2)-z['F_azimuth']))
                print(name,'FI cache maximum absolute difference',error,flush=True)
            for metric,values in ratios.items():
                ref=real_fi[noise][metric]
                add(name,metric,values[0],values[1:],n,real['X'].shape[1],ref[0],values[1:]-ref[1:],noise)
        print('Completed',name,flush=True)
    for noise in ['const','poisson']:
        for metric,values in real_fi[noise].items():
            add('MSTd 2006',metric,values[0],values[1:],real['X'].shape[1],real['X'].shape[1],values[0],noise=noise)
    pd.DataFrame(rows).to_csv(TABLE/'model_data_unit_bootstrap_comparisons.csv',index=False)
    np.savez_compressed(CACHE/'model_data_bootstrap_distributions.npz',**boot_arrays)
    # Literal per-elevation peak ratios in the displayed shared-normalization FI panels.
    firows=[]
    for name,key in [('MSTd 2006','RealMSTd')]+MODELS:
        z=population(key);i0=np.argmin(abs(z['el_vals']));max0=z['F_azimuth'][i0].max()
        for e in [-45,0,45]:
            f=z['F_azimuth'][np.argmin(abs(z['el_vals']-e))]
            firows.append(dict(population=name,elevation=e,peak_raw=f.max(),mean_raw=f.mean(),
                               peak_0_over_elevation=max0/f.max(),n_units=z['X'].shape[1]))
    pd.DataFrame(firows).to_csv(TABLE/'displayed_FI_elevation_ratios.csv',index=False)

def dataset_audit():
    path=ROOT/'common_run_scripts/all_neurons_mstd.csv';d=pd.read_csv(path);d=d[d.stim_label.str.upper()=='VISUAL'].copy()
    d['azimuth']=d.azimuth%360
    pivot=d.pivot_table(index=['elevation','azimuth'],columns='neuron_id',values='spike_rate',aggfunc='mean').sort_index()
    complete=np.isfinite(pivot).all(0);eligible=pivot.loc[:,complete]
    kept=np.ones(eligible.shape[1],bool);reasons={str(k):[] for k in pivot.columns}
    for k in pivot.columns[~complete]:reasons[str(k)].append('incomplete 26-heading grid')
    for el in np.unique(pivot.index.get_level_values(0)):
        peaks=eligible.xs(el,level=0).max(0).to_numpy()
        mask=robust_outlier_keep(peaks,k=6);kept &= mask
        for k in eligible.columns[~mask]:reasons[str(k)].append(f'absolute robust-z peak > 6 at elevation {el:g}')
    rows=[dict(neuron_id=k,kept_for_FI_geometry=not bool(v),reason='; '.join(v)) for k,v in reasons.items()]
    pd.DataFrame(rows).to_csv(TABLE/'gu2006_unit_inclusion_audit.csv',index=False)
    x=read_simple_xlsx(ROOT/'Gu_2010_Fig4D.xlsx');values=x.to_numpy(float)
    valid=np.isfinite(values[:,0])&(np.isfinite(values[:,1:]).sum(1)==1)
    assert valid.sum()==882
    converted=pd.DataFrame(dict(gu_preferred_direction_deg=values[valid,0],
        preferred_azimuth_deg=(90-values[valid,0])%360,
        tuning_width_deg=np.nansum(values[valid,1:],axis=1)))
    converted.to_csv(CACHE/'gu2010_fig4D_verified_882_neurons.csv',index=False)
    metadata=pickle.load((PUB/'head_movement_distributions.pkl').open('rb'))['metadata']
    batch=[]
    for b in metadata['batches_loaded']:
        coords=loadmat(ROOT/'MonkeyHeadingAnalysis/OMS_Dataset'/b/'coords_3D.mat')['coords']
        batch.append(dict(batch=b,n_coordinate_rows=len(coords),n_labeled_3d_frames=len(coords)//13,
                          n_distinct_frame_ids=len(np.unique(coords[:,0]))))
    pd.DataFrame(batch).to_csv(TABLE/'macaque_heading_frame_counts_by_batch.csv',index=False)
    metadata.update(n_raw_labeled_frames=sum(r['n_labeled_3d_frames'] for r in batch),
        monkey_count_in_export='not stored; six batches do not establish six animals',
        study_reference='Bala et al. 2020, Nature Communications 11:4560; full study n=4, batch-to-animal mapping unverified')
    (TABLE/'macaque_heading_provenance.json').write_text(json.dumps(metadata,indent=2)+'\n')
    book=[dict(dataset='Gu 2006 visual source',n=int(d.neuron_id.nunique()),selection='all visual source neurons'),
          dict(dataset='Gu 2006 preference/width panels',n=255,selection='width-summary export, pole-duplicated vector-sum preference'),
          dict(dataset='Gu 2006 FI/geometry',n=int(kept.sum()),selection='complete native sphere plus robust peak filter at every elevation'),
          dict(dataset='Gu 2010 Fig4D workbook',n=int(valid.sum()),selection='one finite preference and exactly one width per row; two width columns pooled'),
          dict(dataset='Gu 2010 visual-only 1D',n=485,selection='available extracted files; >=6/8 cardinal azimuths and peak MAD <=6; no additional significance filter'),
          dict(dataset='Methods N=254',n=254,selection='unreconciled historical number; not a current canonical export'),
          dict(dataset='Fig3 moving heading samples',n=metadata['n_moving_samples'],selection='valid head-frame velocities, speed >0.05 m/s')]
    pd.DataFrame(book).to_csv(TABLE/'dataset_bookkeeping.csv',index=False)

def centroid_checks():
    path=PUB/'centroid_source_data_exports/neural_responses/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz'
    z=np.load(path,allow_pickle=True);az=z['stim_azimuth_deg'];el=z['stim_elevation_deg'];T=np.column_stack([np.cos(np.deg2rad(el))*np.cos(np.deg2rad(az)),np.cos(np.deg2rad(el))*np.sin(np.deg2rad(az)),np.sin(np.deg2rad(el))])
    X=z['response_hz'];X=X-X.min(0)
    P=np.einsum('sn,sd->nd',X,T,optimize=False);P/=np.linalg.norm(P,axis=1,keepdims=True)
    frame=pd.read_csv(PUB/'geometry_revision/panel_data/fig7_v2_panels_i_k.csv');frame=frame[(frame.dataset=='MSTd 2006')&(frame.condition=='MSTd 2006 unweighted')]
    target=frame.flow_centroid_distance.to_numpy();density=np.exp(4*np.einsum('sd,nd->sn',T,P,optimize=False)**2).mean(1)
    assert np.allclose(density,frame.density,rtol=1e-8)
    counts=multiplicities(len(P));kernel=np.exp(4*np.einsum('sd,nd->sn',T,P,optimize=False)**2)
    db=(counts@kernel.T)/len(P)
    Q=Rotation.random(5000,random_state=20261121).as_matrix();null=[]
    for i in range(0,len(Q),50):
        rotated_targets=np.einsum('sd,rdk->rsk',T,Q[i:i+50],optimize=False)
        dots=np.einsum('rsd,nd->rsn',rotated_targets,P,optimize=False)
        null.append(np.exp(4*dots*dots).mean(2))
    null=np.concatenate(null)
    rows=[]
    # Antipodal symmetries imply exact rank ties. Suppress ~1e-14 floating-point
    # differences so a platform's matrix arithmetic cannot break those ties.
    def centroid_rho(a,b):return rho(np.round(a,10),np.round(b,10))
    for name,mask in [('all_26',np.ones(len(T),bool)),('no_poles_24',abs(el)<90)]:
        obs=centroid_rho(density[mask],target[mask]);boots=np.array([centroid_rho(d[mask],target[mask]) for d in db]);nr=np.array([centroid_rho(d[mask],target[mask]) for d in null])
        rows.append(dict(condition=name,n_heading_locations=int(mask.sum()),n_unique_antipodal_axes=int(mask.sum()/2),
            n_neurons=len(P),spearman_rho=obs,ci_low=interval(boots)[0],ci_high=interval(boots)[1],
            rotation_p_one_sided=(1+(nr>=obs).sum())/(1+len(nr)),n_rotations=len(nr),kappa=4))
    pd.DataFrame(rows).to_csv(TABLE/'centroid_density_with_without_poles.csv',index=False)
    np.savez_compressed(CACHE/'centroid_density_rotation_and_bootstrap.npz',density_bootstrap=db,rotation_null_density=null)
    c=rw.mstd_centroid_distance_curves(population('RealMSTd'))
    stats=[]
    for e,t in c.groupby('elevation_deg'):
        stats.append(dict(elevation=e,n_units=int(t.n_units.iloc[0]),n_azimuths=len(t),
            distance_min=t.centroid_distance.min(),distance_max=t.centroid_distance.max(),
            distance_range=t.centroid_distance.max()-t.centroid_distance.min(),
            relative_range=t.relative_centroid_distance.max()-t.relative_centroid_distance.min()))
    pd.DataFrame(stats).to_csv(TABLE/'figure2_centroid_ranges.csv',index=False)
    z=population('RealMSTd');az,els,D,D0,D45,*_=rw.joint_ring_geometry(z,elevations=(0.,45.),fit_elevations=(0.,45.))
    ix=np.triu_indices_from(D0,1);a=D0[ix];b=D45[ix]
    pd.DataFrame([dict(n_units=246,rdm_spearman=rho(a,b),raw_euclidean_upper_triangle_distance=np.linalg.norm(a-b),
        mean_cosine_distance_el0=a.mean(),mean_cosine_distance_el45=b.mean(),
        max_cosine_distance_el0=a.max(),max_cosine_distance_el45=b.max())]).to_csv(TABLE/'figure2_elevation_RDM_difference.csv',index=False)

def main():
    TABLE.mkdir(parents=True,exist_ok=True);CACHE.mkdir(exist_ok=True)
    with threadpool_limits(1):
        dataset_audit();comparisons();centroid_checks()
    (OUT/'statistical_analysis_settings.json').write_text(json.dumps(dict(n_unit_bootstraps=B,seed=20261121,
        width_window_deg=45,width_stride_deg=10,width_min_units=6,FI_smoothing_sigma_deg=7.5,
        FI_primary_noise='const',FI_sensitivity_noise='poisson with 2% per-unit peak floor',
        RDM='raw non-z-scored cosine; common 15-degree azimuth grid; independent population unit bootstraps',
        confidence_intervals='percentile 95%; conditional on fitted model instances; model units are not independent training runs'),indent=2)+'\n')
    print('All statistics saved:',OUT,flush=True)

if __name__=='__main__':main()
