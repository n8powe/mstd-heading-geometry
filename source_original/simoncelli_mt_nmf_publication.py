#!/usr/bin/env python3
"""Retrain the supplied Simoncelli/Heeger-inspired MT approximation with two priors."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

import mean_population_activity_with_mt_panels as style
from combined_pd_widths_publication import (
    preferred_directions_poledup, circular_running_mean, build_pole_duplicated_stim,
)
from figure5_tuning_space_models_basis_normalized import fisher_dict_from_response
from figure5_tuning_space_models_with_uniform_l2_20260919 import circular_spline_argmax_azimuth
from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix
from widths_only_from_csv_preferredel_or_fixedel_with_inputG import fwhm_beyeler_style


ROOT=Path(__file__).resolve().parent.parent
SOURCE=ROOT/"mst_methods_compare_simoncelli_scaled.py"
OUT=style.OUT/"simoncelli_mt_nmf_uniform_l2_macaque_20261018"
PRIOR=style.PUB/"head_movement_distributions.npz"
AZ=np.arange(0.,360.,15.)
EL=np.array([-90.,-45.,0.,45.,90.])
STIM=np.array([(a,e) for e in EL for a in AZ])
SPECS=[("Uniform-L2","Uniform-L2","#1B9E77"),
       ("Macaque","Macaque statistics","#D95F02")]
MT_CONFIG=dict(num_dirs=24,speeds=[.5,1,2,4,8,16],norm_mode="l2_global",
               local_sigma_px=1.,dir_gain=3.,sigma_log=.9,speed_offset=.05,opponency=False)


def load_pipeline():
    spec=importlib.util.spec_from_file_location("simoncelli_source",SOURCE)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def save(fig,stem):
    for ext in ["png","pdf","svg"]:
        fig.savefig(OUT/f"{stem}.{ext}",dpi=300 if ext=="png" else None,
                    bbox_inches="tight",pad_inches=.1)
    plt.close(fig)


def verify_convention(pipe):
    y,x=np.mgrid[:15,:15]
    scores={}
    for a in [90,270]:
        flow=pipe.generate_optic_flow(pipe.az_el_to_vector(a,0,4),np.zeros(3))
        scores[str(a)]=float(np.sum(flow[...,0]*(x-7.5)+flow[...,1]*(y-7.5)))
    if not (scores["90"]>0 and scores["270"]<0):
        raise ValueError(f"Heading convention check failed: {scores}")
    return scores


def evaluation(pipe,mt):
    path=OUT/"evaluation_mt.npz"
    if path.exists():
        with np.load(path) as z:
            return z["X"]
    X=np.array([mt(pipe.generate_optic_flow(pipe.az_el_to_vector(a,e,4),np.zeros(3))).ravel()
                for a,e in STIM])
    np.testing.assert_allclose(np.linalg.norm(X,axis=1),1,atol=1e-10)
    assert X.shape==(120,32400)
    np.savez_compressed(path,X=X,stimulus_grid=STIM,azimuth_deg=AZ,elevation_deg=EL)
    return X


def training_data(pipe,mt,key,n,seed):
    path=OUT/key/"training_mt.npy"
    if path.exists():
        return np.load(path,mmap_mode="r")
    rng=np.random.default_rng(seed)
    if key=="Uniform-L2":
        az=rng.uniform(0,360,n)
        el=rng.uniform(-89,89,n)
    else:
        with np.load(PRIOR) as z:
            mass=z["joint_probability_mass"].astype(float)
            ac=z["joint_by_speed_az_bin_centers"].astype(float)
            ec=z["joint_by_speed_el_bin_centers"].astype(float)
        if mass.shape!=(len(ac),len(ec)) or np.any(mass<0):
            raise ValueError("Invalid macaque heading-prior axis order or probabilities")
        ai,ei=np.unravel_index(rng.choice(mass.size,n,p=mass.ravel()/mass.sum()),mass.shape)
        az=(ac[ai]+rng.uniform(-2.5,2.5,n))%360
        el=np.clip(ec[ei]+rng.uniform(-2.5,2.5,n),-89,89)
        np.savez_compressed(OUT/key/"heading_prior.npz",probability_mass=mass,
                            azimuth_centers=ac,elevation_centers=ec,source=str(PRIOR))
    # Identical nuisance distributions in both conditions; only heading priors differ.
    mag=rng.uniform(3,6,n)
    rotation=rng.uniform(-.1,.1,(n,3))
    X=np.lib.format.open_memmap(path,mode="w+",dtype=np.float64,shape=(n,32400))
    for j,(a,e,m,w) in enumerate(zip(az,el,mag,rotation)):
        X[j]=mt(pipe.generate_optic_flow(pipe.az_el_to_vector(a,e,m),w)).ravel()
        if (j+1)%1000==0:
            X.flush()
            print(f"{key}: generated {j+1}/{n} full-dimensional MT samples",flush=True)
    X.flush()
    np.testing.assert_allclose(np.linalg.norm(X,axis=1),1,atol=1e-10)
    pd.DataFrame(dict(azimuth_deg=az,elevation_deg=el,translation_magnitude=mag,
                      rotation_x=rotation[:,0],rotation_y=rotation[:,1],rotation_z=rotation[:,2])).to_csv(
                          OUT/key/"training_stimuli.csv",index=False)
    (OUT/key/"training_complete.txt").write_text("All training samples validated.\n")
    return X


def train_population(pipe,mt,X_eval,key,args):
    directory=OUT/key
    directory.mkdir(exist_ok=True)
    if (directory/"training_mt.npy").exists() and not (directory/"training_complete.txt").exists():
        raise RuntimeError("Incomplete training cache; inspect before restarting")
    X=training_data(pipe,mt,key,args.samples,args.seed)
    weights=[]
    responses=[]
    logs=[]
    for run in range(args.runs):
        path=directory/f"nmf_run_{run+1:02d}.npz"
        if path.exists():
            with np.load(path) as z:
                W,R,log=z["W"],z["response"],json.loads(str(z["metadata"]))
        else:
            print(f"{key}: training run {run+1}/{args.runs}, {X.shape}, original Frobenius/CD solver",flush=True)
            start=time.monotonic()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fit=pipe.fit_method_nmf(X,64,12+run,args.max_iter,beta_loss="frobenius")
            W=fit["rays"]
            with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
                R=X_eval@W.T
            if not np.isfinite(R).all() or not np.isfinite(W).all() or W.min()<0:
                raise ValueError("Invalid NMF weights or projections")
            log=dict(run=run+1,seed=12+run,iterations=int(fit["model"].n_iter_),
                     reconstruction_error=float(fit["model"].reconstruction_err_),
                     seconds=time.monotonic()-start,
                     warnings=" | ".join(dict.fromkeys(str(w.message) for w in caught)))
            np.savez_compressed(path,W=W,response=R,training_coefficients=fit["coef_train"],
                                metadata=json.dumps(log))
            print(f"{key}: finished run {run+1}, {log['iterations']} iterations, {log['seconds']:.1f}s",flush=True)
            del fit
        weights.append(W)
        responses.append(R)
        log["relative_reconstruction_error"]=log["reconstruction_error"]/np.sqrt(args.samples)
        log["iteration_limit_reached"]="Maximum number of iterations" in log["warnings"]
        logs.append(dict(condition=key,**log))
    R=np.hstack(responses)
    np.savez_compressed(directory/"population.npz",W=np.vstack(weights),response=R,
                        azimuth_deg=AZ,elevation_deg=EL,stimulus_grid=STIM,
                        run_id=np.repeat(np.arange(1,args.runs+1),64))
    pd.DataFrame(logs).to_csv(directory/"training_log.csv",index=False)
    return R,logs


def summaries(R,key):
    # Eq. 7 on the native 26 headings, using the established pole-duplication correction.
    native=np.array([i for i,(a,e) in enumerate(STIM)
                     if (abs(e)==90 and a==0) or (abs(e)!=90 and a%45==0)])
    assert len(native)==26
    pd_az,pd_el=preferred_directions_poledup(STIM[native],R[native],baseline_subtract="none")
    duplicate_stim,duplicate_R=build_pole_duplicated_stim(STIM[native],R[native])
    angles=np.deg2rad(duplicate_stim)
    directions=np.column_stack([np.cos(angles[:,1])*np.cos(angles[:,0]),
                                -np.sin(angles[:,1]),
                                np.cos(angles[:,1])*np.sin(angles[:,0])])
    resultant=np.linalg.norm(np.einsum("si,sn->in",directions,duplicate_R),axis=0)
    response_mass=duplicate_R.sum(axis=0)
    defined=(response_mass>0)&(resultant>1e-12*response_mass)
    pd_az[~defined]=np.nan
    pd_el[~defined]=np.nan
    ring=R.reshape(len(EL),len(AZ),-1)[2]
    ring_vector=np.sum(np.exp(1j*np.deg2rad(AZ))[:,None]*ring,axis=0)
    ring_pref=np.rad2deg(np.angle(ring_vector))%360
    peak,_=circular_spline_argmax_azimuth(AZ,ring)
    widths=fwhm_beyeler_style(STIM,R,width_method="fixed_el",fixed_elevation=0.,
                             fine_deg=.5,rectify=True,use_baseline=True,baseline_mode="p10",
                             baseline_pct=10.,min_dynamic_range=1e-3)
    frame=pd.DataFrame(dict(unit_index=np.arange(R.shape[1]),PD_az_plot_deg=pd_az,
                            PD_el_plot_deg=pd_el,FWHM_width_deg=widths,preference_defined=defined,
                            ring_vector_sum_azimuth_deg=ring_pref,
                            ring_spline_argmax_azimuth_deg=peak))
    frame.to_csv(OUT/key/"tuning_summary.csv",index=False)
    fisher=fisher_dict_from_response(R,AZ,EL)
    poisson=fisher_maps_from_matrix(R,AZ,EL,noise_model="poisson",fano=1.,
                                    rate_floor_abs=1e-9,rate_floor_frac=.02,
                                    rectify_for_fi=False,tuning_smooth_sigma_deg=7.5)
    cube=R.reshape(len(EL),len(AZ),-1)
    rdms=np.array([squareform(pdist(c,metric="cosine")) for c in cube])
    np.savez_compressed(OUT/key/"analysis_source.npz",response=R,stimulus_grid=STIM,
                        native_26_indices=native,preferred_azimuth_deg=pd_az,
                        preferred_elevation_deg=pd_el,width_deg=widths,
                        cosine_rdms=rdms,fisher_constant_variance=fisher["F_azimuth"],
                        fisher_poisson=poisson["F_azimuth"],azimuth_deg=AZ,elevation_deg=EL)
    return dict(frame=frame,rdms=rdms,fisher=fisher["F_azimuth"],poisson=poisson["F_azimuth"])


def panels(axs,data,label,color,poisson=False):
    frame=data["frame"]
    edges=np.arange(0,361,20.)
    counts,_=np.histogram(frame.PD_az_plot_deg%360,bins=edges)
    axs[0].bar(edges[:-1],100*counts/len(frame),width=20,align="edge",color=color,
                edgecolor="white",linewidth=.6)
    axs[0].set(title="Preferred heading distribution",ylabel="Units (%)",
                xlabel="Preferred azimuth (deg)")
    widths=frame.FWHM_width_deg.to_numpy()
    ok=np.isfinite(widths)
    axs[1].scatter(frame.PD_az_plot_deg[ok],widths[ok],s=30,color=color,alpha=.5,
                   edgecolor="white",linewidth=.3,rasterized=True)
    cx,mean,_=circular_running_mean(frame.PD_az_plot_deg,widths,step_deg=5,window_deg=27,min_n=6)
    axs[1].plot(cx,mean,color="black",lw=2.5)
    axs[1].set(title="Tuning widths",xlabel="Preferred azimuth (deg)",ylabel="FWHM (deg)")
    fi=data["poisson"] if poisson else data["fisher"]
    scale=fi[1:4].max()
    for j,(e,c) in enumerate([(-45,"#7B61A8"),(0,"#222222"),(45,"#199E92")],start=1):
        axs[2].plot(*style.closed_curve(AZ,fi[j]/scale),color=c,label=f"{e:g} deg",lw=2.8)
    axs[2].set(title="Fisher information" if poisson else "Fisher metric",
                ylabel="Normalized value",xlabel="Azimuth (deg)",ylim=(0,1.28))
    axs[2].legend(loc="upper center",ncol=3,frameon=False,fontsize=10,
                   handlelength=1.2,columnspacing=.8)
    im=axs[3].imshow(data["rdms"][2],origin="lower",extent=(-7.5,352.5,-7.5,352.5),
                     cmap="YlGnBu",vmin=0,vmax=float(data["rdms"][2].max()),aspect="equal")
    axs[3].set(title="RDM at 0 deg elevation",xlabel="Azimuth (deg)",ylabel="Azimuth (deg)",
                xticks=[0,90,180,270],yticks=[0,90,180,270])
    cax=axs[3].inset_axes([1.04,0,.04,1])
    cb=axs[3].figure.colorbar(im,cax=cax)
    maximum=float(data["rdms"][2].max())
    cb.set_ticks([0,maximum/2,maximum])
    cb.set_ticklabels(["0",f"{maximum/2:.2f}",f"{maximum:.2f}"])
    cb.set_label("Cosine distance")
    cb.outline.set_visible(False)
    for ax in axs[:3]:
        ax.set_xlim(0,360)
        ax.set_xticks([0,90,180,270,360])
    for ax in axs:
        style.style_axis(ax)
    axs[0].text(-.25,.5,label,rotation=90,ha="center",va="center",fontsize=17,
                 transform=axs[0].transAxes)


def figures(data):
    style.setup_style()
    for poisson in [False,True]:
        fig,axes=plt.subplots(2,4,figsize=(24,10.8))
        fig.subplots_adjust(left=.075,right=.96,bottom=.09,top=.93,wspace=.68,hspace=.60)
        for row,(key,label,color) in enumerate(SPECS):
            panels(axes[row],data[key],label,color,poisson)
            for col,ax in enumerate(axes[row]):
                style.panel(ax,chr(65+row*4+col),x=-.15,y=1.16)
        save(fig,"simoncelli_mt_nmf_tuning_summary"+("_poisson" if poisson else ""))
    fig,axes=plt.subplots(1,2,figsize=(13,4.7),sharey=True)
    fig.subplots_adjust(left=.08,right=.97,bottom=.18,top=.87,wspace=.35)
    for ax,(key,label,color) in zip(axes,SPECS):
        df=pd.read_csv(OUT/key/"training_stimuli.csv")
        ax.hist(df.azimuth_deg,bins=np.arange(0,361,15),weights=np.ones(len(df))*100/len(df),
                 color=color,edgecolor="white",lw=.5)
        ax.set(title=label,xlabel="Training azimuth (deg)",xlim=(0,360),xticks=[0,90,180,270,360])
        style.style_axis(ax)
    axes[0].set_ylabel("Training samples (%)")
    save(fig,"simoncelli_mt_nmf_training_heading_distributions")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=int,default=14)
    parser.add_argument("--samples",type=int,default=6000)
    parser.add_argument("--max-iter",type=int,default=800)
    parser.add_argument("--seed",type=int,default=20261018)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    pipe=load_pipeline()
    config=dict(vars(args),mt=MT_CONFIG,source=str(SOURCE),
                source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                prior_sha256=hashlib.sha256(PRIOR.read_bytes()).hexdigest(),
                solver="original Frobenius/CD",nmf_tol=1e-4,components_per_run=64,
                basis_normalization="none; original components",response="X_MT @ components.T",
                forward_expansion_scores=verify_convention(pipe))
    manifest=OUT/"configuration.json"
    if manifest.exists() and json.loads(manifest.read_text())!=config:
        raise ValueError("Configuration differs from existing checkpoints")
    manifest.write_text(json.dumps(config,indent=2)+"\n")
    mt=pipe.SimoncelliHeegerApproxMTModel(**MT_CONFIG)
    X_eval=evaluation(pipe,mt)
    data={}
    logs=[]
    for key,_,_ in SPECS:
        response,run_logs=train_population(pipe,mt,X_eval,key,args)
        data[key]=summaries(response,key)
        logs.extend(run_logs)
    pd.DataFrame(logs).to_csv(OUT/"all_training_runs.csv",index=False)
    pd.DataFrame([dict(condition=key,n_units=len(d["frame"]),
                       defined_preferences=int(d["frame"].preference_defined.sum()),
                       valid_widths=int(d["frame"].FWHM_width_deg.notna().sum()),
                       mean_width_deg=float(d["frame"].FWHM_width_deg.mean()),
                       median_width_deg=float(d["frame"].FWHM_width_deg.median()),
                       rdm0_max=float(d["rdms"][2].max())) for key,d in data.items()]).to_csv(
                           OUT/"population_summary.csv",index=False)
    figures(data)
    (OUT/"README.md").write_text(
        "# Simoncelli/Heeger-inspired approximate MT -> NMF\n\n"
        f"Original source: `{SOURCE}`. No original scripts or previous results were modified. "
        "This is the supplied flow-based approximation, not a full spatiotemporal implementation "
        "of Simoncelli and Heeger (1996). Settings and source hashes are in configuration.json.\n\n"
        f"Each condition uses {args.samples} training examples and {args.runs} independent NMF "
        "fits with 64 components (seeds 12 onward), in the full 32,400-dimensional MT space "
        "(15x15 pixels, 24 directions, 6 speeds). The original Frobenius coordinate-descent "
        f"solver, random initialization, tol=1e-4, max_iter={args.max_iter}, and zero penalties "
        "are retained. This solver differs from the MU solver in some Beyeler retraining runs. "
        "All runs are retained; iterations, warnings, and reconstruction errors are recorded. "
        "Weights are not post-normalized. Responses are projections onto learned basis vectors, "
        "not reconstruction coefficients. Coefficients are saved for audit.\n\n"
        "Both conditions use global per-stimulus MT L2 normalization. Uniform-L2 samples azimuth "
        "uniformly in [0,360) and elevation uniformly in [-89,89], matching the source's legacy "
        "angle-uniform distribution (NOT equal-area spherical sampling). Macaque statistics "
        "sample the paired empirical azimuth/elevation joint probability mass from "
        "head_movement_distributions.npz, with within-5-degree-bin jitter and elevation clipped "
        "to [-89,89]. Both use translation magnitude U(3,6) and all three rotation components "
        "U(-0.1,0.1). No speed-heading correlation is introduced. The source's camera/grid "
        "is preserved; no claim is made that its focal-length-16 grid spans 90 degrees. "
        "Azimuth 90 is verified to produce expansion and 270 contraction.\n\n"
        "Evaluation is deterministic translation magnitude 4, zero rotation, 24 azimuths at "
        "15-degree spacing and elevations -90,-45,0,45,90. Preferred directions use the existing "
        "activity-weighted 3D vector sum on the native 26-heading subset (8 azimuths per "
        "nonpole ring, 2 poles), with the established pole-duplication correction and no "
        "baseline subtraction. The histogram is the azimuth marginal of these preferences, "
        "not a zero-elevation ring-only vector sum. Ring vector-sum and periodic-spline "
        "argmax preferences are also saved in tuning_summary.csv.\n\n"
        "Widths use the shared fixed-zero-elevation circular FWHM implementation, 0.5-degree "
        "interpolation, p10 baseline subtraction, and dynamic-range threshold 1e-3; the scatter "
        "x coordinate is vector-sum preferred azimuth. The black line is a 27-degree running "
        "mean. Missing widths are retained as NaN, not silently assigned.\n\n"
        "Primary Fisher metric uses the same constant-variance implementation as the existing "
        "Figure 5 models: 7.5-degree circular Gaussian smoothing and native-grid central "
        "differences per degree, summed squared derivatives. A separate _poisson figure uses "
        "independent Poisson variance with floor 1e-9 + 0.02*unit peak, otherwise identical. "
        "Within each population, the -45,0,+45 curves share a single maximum normalization. "
        "Unnormalized values for both definitions are saved.\n\n"
        "RDMs are uncentered cosine distances between raw projected population vectors at "
        "fixed elevation, without z scoring. All ring RDMs are saved; the main figure shows "
        "zero elevation with an individually labeled colorbar. All plots include PNG/PDF/SVG. "
        "Each condition has weights, coefficients, full training matrices and stimulus labels, "
        "evaluation responses, per-unit preferences/widths, RDMs, and FI arrays.\n")
    with (OUT/"README.md").open("a") as f:
        n_limit=sum(log["iteration_limit_reached"] for log in logs)
        f.write(f"\n## Training diagnostics\n\n{n_limit}/{len(logs)} fits reached the "
                f"{args.max_iter}-iteration limit. These are capped fits, not certified "
                "converged solutions. No fit was discarded. Interpret these as the results "
                "of the original optimization budget; optimization stability has not been "
                "established by a longer-iteration comparison. Per-fit relative reconstruction "
                "error is error/sqrt(N), since every training vector has unit L2 norm. "
                "The original numerical-library matmul warnings are retained in training logs; "
                "saved weights and projected responses are explicitly checked for finiteness.\n")
    print(f"Completed all training and figures: {OUT}",flush=True)


if __name__=="__main__":
    main()
