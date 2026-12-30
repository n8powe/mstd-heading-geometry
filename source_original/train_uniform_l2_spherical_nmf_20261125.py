#!/usr/bin/env python3
"""Matched Uniform-L2 NMF ensembles for spherical 90/180 and pinhole 90.

Resumable: every run saves its learned basis and evaluation projections. All
plots are automatically updated as runs finish, then finalized at completion.
"""
import os
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/spherical-nmf-20261125')
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import ast,argparse,json,time,warnings,contextlib,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist,squareform
from sklearn.decomposition import NMF
from threadpoolctl import threadpool_limits
import spherical_fov_flow_geometry as spherical

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'uniform_l2_spherical_nmf_20261125'
DEPTH=np.array([2.,4.,8.,16.,32.])
NPIX=15
SPECS=[('pinhole90','Pinhole 90°',90.,'#52799c'),
       ('spherical90','Spherical 90°',90.,'#7f579e'),
       ('spherical180','Spherical 180°',180.,'#278c86')]

def load_pipeline():
    path=ROOT/'common_run_scripts/mst_pipeline_beyeler_norm.py'
    tree=ast.parse(path.read_text())
    names={'BeyelerMTModel','generate_optic_flow','az_el_to_vector'}
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert len(nodes)==3
    env={'np':np};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),env)
    return env

def headings(az,el):
    a,e=np.deg2rad(az),np.deg2rad(el)
    return np.stack([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)],axis=-1)

def native_grid():
    return np.array([(0.,-90.)]+[(float(a),float(e)) for e in [-45,0,45] for a in range(0,360,45)]+[(0.,90.)])

class Camera:
    def __init__(self,key,pipe):
        self.key=key;self.pipe=pipe
        self.fov=180. if key=='spherical180' else 90.
        # Pixel centers in a declared angular aperture; exclude exact poles.
        # The pinhole counterpart uses the same 15x15 pixel-cell boundary FOV.
        if key.startswith('spherical'):
            boundary,latitude=spherical.make_lambda_phi_grids(2*NPIX+1,2*NPIX+1,self.fov,self.fov)
            self.lam=boundary[1::2,1::2];self.phi=latitude[1::2,1::2]
            self.r=spherical.spherical_dirs(self.lam,self.phi)
            self.elam,self.ephi=spherical.tangent_basis(self.lam,self.phi)
        else:
            self.f=NPIX/2/np.tan(np.deg2rad(self.fov)/2)

    def __call__(self,az,el,mag=4.,w=None):
        w=np.zeros(3) if w is None else np.array(w,float)
        if self.key=='pinhole90':
            v=self.pipe['az_el_to_vector'](az,el,mag)
            f=self.pipe['generate_optic_flow'](v,w,grid_size=(NPIX,NPIX),focal_length=self.f,
                                              depth_planes=DEPTH,add_noise=False)
            # Exact principal-point correction from 7.5 to 7, for both
            # translation AND rotation (the older visualization was translation-only).
            f=f+.5*v[2]*np.mean(1/DEPTH)/self.f
            if np.any(w):
                yy,xx=np.meshgrid((np.arange(15)-7.5)/self.f,(np.arange(15)-7.5)/self.f,indexing='ij')
                omega=np.array([w[0],-w[1],-w[2]])
                def rotational(x,y):
                    return np.stack([x*y*omega[0]-(1+x*x)*omega[1]+y*omega[2],
                        (1+y*y)*omega[0]-x*y*omega[1]-x*omega[2]],axis=-1)
                f=f+rotational(xx+.5/self.f,yy+.5/self.f)-rotational(xx,yy)
            return f
        T=headings(az,el)*mag
        translation=np.array([T[1],T[0],T[2]])
        dr,_,_=spherical.flow_on_sphere_translation(translation,self.lam,self.phi,DEPTH)
        # Pinhole source internally flips w -> [w0,-w1,-w2]. Mapping that
        # axial vector into file [forward,right,up] yields [w2,-w0,-w1].
        omega=np.array([w[2],-w[0],-w[1]])
        dr=dr-np.cross(omega,self.r)
        u=np.sum(dr*self.elam,axis=-1)
        v=-np.sum(dr*self.ephi,axis=-1)  # image-down local vertical for MT
        return np.stack([u,v],axis=-1)

def camera_checks(pipe):
    records=[]
    for key,_,_,_ in SPECS:
        c=Camera(key,pipe);flow=c(90,0);back=c(270,0)
        np.testing.assert_allclose(flow,-back,atol=1e-14)
        if key.startswith('spherical'):
            expansion=np.mean(flow[...,0]*c.lam-flow[...,1]*c.phi)
            T=headings(90,0)*4
            direct=-((np.array([T[1],T[0],T[2]]))-
                np.sum(c.r*np.array([T[1],T[0],T[2]]),axis=-1)[...,None]*c.r)*np.mean(1/DEPTH)
            np.testing.assert_allclose(flow[...,0],np.sum(direct*c.elam,axis=-1),atol=1e-14)
        else:
            yy,xx=np.meshgrid(np.arange(15)-7,np.arange(15)-7,indexing='ij')
            expansion=np.mean(flow[...,0]*xx+flow[...,1]*yy)
        assert expansion>0
        records.append(dict(camera=key,az90_expansion_dot=expansion,backward_is_negative_forward=True))
    # Independently verify rotational-axis transform by projecting tangent flow
    # back into pinhole coordinates on shared rays (constant axial Z).
    cam=Camera('pinhole90',pipe)
    y,x=np.meshgrid((np.arange(15)-7)/cam.f,(np.arange(15)-7)/cam.f,indexing='ij')
    rays=np.stack([np.ones_like(x),x,-y],axis=-1)
    rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
    T=headings(37.,22.)*4.;t=np.array([T[1],T[0],T[2]])
    w=np.array([.07,-.03,.09]);omega=np.array([w[2],-w[0],-w[1]])
    dr=-(t-np.sum(rays*t,axis=-1)[...,None]*rays)*np.mean(1/DEPTH)*rays[...,0,None]-np.cross(omega,rays)
    denom=rays[...,0]**2
    projected=np.stack([(dr[...,1]*rays[...,0]-rays[...,1]*dr[...,0])/denom,
                         (-dr[...,2]*rays[...,0]+rays[...,2]*dr[...,0])/denom],axis=-1)
    np.testing.assert_allclose(projected,cam(37,22,4,w),rtol=1e-12,atol=1e-14)
    pd.DataFrame(records).to_csv(OUT/'camera_validation.csv',index=False)

def prepare(args):
    pipe=load_pipeline();camera_checks(pipe)
    rng=np.random.default_rng(args.seed)
    # Match legacy Uniform-L2 sampling: uniform azimuth and uniform elevation,
    # NOT an unstated change to a uniform-solid-angle heading prior.
    meta=np.column_stack([rng.uniform(0,360,args.n_train),rng.uniform(-89,89,args.n_train),
                         rng.uniform(3,6,args.n_train),rng.uniform(-.1,.1,(args.n_train,3))])
    np.save(OUT/'paired_training_headings.npy',meta)
    grid=native_grid()
    az=np.arange(0,360,15.);el=np.array([-90.,-45.,0.,45.,90.])
    dense=np.array([(a,e) for e in el for a in az])
    for key,label,fov,color in SPECS:
        folder=OUT/key;folder.mkdir(exist_ok=True)
        camera=Camera(key,pipe);mt=pipe['BeyelerMTModel'](num_dirs=8,speeds=[2,4,8,16,32],norm_mode='l2_global')
        trainpath=folder/'training_mt.npy'
        ready=folder/'training_ready.json'
        if not ready.exists():
            X=np.lib.format.open_memmap(trainpath,mode='w+',dtype=np.float64,shape=(args.n_train,9000))
            speedstats=[]
            for i,(a,e,m,*w) in enumerate(meta):
                flow=camera(a,e,m,w);X[i]=mt(flow).ravel()
                speedstats.append([np.mean(np.linalg.norm(flow,axis=-1)),np.max(np.linalg.norm(flow,axis=-1))])
                if (i+1)%1000==0:print(key,'generated',i+1,'/',args.n_train,flush=True)
            assert np.isfinite(X).all() and X.min()>=0
            np.testing.assert_allclose(np.linalg.norm(X,axis=1),1,atol=1e-10)
            X.flush();del X
            np.save(folder/'training_flow_speed_summary.npy',speedstats)
            ready.write_text(json.dumps(dict(samples=args.n_train,features=9000,normalized=True)))
        path=folder/'evaluation.npz'
        if not path.exists():
            nativeflow=np.array([camera(a,e) for a,e in grid])
            denseflow=np.array([camera(a,e) for a,e in dense])
            Xn=np.array([mt(f).ravel() for f in nativeflow]);Xd=np.array([mt(f).ravel() for f in denseflow])
            np.savez_compressed(path,native_headings=grid,dense_headings=dense,az_vals=az,el_vals=el,
                native_mt=Xn,dense_mt=Xd,native_flow=nativeflow,dense_flow=denseflow)
        print('PREPARED',key,flush=True)

def fit_run(job):
    key,run,threads=job;folder=OUT/key
    target=folder/f'nmf_run_{run+1:02d}.npz'
    if target.exists():return key,run
    start=time.monotonic()
    status=folder/f'run_{run+1:02d}_status.json'
    status.write_text(json.dumps(dict(state='running',run=run+1,seed=12+run,start_unix=time.time())))
    with (folder/f'run_{run+1:02d}.log').open('w',buffering=1) as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log),threadpool_limits(limits=threads):
        X=np.load(folder/'training_mt.npy',mmap_mode='r')
        model=NMF(n_components=64,init='random',random_state=12+run,solver='mu',max_iter=1400,tol=1e-4,verbose=1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            H=model.fit_transform(X)
        W=model.components_.copy()
        with np.load(folder/'evaluation.npz') as z:
            Rn=np.einsum('sd,nd->sn',z['native_mt'],W,optimize=True)
            Rd=np.einsum('sd,nd->sn',z['dense_mt'],W,optimize=True)
        assert np.isfinite(W).all() and np.isfinite(Rn).all() and np.isfinite(Rd).all()
        info=dict(state='complete',run=run+1,seed=12+run,iterations=int(model.n_iter_),
            reconstruction_error=float(model.reconstruction_err_),
            relative_reconstruction_error=float(model.reconstruction_err_/np.linalg.norm(X)),
            seconds=time.monotonic()-start,warnings=[str(w.message) for w in caught])
        temporary=folder/f'nmf_run_{run+1:02d}.temporary.npz'
        np.savez_compressed(temporary,W=W,native_response=Rn,dense_response=Rd,training_coefficients=H,
                            metadata=np.array(json.dumps(info)))
        temporary.replace(target)
        status.write_text(json.dumps(info,indent=2))
    return key,run

def savefig(fig,name):
    for ext in ['pdf','svg','png']:fig.savefig(OUT/'figures'/f'{name}.{ext}',dpi=180,bbox_inches='tight',pad_inches=.2)
    fig.savefig(OUT/'review'/f'{name}.png',dpi=60,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)

def analyze(args,final=False):
    from widths_only_from_csv_preferredel_or_fixedel_with_inputG import preferred_directions,fwhm_beyeler_style
    from fullspace_2d_fisher_flow_mt_model_real_mstd import fisher_maps_from_matrix
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','DejaVu Sans'],
        'font.size':30,'axes.titlesize':33,'axes.labelsize':30,'xtick.labelsize':25,'ytick.labelsize':25,
        'axes.titleweight':'normal','axes.spines.top':False,'axes.spines.right':False,
        'axes.linewidth':2,'lines.linewidth':4,'svg.fonttype':'none','pdf.fonttype':42})
    results=[];rows=[];training=[]
    for key,label,_,color in SPECS:
        files=sorted((OUT/key).glob('nmf_run_*.npz'))
        if not files:continue
        native=[];dense=[];runs=[]
        for f in files:
            with np.load(f) as z:
                native.append(z['native_response']);dense.append(z['dense_response'])
                info=json.loads(str(z['metadata']));info['camera']=key;training.append(info)
                runs.extend([info['run']]*64)
        Rn=np.hstack(native);R=np.hstack(dense)
        with np.load(OUT/key/'evaluation.npz') as z:
            grid=z['native_headings'];densegrid=z['dense_headings'];az=z['az_vals'];el=z['el_vals']
        pdaz,pdel=preferred_directions(grid,Rn)
        widths=fwhm_beyeler_style(densegrid,R,width_method='fixed_el',fixed_elevation=0,
            fine_deg=.5,rectify=True,use_baseline=True,baseline_mode='p10',min_dynamic_range=1e-3)
        cube=R.reshape(len(el),len(az),R.shape[1]);R0=cube[2]
        ringvec=np.einsum('su,s->u',R0,np.exp(1j*np.deg2rad(az)))
        ringpd=np.rad2deg(np.angle(ringvec))%360
        maps=fisher_maps_from_matrix(R,az,el,noise_model='const',fano=1,
            rate_floor_abs=1e-3,rate_floor_frac=.02,rectify_for_fi=False,tuning_smooth_sigma_deg=7.5)
        F=maps['F_azimuth'];D0=squareform(pdist(R0,'cosine'));D45=squareform(pdist(cube[3],'cosine'))
        r=np.linalg.norm(R0-Rn.mean(0),axis=1)
        frame=pd.DataFrame(dict(unit=np.arange(R.shape[1]),run=runs,
            native26_vector_PD_azimuth=pdaz,native26_vector_PD_elevation=pdel,
            ring_vector_PD_azimuth=ringpd,FWHM_at_el0_deg=widths))
        frame.to_csv(OUT/key/'unit_summary.csv',index=False)
        np.savez_compressed(OUT/key/'population_results.npz',native_response=Rn,dense_response=R,
            native_headings=grid,dense_headings=densegrid,FI_azimuth=F,RDM_cosine_el0=D0,RDM_cosine_el45=D45,
            centroid_distance_el0=r,preferred_azimuth=pdaz,preferred_elevation=pdel,ring_preferred_azimuth=ringpd,
            FWHM_el0=widths,run_id=runs)
        # ±45-degree sectors around lateral axes versus fore-aft axes.
        def latmask(a):return (np.abs((a+90)%180-90)<=45)
        lat=latmask(pdaz);fore=~lat
        F0=F[2];ixlat=latmask(az)
        boundary=np.abs((az+90)%180-90)
        lat_weights=np.where(np.isclose(boundary,45),.5,(boundary<45).astype(float))
        fore_weights=1-lat_weights
        row=dict(camera=key,runs=len(files),units=R.shape[1],
            spherical_PD_lateral_over_fore_aft=float(np.sum(lat)/max(np.sum(fore),1)),
            ring_PD_lateral_over_fore_aft=float(np.sum(latmask(ringpd))/max(np.sum(~latmask(ringpd)),1)),
            FI_fore_aft_over_lateral=float(np.average(F0,weights=fore_weights)/np.average(F0,weights=lat_weights)),
            FI_peak_0_over_45=float(F[2].max()/F[3].max()),
            RDM0_forward_backward_over_left_right=float(D0[6,18]/max(D0[0,12],1e-15)),
            widths_available=int(np.isfinite(widths).sum()))
        rows.append(row);results.append((key,label,color,frame,F,D0,D45,r,R.shape[1],len(files),az))
    if not results:return
    pd.DataFrame(training).to_csv(OUT/'training_progress.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'population_comparisons.csv',index=False)
    fig,axes=plt.subplots(len(results),6,figsize=(34,6.5*len(results)),squeeze=False)
    fig.subplots_adjust(left=.075,right=.98,bottom=.08,top=.87,wspace=.65,hspace=.80)
    titles=['Preferred heading','Preferred azimuth\nat 0° elevation','Tuning width\nat 0° elevation','Fisher metric','Cosine RDM\nat 0° elevation','Cosine RDM\nat 45° elevation']
    width_limit=max(240.,30*np.ceil(max(np.nanmax(item[3].FWHM_at_el0_deg) for item in results)/30))
    for i,(key,label,color,frame,F,D0,D45,r,n,nruns,az) in enumerate(results):
        ax=axes[i,0];ax.scatter(frame.native26_vector_PD_azimuth,frame.native26_vector_PD_elevation,s=30,alpha=.6,color=color)
        ax.set(xlim=(0,360),ylim=(-90,90),xticks=[0,90,180,270,360],xlabel='Azimuth (deg)',ylabel='Elevation (deg)')
        ax.text(-.55,.5,f'{label}\n{nruns}/{args.runs} runs; N={n}',transform=ax.transAxes,rotation=90,ha='center',va='center',fontsize=32)
        axes[i,1].hist(frame.ring_vector_PD_azimuth,bins=np.arange(0,361,20),weights=np.ones(n)*100/n,color=color,ec='white',lw=.4)
        axes[i,1].set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel='Preferred azimuth\n(deg)',ylabel='Units (%)')
        axes[i,2].scatter(frame.ring_vector_PD_azimuth,frame.FWHM_at_el0_deg,s=29,alpha=.55,color=color)
        axes[i,2].set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel='Preferred azimuth\n(deg)',ylabel='FWHM (deg)')
        axes[i,2].set_ylim(0,width_limit)
        maxF=np.max(F[1:4])
        for ei,c,l in [(1,'#4676a5','−45°'),(2,'#222222','0°'),(3,'#c07739','+45°')]:
            axes[i,3].plot(np.r_[az,360],np.r_[F[ei],F[ei,0]]/maxF,color=c,label=l)
        axes[i,3].set(xlim=(0,360),ylim=(0,1.12),xticks=[0,90,180,270,360],xlabel='Azimuth (deg)',ylabel='FI / common maximum')
        vmax=max(D0.max(),D45.max())
        for j,D in [(4,D0),(5,D45)]:
            im=axes[i,j].imshow(D,origin='lower',extent=[0,360,0,360],vmin=0,vmax=vmax,cmap='viridis',aspect='equal')
            axes[i,j].set(xticks=[0,90,180,270],yticks=[0,90,180,270],xlabel='Azimuth (deg)',ylabel='Azimuth (deg)')
            cb=fig.colorbar(im,ax=axes[i,j],fraction=.045,pad=.045);cb.ax.tick_params(labelsize=21)
        for j,ax in enumerate(axes[i]):
            ax.set_title(titles[j],pad=26)
            ax.text(-.29,1.38,chr(97+i*6+j),transform=ax.transAxes,fontsize=40)
    fig.suptitle('Uniform-L2 NMF: spherical versus pinhole input'+(' — complete ensembles' if final else ' — training in progress'),fontsize=40,y=1.06)
    handles,labels=axes[0,3].get_legend_handles_labels()
    fig.legend(handles,['Elevation '+s for s in labels],frameon=False,
               ncol=3,loc='upper center',bbox_to_anchor=(.5,1.015),fontsize=25)
    savefig(fig,'uniform_l2_camera_tuning_comparison'+('' if final else '_PROGRESS'))
    fig,axes=plt.subplots(1,3,figsize=(22,8.5));fig.subplots_adjust(wspace=.45,bottom=.18,top=.72)
    for key,label,color,frame,F,D0,D45,r,n,nruns,az in results:
        axes[0].plot(np.r_[az,360],np.r_[r,r[0]]/r.mean(),color=color,label=f'{label} ({nruns} runs)')
        axes[1].plot(np.r_[az,360],np.r_[F[2],F[2,0]]/F[2].mean(),color=color)
        y,edges=np.histogram(frame.ring_vector_PD_azimuth,bins=np.arange(0,361,20))
        axes[2].plot((edges[:-1]+edges[1:])/2,y/y.mean(),color=color)
    for ax,title,ylabel in zip(axes,['MST centroid\ndistance','MST Fisher metric\nat 0° elevation','MST preferred azimuth\nat 0° elevation'],
                               ['Distance / angular mean','FI / angular mean','Density / uniform']):
        ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel='Azimuth (deg)',ylabel=ylabel,title=title)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,fontsize=22)
    savefig(fig,'uniform_l2_camera_geometry_allocation'+('' if final else '_PROGRESS'))

def documentation(args):
    config=dict(n_train=args.n_train,runs=args.runs,components=64,nmf_solver='mu',max_iter=1400,tol=1e-4,
        nmf_seeds=list(range(12,12+args.runs)),training_seed=args.seed,mt_shape=[15,15,8,5],
        mt_features=9000,mt_normalization='one global L2 norm per stimulus',basis_normalization='none',
        readout='X_MT @ NMF.components_.T; NOT reconstruction coefficients',
        heading_sampling='az uniform 0..360; elevation uniform -89..89, matching canonical pipeline',
        translation_magnitude=[3,6],rotation_input_components=[-.1,.1],
        spherical_sampling='15x15 angular pixel centers; boundaries ±FOV/2; no exact pole rays',
        mt_spatial_weights='equal pixel weights, unchanged canonical MT; no hidden cos(latitude) scaling',
        fov_definition='width at pixel-cell boundaries, same 15x15 tile count in all conditions',
        pinhole='centered, true 90-degree boundary FOV, not legacy f=16 / ~47-degree field',
        preferred_directions='Eq.7 vector sum on 26 unique native headings; separate 0-elevation ring vector sums',
        workers=args.workers,blas_threads=args.threads)
    file=OUT/'configuration.json'
    if file.exists():assert json.loads(file.read_text())==config,'Configuration differs; use a new output directory.'
    file.write_text(json.dumps(config,indent=2)+'\n')
    (OUT/'METHODS_AND_CAPTIONS.txt').write_text(
        'Matched optic-flow → MT → NMF experiment. Three conditions: spherical 90×90 degrees, spherical 180×180 degrees, and a fresh centered 90×90-degree pinhole control. '
        'Each uses the same 6000 physical-heading/speed/rotation samples, canonical Beyeler MT tuning (15×15 positions, 8 directions, speeds 2/4/8/16/32, dir_gain 4.5, sigma_log 1.16, s0 .33), '
        'global stimulus-wise MT L2 normalization, and 14 independent NMF initializations with 64 components each. '
        'NMF uses multiplicative updates, random initialization, seeds 12–25, max_iter 1400 and tol 1e-4, with no regularization or seed filtering. '
        'Training headings match the historical pipeline: uniform azimuth and uniform elevation, not a uniform-solid-angle heading prior. '
        'Translation magnitudes are uniform 3–6; small input rotation components are uniform −.1 to .1, mapped consistently between camera frames. '
        'Spherical flow uses tangent components along local horizontal/vertical axes, with the latter expressed in the image-down convention for MT; pinhole uses normalized image-plane velocities. '
        'Constant radial shells versus constant axial planes remain part of the respective camera assumptions. '
        'FOV is defined at pixel-cell boundaries. Spherical rays use angular bin centers to avoid duplicate exact pole rays; all models retain 225 equal-weight MT positions. '
        'The unchanged MT normalization is over equal spatial tiles; spherical cos(latitude) quadrature is NOT secretly applied to neural activities. '
        'Consequently, a uniform-solid-angle circular-cap metric from figC is not identical to this finite rectangular MT representation. '
        'MST responses are projections onto learned bases, X_MT W^T, without unit-mean or basis normalization, and are not NMF reconstruction coefficients.\n\n'
        'Figure: Each row shows a separately trained camera condition. Columns show native-26-heading vector-sum preferred directions, equatorial vector-sum preferred-azimuth density, '
        'equatorial FWHM, Fisher metric at −45/0/+45 elevation with one shared normalization, and non-z-scored cosine RDMs at 0/+45 elevation with one shared scale per camera. '
        'Widths use the established baseline-adjusted p10 half-height method and periodic .5-degree interpolation at fixed zero elevation; undefined widths remain missing. '
        'FI uses the established constant-variance, 7.5-degree circular-smoothing method; it is a sensitivity metric rather than calibrated spike-count FI. '
        'The primary spherical preferred direction uses each of the 26 unique sphere headings once. Equatorial preference histograms use only equatorial responses and are explicitly separate. '
        'No unit or seed selection is applied. Partial figures display completed run counts and are marked PROGRESS. Final figures and source arrays are written automatically when all runs complete.\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--n-train',type=int,default=6000);p.add_argument('--runs',type=int,default=14)
    p.add_argument('--seed',type=int,default=20261125);p.add_argument('--workers',type=int,default=3);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--analyze-only',action='store_true');args=p.parse_args()
    for folder in [OUT,OUT/'figures',OUT/'review']:folder.mkdir(parents=True,exist_ok=True)
    documentation(args)
    if args.analyze_only:analyze(args,final=(OUT/'COMPLETE.json').exists());return
    prepare(args)
    jobs=[(key,run,args.threads) for run in range(args.runs) for key,_,_,_ in SPECS
          if not (OUT/key/f'nmf_run_{run+1:02d}.npz').exists()]
    print('START TRAINING',len(jobs),'remaining fits',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(fit_run,j) for j in jobs]
        for completed,future in enumerate(as_completed(futures),1):
            key,run=future.result();print('FINISHED',key,'run',run+1,';',completed,'/',len(jobs),flush=True)
            # Analysis never interrupts or changes a worker's training.
            if completed%3==0:analyze(args,final=False)
    analyze(args,final=True)
    (OUT/'COMPLETE.json').write_text(json.dumps(dict(completed_unix=time.time(),fits=3*args.runs),indent=2))
    print('COMPLETE',OUT,flush=True)

if __name__=='__main__':main()
