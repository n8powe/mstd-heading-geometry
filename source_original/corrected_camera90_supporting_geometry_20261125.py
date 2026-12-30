#!/usr/bin/env python3
"""Re-evaluate centroid/preference geometry for the corrected manuscript camera."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.spatial.transform import Rotation
import rebuild_camera90_manuscript_outputs_20261125 as rebuild

def run():
    b=rebuild
    with np.load(b.OUT/'NormUniformFlow/evaluation.npz') as z:
        grid=z['native_headings'];features=z['native_flow'].reshape(26,-1)
    from train_uniform_l2_spherical_nmf_20261125 import headings
    T=headings(grid[:,0],grid[:,1]);B=np.linalg.lstsq(T,features,rcond=None)[0]
    G=np.einsum('if,jf->ij',B,B)
    np.testing.assert_allclose(G[0,0],G[2,2],rtol=1e-13)
    radius=np.sqrt(np.einsum('si,ij,sj->s',T,G,T))
    # Explicit tie handling for the symmetric quadratic form; do not turn
    # roundoff-level differences among equivalent headings into rank evidence.
    radius=np.round(radius,10)
    target_nonpolar=abs(grid[:,1])<90
    az=np.arange(0,360,5.);el=np.arange(-90,91,5.);A,E=np.meshgrid(az,el)
    fineT=headings(A,E);fineR=np.sqrt(np.einsum('...i,ij,...j->...',fineT,G,fineT))
    groups=[('MSTd',b.ORIGINAL_FRAME(['RealMSTd'])['RealMSTd'],'#2C6DB2'),
        ('Macaque model',b.REGISTRY['nmf']['MacaqueFlow']['frame'],'#D95F02')]
    rng=np.random.default_rng(20261125);rows=[];points=[];data={}
    fig=plt.figure(figsize=(24,13));gs=fig.add_gridspec(2,3,left=.07,right=.97,bottom=.1,top=.9,wspace=.5,hspace=.6)
    ax=fig.add_subplot(gs[0,0]);im=ax.imshow(fineR,origin='lower',extent=[0,360,-90,90],aspect='auto',cmap='viridis')
    ax.set(title='Optic-flow centroid distance',xlabel='Azimuth (deg)',ylabel='Elevation (deg)');fig.colorbar(im,ax=ax,fraction=.045,pad=.03)
    axes=[ax]
    for col,(name,frame,color) in enumerate(groups,1):
        ax=fig.add_subplot(gs[0,col]);axes.append(ax)
        ax.scatter(frame.PD_az_plot_deg,frame.PD_el_plot_deg,color=color,s=42,alpha=.55)
        ax.set(xlim=(0,360),ylim=(-90,90),xticks=[0,90,180,270,360],xlabel='Preferred azimuth (deg)',ylabel='Preferred elevation (deg)',title=name)
    ax=fig.add_subplot(gs[1,0]);axes.append(ax)
    for elevation,color in [(0,'#3b528b'),(45,'#21918c')]:
        curve=fineR[np.argmin(abs(el-elevation))]
        ax.plot(np.r_[az,360],np.r_[curve,curve[0]],color=color,lw=4,label=f'{elevation}°')
    ratio=np.sqrt(G[0,0]/G[1,1])
    ax.set(xlim=(0,360),xticks=[0,90,180,270,360],xlabel='Azimuth (deg)',ylabel='Centroid distance',title='Flow geometry across azimuth')
    ax.text(.5,1.10,f'Lateral / fore–aft radius = {ratio:.2f}',ha='center',transform=ax.transAxes,fontsize=19)
    ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,-.45),ncol=2)
    scatter=fig.add_subplot(gs[1,1:]);axes.append(scatter)
    annotation=[]
    for name,frame,color in groups:
        pref=headings(frame.PD_az_plot_deg.to_numpy(),frame.PD_el_plot_deg.to_numpy())
        kernels=np.exp(4*np.einsum('si,ni->sn',T,pref)**2)
        density=kernels.mean(1);density/=density[target_nonpolar].mean()
        counts=rng.multinomial(len(pref),np.full(len(pref),1/len(pref)),size=2000)
        boot=counts@kernels.T/len(pref)
        for scope,mask in [('nonpolar24',target_nonpolar),('all26',np.ones(26,bool))]:
            r=float(spearmanr(radius[mask],density[mask]).statistic)
            draws=np.array([spearmanr(radius[mask],d[mask]).statistic for d in boot])
            null=[]
            for _ in range(2000):
                rotation=Rotation.random(random_state=rng).as_matrix()
                dot=np.einsum('si,ij,nj->sn',T,rotation,pref)
                d=np.exp(4*dot*dot).mean(1)
                null.append(spearmanr(radius[mask],d[mask]).statistic)
            p=(1+np.sum(np.abs(null)>=abs(r)))/2001
            low,high=np.percentile(draws,[2.5,97.5])
            rows.append(dict(population=name,n_units=len(pref),heading_scope=scope,n_heading_bins=int(mask.sum()),
                spearman=r,ci_low=low,ci_high=high,rotation_p_two_sided=p,kappa=4,bootstrap_units=2000))
            if scope=='nonpolar24':
                ptext='p < 0.001' if p<.001 else f'p = {p:.3f}'
                annotation.append((f'{name}: ρ = {r:.2f}, '+ptext,color))
        # Jitter is display-only; all tests use the unjittered radius values.
        x=radius[target_nonpolar];jitter=rng.uniform(-.003,.003,len(x))*(x.max()-x.min())
        scatter.scatter(x+jitter,density[target_nonpolar],s=95,color=color,alpha=.6,label=name)
        points.extend(dict(population=name,azimuth=a,elevation=e,centroid_distance=r,relative_density=d)
            for a,e,r,d in zip(grid[:,0],grid[:,1],radius,density))
    for j,(text,color) in enumerate(annotation):scatter.text(.03,.98-.10*j,text,transform=scatter.transAxes,va='top',fontsize=20,color=color)
    scatter.set(xlabel='Optic flow centroid distance',ylabel='Preferred-heading density',title='Headingwise geometry–allocation comparison')
    scatter.legend(frameon=False,loc='upper left',bbox_to_anchor=(.02,.75),fontsize=18)
    scatter.set_ylim(top=scatter.get_ylim()[1]*1.35)
    for ax,letter in zip(axes,'abcde'):
        ax.text(-.15,1.18,letter,transform=ax.transAxes,fontsize=30)
        b.rw.style_axis(ax)
    b.save(fig,'centroid_density_relationship_corrected_camera90')
    pd.DataFrame(rows).to_csv(b.TABLE/'corrected_centroid_density_statistics.csv',index=False)
    pd.DataFrame(points).to_csv(b.CACHE/'corrected_centroid_density_headingwise.csv',index=False)
    np.savez_compressed(b.CACHE/'corrected_centroid_geometry.npz',G=G,B=B,azimuth_deg=az,elevation_deg=el,
        fine_centroid_distance=fineR,native_headings=grid,native_centroid_distance=radius)

if __name__=='__main__':run()
