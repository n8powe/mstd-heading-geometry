"""Fixed-window directional errors with neural-unit and model-run bootstrap."""
import json
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

DIRECTIONS=[('Forward',90.),('Backward',270.),('Left',180.),('Right',0.)]


def append_panels(fig, profiles, shared, out, work, primary_halfwidth=30.):
    """Append four directional-error panels and a four-direction RMSE panel."""
    B=2000
    with np.load(work/'MSTd population_distances.npz') as z:
        real_boot=z['normalized_distance_bootstrap']
    assert real_boot.shape==(B,24)
    az=profiles[0]['az']
    all_rows=[];rmse_rows=[];distributions={};primary=[]
    rng=np.random.default_rng(20261128)
    for i,(label,key,color) in enumerate(shared.SPECS):
        data,frame=shared.q.load_model('nmf',key)
        cube=data['X'].reshape(5,24,896)
        a=cube[2];other=cube[3]
        centroid=np.concatenate([a,other]).mean(0)
        unitsq=(a-centroid)**2
        # Cluster bootstrap: resample independently fitted runs, preserving
        # the64 dependent components within each fit. Match actual run labels.
        run_ids=np.asarray(data['run_id'])
        runs=np.unique(run_ids)
        assert len(runs)==14 and all(np.sum(run_ids==r)==64 for r in runs)
        picks=rng.integers(0,14,(B,14))
        run_counts=np.array([np.bincount(p,minlength=14) for p in picks])
        weights=np.column_stack([run_counts[:,j] for j,r in enumerate(runs) for _ in range(np.sum(run_ids==r))])
        assert np.array_equal(run_ids,np.repeat(runs,64))
        raw=np.sqrt(np.einsum('an,bn->ba',unitsq,weights,optimize=False))
        model_boot=raw/raw.mean(1,keepdims=True)
        np.testing.assert_allclose(profiles[i+1]['value'],
            np.sqrt(unitsq.sum(1))/np.sqrt(unitsq.sum(1)).mean(),atol=1e-12)
        for halfwidth in sorted(set([0.,15.,30.,45.,float(primary_halfwidth)])):
            masks=np.array([abs((az-center+180)%360-180)<=halfwidth for name,center in DIRECTIONS])
            assert all(masks.sum(1)>0)
            mean=lambda v:np.array([v[...,m].mean(axis=-1) for m in masks]).T
            model_values=mean(profiles[i+1]['value']);neural_values=mean(profiles[0]['value'])
            difference=model_values-neural_values
            boot=mean(model_boot)-mean(real_boot)
            lo,hi=np.percentile(boot,[2.5,97.5],axis=0)
            rmse=np.sqrt(np.mean(difference**2));rb=np.sqrt(np.mean(boot**2,axis=1))
            rl,rh=np.percentile(rb,[2.5,97.5])
            for j,(direction,center) in enumerate(DIRECTIONS):
                all_rows.append(dict(model=label,key=key,halfwidth_deg=halfwidth,direction=direction,
                    center_deg=center,n_angular_samples=int(masks[j].sum()),
                    model_mean_normalized_distance=model_values[j],MSTd_mean_normalized_distance=neural_values[j],
                    model_minus_MSTd=difference[j],ci_low=lo[j],ci_high=hi[j],
                    difference_percent_of_ring_mean=100*difference[j],ci_low_percent=100*lo[j],ci_high_percent=100*hi[j],
                    model_units=896,model_runs=14,neural_units=246,bootstrap_draws=B))
            rmse_rows.append(dict(model=label,key=key,halfwidth_deg=halfwidth,RMSE=rmse,ci_low=rl,ci_high=rh,
                                  RMSE_percent_of_ring_mean=100*rmse,ci_low_percent=100*rl,ci_high_percent=100*rh))
            distributions[f'{key}_window{halfwidth:g}_difference']=boot
            distributions[f'{key}_window{halfwidth:g}_rmse']=rb
            if halfwidth==primary_halfwidth:primary.append(dict(label=label,color=color,delta=difference,lo=lo,hi=hi,rmse=rmse,rl=rl,rh=rh))
    pd.DataFrame(all_rows).to_csv(work/'directional_model_minus_data.csv',index=False)
    pd.DataFrame(rmse_rows).to_csv(work/'directional_RMSE.csv',index=False)
    np.savez_compressed(work/'directional_comparison_bootstraps.npz',**distributions)
    # Enlarge the canvas downward while preserving the original panels' sizes.
    oldheight=fig.get_figheight();extra=7.
    positions=[(ax,ax.get_position().frozen()) for ax in fig.axes]
    legend_positions=[]
    for legend in fig.legends:
        bbox=legend.get_bbox_to_anchor().transformed(fig.transFigure.inverted())
        legend_positions.append((legend,bbox.x0,bbox.y0))
    fig.set_figheight(oldheight+extra)
    for ax,p in positions:
        ax.set_position([p.x0,(p.y0*oldheight+extra)/(oldheight+extra),p.width,p.height*oldheight/(oldheight+extra)])
    for legend,x,y in legend_positions:
        legend.set_bbox_to_anchor((x,(y*oldheight+extra)/(oldheight+extra)),transform=fig.transFigure)
    grid=fig.add_gridspec(1,len(primary)+1,left=.055,right=.98,bottom=.095,top=.275,wspace=.48)
    lo=min(p['lo'].min() for p in primary)*100;hi=max(p['hi'].max() for p in primary)*100
    pad=.12*(hi-lo);ylim=(lo-pad,hi+pad)
    for i,p in enumerate(primary):
        ax=fig.add_subplot(grid[0,i])
        vals=100*p['delta']
        ax.axhline(0,color='.35',lw=2)
        # Percentile intervals need not contain the point estimate: draw their
        # endpoints directly rather than clipping valid interval bounds.
        ax.vlines(np.arange(4),100*p['lo'],100*p['hi'],color=p['color'],lw=3)
        for j in range(4):
            ax.plot([j-.07,j+.07],[100*p['lo'][j]]*2,color=p['color'],lw=2.5)
            ax.plot([j-.07,j+.07],[100*p['hi'][j]]*2,color=p['color'],lw=2.5)
        ax.scatter(np.arange(4),vals,color=p['color'],s=110,zorder=3)
        ax.set(title=p['label'],xticks=np.arange(4),
               xticklabels=[f'{name}\n{angle:g}°' for name,angle in DIRECTIONS],
               ylim=ylim,xlim=(-.4,3.4),
               ylabel='Model − MSTd\n(% of ring mean)' if i==0 else '')
        ax.tick_params(labelsize=19,width=1.8,length=6)
        ax.text(-.12,1.13,chr(100+len(profiles)+i),transform=ax.transAxes,fontsize=30)
    ax=fig.add_subplot(grid[0,len(primary)])
    for i,p in enumerate(primary):
        ax.vlines(i,100*p['rl'],100*p['rh'],color=p['color'],lw=3)
        ax.scatter(i,100*p['rmse'],color=p['color'],s=110,zorder=3)
    ticknames={'Macaque-statistics':'Macaque\nstatistics','uniform-normalized':'Uniform\nnormalized',
               'uniform-unnormalized':'Uniform\nunnormalized','Noise':'Noise'}
    ax.set(title='Four-direction RMSE',xticks=range(len(primary)),
           xticklabels=[ticknames.get(p['label'],p['label']) for p in primary],
           ylabel='RMSE (% of ring mean)',xlim=(-.4,len(primary)-.6),ylim=(0,max(p['rh'] for p in primary)*115))
    ax.tick_params(labelsize=16 if len(primary)<=4 else 14,width=1.8,length=6)
    for text in ax.get_xticklabels():
        text.set_rotation(25 if len(primary)<=4 else 40)
        text.set_ha('right')
    ax.text(-.12,1.13,chr(100+len(profiles)+len(primary)),transform=ax.transAxes,fontsize=30)
    fig.text(.52,.025,f'±{primary_halfwidth:g}° directional windows | Positive: model distance larger than MSTd | 95% bootstrap intervals',
             ha='center',fontsize=22)
    (work/'DIRECTIONAL_COMPARISON_METHODS.json').write_text(json.dumps(dict(
        primary_halfwidth_deg=primary_halfwidth,directions=dict(DIRECTIONS),
        angular_samples_per_primary_window=int(np.sum(abs((az-90+180)%360-180)<=primary_halfwidth)),
        normalization='Mean-normalize each horizontal24sample distance curve before taking window averages; repeat on every bootstrap.',
        centroid='Joint0and45elevation centroid, as in Figure2. No extra smoothing or fit.',
        difference='Model window mean minus neural window mean; displayed multiplied by100 (%ofringmean, not percentage change relative to neural distance).',
        rmse='sqrt(mean of squared four direction differences)); displayed multiplied by100.',
        uncertainty='2000independent model-run and neural-unit bootstrap draws; allfour directions recomputed jointly. Same neural draws across model comparisons.',
        model_bootstrap='14complete runs sampled with replacement;64components from each selected run retained together.',
        neural_bootstrap='246neurons sampled with replacement. Angular samples are not treated as independent observations.',
        sensitivities='Exactcardinal,±15degree,and±45degree saved separately.',
        inference='Descriptive effect sizes and percentile intervals; no pvalues, simultaneous coverage or equivalence claim. RMSEbootstrap intervals are not a test of exact equality.'),indent=2)+'\n')
    result=pd.DataFrame(rmse_rows)
    return result[result.halfwidth_deg==primary_halfwidth]
