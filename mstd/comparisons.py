"""Current three-model/data comparisons with unit-bootstrap confidence intervals.

Widths and elevation comparisons use Gu2006 (246 retained). Forward/backward FI
uses Gu2010 (485), Poisson noise; the model's primary FI is fixed-variance.
RDM comparisons use cosine distances on the matched 15-degree azimuth grid.
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from . import analysis as a

def width_profile(az,width,C):
    windows=(a.delta(np.asarray(az)[:,None],np.arange(0,360,10)[None,:])<=22.5)&np.isfinite(np.asarray(width))[:,None]
    den=np.einsum('bu,uj->bj',C,windows,optimize=False);num=np.einsum('bu,uj->bj',C,np.nan_to_num(np.asarray(width))[:,None]*windows,optimize=False)
    v=num/np.maximum(den,1);v[den<6]=np.nan;return v

def correlation(x,y):
    good=np.isfinite(x)&np.isfinite(y)
    if good.sum()<4:return np.nan
    x=rankdata(x[good]);y=rankdata(y[good]);x-=x.mean();y-=y.mean();return np.sum(x*y)/(np.linalg.norm(x)*np.linalg.norm(y))

def cosine_vectors(R,C):
    n=R.shape[0];outer=np.einsum('in,jn->nij',R,R,optimize=False).reshape(R.shape[1],-1)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):dot=(C@outer).reshape(len(C),n,n)
    assert np.isfinite(dot).all();d=np.diagonal(dot,axis1=1,axis2=2);D=1-np.clip(dot/np.sqrt(np.maximum(d[:,:,None]*d[:,None,:],1e-30)),-1,1)
    return D[:,np.triu_indices(n,1)[0],np.triu_indices(n,1)[1]]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--bootstrap',type=int,default=2000);p.add_argument('--algorithm',choices=['nmf','ica_relu','ica_signed','all'],default='all');args=p.parse_args();rng=np.random.default_rng(20261126)
    def counts(n):return np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=args.bootstrap)])
    def intervals(v):return np.nanpercentile(v[1:],[2.5,97.5])
    real=a.load(a.DATA/'neural/gu2006_interpolated_responses_fisher.npz');C=counts(246)
    raw=a.load(a.DATA/'neural/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz');G=np.column_stack([raw['stim_azimuth_deg'],raw['stim_elevation_deg']]);az,_,_=a.preferred(raw['response_hz'],G)
    widths=pd.read_csv(a.DATA/'neural/gu2006_255_width_summary.csv').set_index('NeuronID').loc[raw['neuron_ids'].astype(str)].FWHM_width_deg.to_numpy()
    rw=width_profile(az,widths,C);cube=real['X'].reshape(5,24,246);rr={el:cosine_vectors(cube[i],C) for el,i in [(0,2),(45,3)]}
    neuralU=a.fisher_units(real['X'],real['az_vals'],real['el_vals']);curves=np.einsum('bu,eau->bea',C,neuralU,optimize=False);rp=curves[:,2].max(1)/curves[:,3].max(1)
    n485=a.load(a.DATA/'neural/gu2010_cardinal_interpolated_FI.npz');u=a.fisher_units(n485['rates'],n485['azimuth_deg'],[0],noise='poisson')[0];C485=counts(485)
    fw=a.delta(n485['azimuth_deg'],90)<=45;bw=a.delta(n485['azimuth_deg'],270)<=45
    nf=np.einsum('bu,au->ba',C485,u,optimize=False);rf=nf[:,fw].mean(1)/nf[:,bw].mean(1)
    rows=[];dist={}
    for algorithm in ['nmf','ica_relu','ica_signed']:
        if args.algorithm not in [algorithm,'all']:continue
        for name,key,_ in a.SPECS:
            print('COMPARING',algorithm,name,flush=True);z,f=a.model(algorithm,key);MC=counts(896)
            w=width_profile(f.PD_az_plot_deg,f.FWHM_width_deg,MC);W=np.array([correlation(x,y) for x,y in zip(w,rw)])
            fc=np.einsum('bu,eau->bea',MC,z['unit_fi'],optimize=False);peak=fc[:,2].max(1)/fc[:,3].max(1);fb=fc[:,2,fw].mean(1)/fc[:,2,bw].mean(1)
            modelcube=z['dense_response'].reshape(5,24,896)
            values={'width_curve_spearman':(W,None,246),'peak_FI_0_over_45':(peak,rp,246),'forward_backward_FI_window45':(fb,rf,485)}
            for el,i in [(0,2),(45,3)]:
                v=cosine_vectors(modelcube[i],MC);rho=np.array([correlation(x,y) for x,y in zip(v,rr[el])]);values[f'RDM_spearman_el{el}']=(rho,None,246)
            for metric,(v,reference,n) in values.items():
                lo,hi=intervals(v);row=dict(algorithm=algorithm,model=name,metric=metric,estimate=v[0],ci_low=lo,ci_high=hi,n_model=896,n_data=n,n_boot=args.bootstrap)
                if reference is not None:
                    dl,dh=intervals(v-reference);rl,rh=intervals(reference);row.update(data_estimate=reference[0],data_ci_low=rl,data_ci_high=rh,model_minus_data=v[0]-reference[0],difference_ci_low=dl,difference_ci_high=dh)
                rows.append(row);dist[algorithm+'_'+key+'_'+metric]=v
    pd.DataFrame(rows).to_csv(a.ROOT/'results/model_data_quantitative_comparisons_unit_bootstrap.csv',index=False)
    np.savez_compressed(a.ROOT/'results/model_data_quantitative_bootstrap_samples.npz',**dist)
if __name__=='__main__':
    with threadpool_limits(1):main()
