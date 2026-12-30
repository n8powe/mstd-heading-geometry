"""Validate the provided visual trial data and periodic interpolation inputs.

No raw spike extraction is needed: trial spike counts/rates and stimulus labels
are supplied. Gu2010 intermediate angles67.5 and112.5 are removed before fitting.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from . import analysis as a

def main():
    from .workbook import read_simple_xlsx
    vals=read_simple_xlsx(a.DATA/'neural/Gu_2010_Fig4D.xlsx').to_numpy(float)
    valid=np.isfinite(vals[:,0])&(np.isfinite(vals[:,1:]).sum(1)==1)
    assert valid.sum()==882
    pref=(90-vals[valid,0])%360;width=np.nansum(vals[valid,1:],axis=1)
    reference=pd.read_csv(a.DATA/'neural/gu2010_preferences_widths_882.csv')
    np.testing.assert_allclose(pref,reference.preferred_azimuth_deg)
    np.testing.assert_allclose(width,reference.tuning_width_deg)
    assert (90-0)%360==90
    rows=[dict(check='Gu2010 workbook882unique rows,pooled widths and convention conversion',n=882,passed=True)];target=a.load(a.DATA/'neural/gu2006_mstd_vision_only_3d_heading_responses_n246_publication_kept.npz')
    d=pd.read_csv(a.DATA/'neural/gu2006_trial_rates.csv');d=d[d.stim_label.str.upper()=='VISUAL'].copy()
    means=d.groupby(['elevation','azimuth','neuron_id']).spike_rate.mean()
    ids=target['neuron_ids'].astype(str);G=np.column_stack([target['stim_azimuth_deg'],target['stim_elevation_deg']])
    R=np.array([[means.loc[(e,az,u)] for u in ids] for az,e in G]);np.testing.assert_allclose(R,target['response_hz'],rtol=1e-12,atol=1e-12)
    rows.append(dict(check='Gu2006 visual trial means reproduce retained response matrix',n=246,passed=True))
    dense=a.load(a.DATA/'neural/gu2006_interpolated_responses_fisher.npz');new=[]
    for el in dense['el_vals']:
        m=G[:,1]==el;x=G[m,0];Y=R[m];order=np.argsort(x);x=x[order];Y=Y[order]
        if abs(el)==90:values=np.repeat(Y.mean(0,keepdims=True),24,axis=0)
        else:values=np.maximum(CubicSpline(np.r_[x,360],np.vstack([Y,Y[0]]),axis=0,bc_type='periodic')(dense['az_vals']),0)
        new.append(values)
    new=np.vstack(new);np.testing.assert_allclose(new,dense['X'],rtol=1e-10,atol=1e-10)
    rows.append(dict(check='Gu2006 periodic interpolation matches Figure2 matrix',n=246,passed=True))
    source=a.load(a.DATA/'neural/gu2010_mstd_vision_only_1d_azimuth_responses_n485_cardinal_8_azimuths_filtered.npz')
    expected=a.load(a.DATA/'neural/gu2010_cardinal_interpolated_FI.npz');X=source['response_hz'];az=source['stim_azimuth_deg'];out=[]
    assert not np.isin([67.5,112.5],az).any()
    for u in range(X.shape[1]):
        m=np.isfinite(X[:,u]);x=az[m];y=X[m,u];order=np.argsort(x);x=x[order];y=y[order]
        out.append(np.maximum(CubicSpline(np.r_[x,x[0]+360],np.r_[y,y[0]],bc_type='periodic')(expected['azimuth_deg']),0))
    out=np.asarray(out).T;np.testing.assert_allclose(out,expected['rates'],rtol=1e-10,atol=1e-10)
    rows.append(dict(check='Gu2010 cardinal-only periodic interpolation matches485 FI source',n=485,passed=True))
    fi=a.fisher_units(out,expected['azimuth_deg'],[0],noise='poisson')[0];np.testing.assert_allclose(fi,expected['per_neuron_FI'],rtol=1e-10,atol=1e-10)
    rows.append(dict(check='Gu2010 independent Poisson FI matches saved per-unit FI',n=485,passed=True))
    a.dump('neural_trial_and_interpolation_validation',dict(gu2006_dense=new,gu2010_dense=out),rows)
    print('Neural trial averaging, periodic interpolation and Poisson FI checks passed.',flush=True)
if __name__=='__main__':main()
