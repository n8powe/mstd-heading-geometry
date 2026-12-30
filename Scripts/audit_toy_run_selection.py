"""Reproduce archived14-run toy selections from complete candidate populations."""
import _bootstrap
import numpy as np,pandas as pd
from mstd.analysis import DATA,ROOT,load
rows=[]
for name in ['circle_ordered','ellipse_uniform_angle','ellipse_high_aspect']:
    selected=load(DATA/f'toy/{name}.npz');candidate=load(DATA/f'toy/candidate_runs/{name}.npz');R=candidate['R_pool'];K=int(selected['K']);nr=R.shape[1]//K
    maxima=R.reshape(len(R),nr,K).max((0,2));threshold=float(selected['stable_threshold']);retained=np.flatnonzero(maxima<=threshold)[:14]+1
    np.testing.assert_array_equal(retained,selected['selected_run_indices_1based'])
    exact=np.hstack([R[:,(i-1)*K:i*K] for i in retained]);np.testing.assert_array_equal(exact,selected['R_pool'])
    rows.extend(dict(condition=name,source_run=i+1,max_response=float(m),fixed_archived_threshold=threshold,passes_threshold=bool(m<=threshold),selected_for_figure=bool(i+1 in retained)) for i,m in enumerate(maxima))
pd.DataFrame(rows).to_csv(ROOT/'results/toy_run_selection_audit.csv',index=False)
print('All three archived14-run toy populations reproduced exactly from candidate runs.',flush=True)
