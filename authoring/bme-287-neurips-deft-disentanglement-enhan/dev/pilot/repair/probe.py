import sys
sys.path[:0]=['/solution','/tests']
import numpy as np, stress, estimator
from verify_b import _decode_and_score
for seed in [98432029,8192,98432027,98432028]:
 for ii in [6,11,10]:
    d=stress.generate_cohort(stress.specs(seed)[ii])
    x,y=d['query_C'],d['query_S']
    args=d['query_eeg'],d['query_maps'],d['cal']
    z,v=estimator.estimate(*args[:2])
    estimator.estimate=lambda *a:(z,v)
    out=estimator.prepare(*args)
    err=out[1]-y
    i,j=np.unravel_index(abs(err).argmax(),y.shape)
    print(seed,ii, np.sqrt(np.mean(err**2)),np.sqrt(np.mean(np.clip(err,-.2,.2)**2)),err[i,j],y[i,j],np.round(z[i,[0,1,2,14,15],j],2), np.round(v[i,[0,1,2,14,15],j]**.5,2),flush=True)
    import importlib
    importlib.reload(estimator)
