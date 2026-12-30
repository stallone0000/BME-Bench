"""Nonnegative-loss certificate on a strict subset of the actual scored batch."""
import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
import grade, workload
from driver import run

ds = workload.generate_full_eval_dataset()
# Preserve the original order and include one twelfth of each family.
ids = np.sort(np.concatenate([np.flatnonzero(ds['regimes']==g)[:12]
                              for g in range(workload.N_REGIMES)]))
args = ('cv','exposure','counts','ids','ends')
y = np.stack([run(*(ds[k][i] for k in args)) for i in ids])
assert np.isfinite(y).all() and (y>0).all() and (y[:,0]<1).all()
assert np.max(abs(y[:,1:].sum((2,3))-1))<1e-8
stock = 4+np.stack([np.bincount(row-20,minlength=380) for row in ds['ids'][ids]])
cap = 2.5*stock/stock.sum(1,keepdims=True)
excess = y[:,2].reshape(cap.shape)-cap
print('window indices',ids.tolist())
print('budget violations',int((excess>1e-10).any(1).sum()),'of',len(ids),'peak excess',excess.max())
losses=grade._compute_window_sq_losses(y,ds['p_true'][ids],ds['pi_true'][ids],cap)
fails=0
for name,sq in losses.items():
    lower=np.sqrt(sq.sum()/workload.TOTAL_WINDOWS)
    print(name,'RMS lower bound',lower,'full limit',grade.POOLED_LIMITS[name])
    fails+=int(lower>grade.POOLED_LIMITS[name])
assert fails>0
print('Full-batch reward forced to zero even with perfect remaining windows and no budget check.')
