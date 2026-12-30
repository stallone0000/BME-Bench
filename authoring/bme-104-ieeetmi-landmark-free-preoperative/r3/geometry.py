import sys
sys.path.insert(0,'/tests')
import views as v, vector as old
import numpy as np
for seed in [385021,int(open('/r/final.seed').read())]:
 v.SEED=seed
 n=0
 for j in range(20):
  for raw,(X,P,s) in v.sequence(j):
   F=raw['F']
   K=raw['K']
   assert np.array_equal(v.edges(F),old.edges(F))
   d,i,w=v.render(P,F,K)
   e,a,b=old.render(P,F,K)
   assert np.array_equal(d,e) and np.array_equal(i,a) and np.array_equal(w,b)
   assert raw['mask'][raw['depth']>0].all()
   assert np.isfinite(P).all() and np.isfinite(raw['depth']).all()
   assert len(np.unique(raw['sample']))==800
   n+=1
 print(seed, n, 'edge sets, midpoint depth, triangle identity and perspective coordinates exactly match vector implementation',flush=True)
