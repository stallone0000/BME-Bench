import sys
sys.path.insert(0,'/tests')
import views as v,vector
import numpy as np
worst=0
for i in range(20):
 for f,(_,P,_,_,ex) in v.sequence(i):
  F,K=f['F'],f['K']
  loc=np.flatnonzero(f['depth'])[f['sample']]
  assert len(set(loc))==800 and f['mask'].flat[loc].all()
  assert (f['line'][loc//180]==1).sum()==400
  for p in [P,ex[0][0],ex[1][0]]:
   ids,d,w=v.render(p,F,K)
   a,b,c=vector.render(p,F,K)
   hit=ids>=0
   assert np.array_equal(hit,a>0)
   assert np.array_equal(F[ids[hit]],b[hit.ravel()])
   worst=max(worst,abs(d[hit]-a[hit]).max(),abs(w[hit]-c[hit.ravel()]).max())
print('All 360 renders match hit and face identities. Maximum depth or weight discrepancy',worst)
