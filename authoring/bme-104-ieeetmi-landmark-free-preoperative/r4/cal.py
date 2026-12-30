import sys
sys.path.insert(0,'/tests')
from metrics import *
import views
from pathlib import Path
s=Path('/tests/views.py').read_text().replace('X=V+B@(c+.65*h)+.055','exact=V+B@(c+.65*h)\n        X=exact+.055').replace('yield dict(fixed','yield exact,dict(fixed')
exec(s,vars(views))
for seed in sys.argv[1:]:
 views.SEED=int(seed)
 a=[]
 for i in range(20):
  A=0
  for X,f,t in views.sequence(i):
   Xt,P,scale,R,_=t
   tr=(P-Xt@R.T).mean(0)
   u,_,v=np.linalg.svd(f['V'].T@center(P))
   errors,A=scores(f,t,(scale,(u@v).T,P.mean(0)),(scale,R,X@R.T+tr),X,A)
   a.append(errors)
 print(seed,np.array([np.max(np.mean(np.reshape(a,(-1,n,6)),1),0) for n in (120,12,6)]),flush=True)
