import sys
sys.path.insert(0,'/tests')
from metrics import *
import views
from pathlib import Path
s=Path('/tests/views.py').read_text().replace('X=V+B@(c+.65*h)+.055','exact=V+B@(c+.65*h)\n        X=exact+.055').replace('yield dict(fixed','yield exact,dict(fixed')
s=s.replace('    D=np.concatenate','''    if e<3:
        nuisance=np.concatenate(parts[:-1],2).reshape(3*m,-1)
        fields=parts[-1].reshape(3*m,6)
        projection=fields-nuisance@np.linalg.lstsq(nuisance,fields,rcond=None)[0]
        singular[e].append(np.linalg.svd(projection,compute_uv=False)[-1]/np.sqrt(m))
    D=np.concatenate''')
exec(s,vars(views))
for seed in sys.argv[1:]:
 views.SEED=int(seed)
 views.singular=[[],[],[]]
 a=[]
 for i in range(20):
  for X,f,t in views.sequence(i):
   E=edges(f['F'])
   a.append(100*rms((length(X,E)-length(t[0],E))/length(f['V'],E)))
 print(seed,'strain',[float(np.max(np.mean(np.reshape(a,(-1,n)),1))) for n in (120,12,6)],'min projected singular values',np.min(views.singular,axis=1),flush=True)
