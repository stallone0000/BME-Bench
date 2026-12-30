import sys, json, numpy as np
sys.path[:0]=['/tests','/workspace']
import suite_gen
from core.models.exact import corrected
from pathlib import Path
stats=dict(n=0,upstream=0,disconnected=0,maximum_bond_drift=0.,maximum_anchor_drift=0.,
           moving=0,tied_endpoint_different_history=0,valid_rows=0,missing=0,coefficients=0)
types=set()
sq=np.zeros((2,2))
_,items,_=suite_gen.generate_full_suite(784193,1280)
for _,reg,c,(o,q) in items:
    n=len(o)
    x=np.concatenate((c['history'],c['xyz'][:,None]),axis=1)
    assert np.min(c['simplex'])>0 and np.max(abs(x))<100
    types.update(map(int,c['kinds'][:n]))
    stats['n']+=1
    stats['upstream']+=int(x.shape[2]==63)
    stats['valid_rows']+=n
    stats['coefficients']+=c['noise'].size
    stats['missing']+=int((c['noise']==0).sum())
    stats['moving']+=int(np.max(abs(x[:,0]-x[:,3]))>1e-8)
    stats['tied_endpoint_different_history']+=int(any(np.max(abs(x[a,3]-x[b,3]))<1e-12 and np.max(abs(x[a,:3]-x[b,:3]))>1e-8 for a in range(len(x)) for b in range(a)))
    stats['maximum_anchor_drift']=max(stats['maximum_anchor_drift'],float(abs(x[:,:,n:]-x[0,0,n:]).max()))
    a,b=c['graph'].nonzero()
    stats['maximum_bond_drift']=max(stats['maximum_bond_drift'],float(np.ptp(np.linalg.norm(x[:,:,a]-x[:,:,b],axis=-1),axis=(0,1)).max()))
    stats['disconnected']+=int(not (np.linalg.matrix_power(c['graph'][:n,:n]+np.eye(n),n)[0]>0).all())
    for i,obs in enumerate([c,corrected(c)]):
        dq=np.log(obs['simplex'])-np.log(q)
        sq[i,0]+=np.sum((obs['obs']-o)**2)/3
        sq[i,1]+=np.sum((dq-dq.mean(1,keepdims=True))**2)/13
stats.update(types=sorted(types),position_clr_rmse_before_after=np.sqrt(sq/stats['valid_rows']).tolist())
assert stats['maximum_anchor_drift']==0 and stats['maximum_bond_drift']<1e-10 and stats['upstream']==1280
print(json.dumps(stats,indent=2))
