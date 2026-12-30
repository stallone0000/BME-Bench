"""Coverage audit run against a freshly generated private suite."""
import sys, json, numpy as np
from pathlib import Path
sys.path.insert(0,'/tests')
from build_suite import generate_suite
from worker import KEYS
generate_suite('/tmp')
data=np.load('/tmp/suite.npz')
meta=json.loads(Path('/tmp/manifest.json').read_text())['meta']
stats=dict(cases=len(meta),moving=0,tied_endpoint_different_past=0,upstream_size=0,disconnected=0,max_bond_drift=0.,max_anchor_drift=0.,max_hidden_motion=0.,n14=0,zero_edges=0)
seen=set()
for i,m in enumerate(meta):
    c={k:data[f'c{i}_{k}'] for k in KEYS}
    x=np.concatenate((c['history'],c['xyz'][:,None]),1)
    H,_,L,_=x.shape
    n=len(c['obs'])
    seen.update(map(int,c['kinds'][:n]))
    stats['n14']+=int(n==14)
    stats['upstream_size']+=int(L==63)
    motion=float(np.max(np.linalg.norm(x[:,:3]-x[:,3:],axis=-1)))
    stats['max_hidden_motion']=max(stats['max_hidden_motion'],motion)
    stats['moving']+=int(motion>1e-8)
    stats['tied_endpoint_different_past']+=int(any(np.max(abs(x[a,3]-x[b,3]))<1e-12 and np.max(abs(x[a,:3]-x[b,:3]))>1e-8 for a in range(H) for b in range(a)))
    stats['max_anchor_drift']=max(stats['max_anchor_drift'],float(abs(x[:,:,n:]-x[0,0,n:]).max()))
    a,b=c['graph'].nonzero()
    stats['max_bond_drift']=max(stats['max_bond_drift'],float(np.ptp(np.linalg.norm(x[:,:,a]-x[:,:,b],axis=-1),axis=(0,1)).max()))
    g=c['graph'][:n,:n]
    stats['zero_edges']+=int(g.sum()==0)
    stats['disconnected']+=int(not (np.linalg.matrix_power(g+np.eye(n),n)[0]>0).all())
stats['types']=sorted(seen)
print(json.dumps(stats,indent=2))
