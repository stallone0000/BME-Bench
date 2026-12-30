"""Independent audit of recording coordinates, bath inventory and noise, private only."""
from pathlib import Path
import sys
import numpy as np
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(t/'environment'))
import column
exec((t/'solution/inverse.py').read_text(),column.__dict__)
src=t/'tests/phantom.py'
ns={'__file__':str(src)}
exec(src.read_text().replace('return batch, theta_true','return batch, theta_true, gain, wiring, noise'),ns)
d,theta,gain,wiring,noise=ns['build_cohort'](7509834,24)
B,N,R,M=d['leak'].shape
np.testing.assert_allclose(np.linalg.norm(d['basis'],axis=-1),1,atol=1e-12)
np.testing.assert_allclose(np.linalg.norm(d['basis'].reshape(B,N//4,4,-1).mean(2),axis=-1),.014,atol=1e-12)
for key in ('use','drive','initial','recovery'):
    assert (d[key]==d[key][:,np.arange(N)//4*4]).all()
np.testing.assert_array_equal(np.sort(wiring.reshape(B,N).reshape(B,N//4,4),axis=-1).reshape(B,N),np.tile(np.arange(N),(B,1)))
print('port permutation histogram',np.bincount((wiring%4).reshape(-1,4)[:,0]))
assert np.all((d['dose']>=0)) and np.all(d['dose'].sum(1)<=1)
log=column._condition(d,theta.reshape(-1,4).T[:,None,:],True).reshape(B,N,R,M,2)
sig=log*gain[...,None,None,None]
mat=np.zeros((B,N,R,M,N))
for s in range(B):
    for group in range(N//4):
        for port in range(4):
            a=group*4+port
            mat[s,a,:,:,wiring[s,group,port]]=1-d['leak'][s,a]
            mat[s,a,:,:,wiring[s,group,port^1]]=d['leak'][s,a]
np.testing.assert_allclose(mat.sum(-1),1.)
pred=np.einsum('barij,barmn,bnrmj->barmi',d['sensor'],mat,sig,optimize=True)
rec=np.linalg.solve(d['color'][:,:,:,None],(d['obs']-pred)[...,None])[...,0]
assert (np.isnan(rec[...,0])==np.isnan(rec[...,1])).all()
print('noise recovery error',np.nanmax(abs(rec-noise)))
assert np.nanmax(abs(rec-noise))<1e-8
print('fraction missing',np.mean(~np.isfinite(rec)))
# Split biological coordinates from detector coordinates. Reindexing the
# entire physical system must simply reindex both output trajectories.
exec((t/'environment/network.py').read_text()+(t/'solution/connect.py').read_text())
base=replay(d,theta)
p=wiring.reshape(B,N)
s=np.arange(B)[:,None]
scrambled=dict(d)
for k in ('basis','initial','drive','recovery','use','start','probe','sham'):
    scrambled[k]=d[k][s,p]
for k in ('weight','lag'):
    scrambled[k]=d[k][s[:,:,None],p[:,:,None],p[:,None,:]]
reindexed=replay(scrambled,theta[s,p])
print('relabeling max absolute error',np.max(abs(reindexed-base[s,p])))
np.testing.assert_allclose(reindexed,base[s,p],atol=2e-7,rtol=2e-7)
