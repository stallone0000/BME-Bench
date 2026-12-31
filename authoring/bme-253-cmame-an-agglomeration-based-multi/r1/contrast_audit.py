"""Private consistency checks. Run in the task image from the solved workspace."""
import sys
sys.path[:0]=['/workspace','/tests']
import numpy as np
import bench, sheet
from estimate import Burst
rng=np.random.default_rng(9783)
n=bench.N
b=bench.B
inputs,q,clean,M,A,fault=bench.phantom([992,3],bench.CASES[3])
test=Burst(**inputs)
for shift in ([0.,0.],[-.32,.51],[.58,-.57]):
    params=np.zeros((b,14))
    params[:,:5]=[*shift,.13,-.12,.055]
    state=clean[:3].reshape(-1,b).T
    pred,J=test.camera(state,np.zeros((b,1,3*n*n)),params)
    y,x=np.indices((n,n)).reshape(2,-1)
    X=np.array([x,y]).T
    K=np.exp(-np.sum((X[None]-X[:,None]-shift)**2,axis=2)/(2*inputs['blur']**2))
    K/=K.sum(axis=1,keepdims=True)
    if not any(shift):np.testing.assert_allclose(K,sheet.camera(n,inputs['blur']),atol=1e-14)
    gain=np.exp(.13-.12*(x-7.5)/8+.055*(y-7.5)/8)
    np.testing.assert_allclose(pred.reshape(b,3,-1).transpose(1,2,0),gain[None,:,None]*(K@clean[:3]),atol=1e-14)
    for i in [0,1,2,3,4]:
        d=params.copy()
        d[:,i]+=1e-6
        diff=(test.camera(state,np.zeros((b,1,3*n*n)),d)[0]-pred)*1e6
        np.testing.assert_allclose(diff,J[:,1+i],atol=1e-6)
print('shifted PSF, gain and five optical partials OK')
assert max(bench.score(q,q,clean,clean,fault))==0
bad=4*np.arange(len(fault))+fault
e=np.zeros_like(q)
e[:,bad]=.05
v=bench.score(q+e,q,clean,clean,fault)
np.testing.assert_allclose(v[2:5],[.05,0,0],atol=1e-15)
e[:]=.05
v=bench.score(q+e,q,clean,clean,fault)
np.testing.assert_allclose(v[2:5],[0,0,0],atol=1e-15)
e=rng.normal(0,.02,size=q.shape)
late=clean.copy()
late[-1]+=rng.normal(0,.01,size=q.shape)
v=bench.score(q+e,q,late,clean,fault)
def rms(z):return np.sqrt(np.mean(z**2)) if z.size else 0.
out=[[] for _ in v]
for j in range(b):
    out[0].append(rms(e[q[:,j]>=.22,j]))
    out[1].append(rms(e[q[:,j]<.035,j]))
    f=bad[j//4]
    intact=[k for k in range(j//4*4,j//4*4+4) if k!=f]
    out[2 if j==f else 3].append(rms(e[:,j]-e[:,intact].mean(1)))
    out[4].append(rms(late[-1,:,j]-clean[-1,:,j]))
    charge=0
    for y in range(0,16,4):
        for x in range(0,16,4):
            charge+=abs(e[:,j].reshape(n,n)[y:y+4,x:x+4].sum())
    out[5].append(charge/q[:,j].sum())
np.testing.assert_allclose(v,list(map(np.mean,out)),atol=1e-15)
print('six losses checked against scalar implementation, common offset and isolated fault OK')
