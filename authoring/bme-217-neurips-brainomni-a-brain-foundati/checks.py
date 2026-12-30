import sys
sys.path[:0]=['/tests','/opt/array']
import numpy as np
from pathlib import Path
import torch
from scipy.fft import dct
from grade import score, epoch, PROFILES, field, RVQ

torch.manual_seed(0)
rng=np.random.default_rng(6128394)
p,j=epoch(rng,PROFILES[-1])
L=field(p['query'],p['gain'])
q=p['query'].reshape(64,2,17)/np.sqrt(17)
maps=np.exp(q)/np.exp(q).sum(-1,keepdims=True)
np.testing.assert_allclose(L,(maps[:,0,:16]-maps[:,1,:16])*p['gain'][:,None],rtol=1e-12,atol=1e-12)
assert np.max(abs(dct(j,norm='ortho')[p['psd']==0]))<1e-12
for kind in range(3):
    assert abs(L[p['kind']==kind].mean(0)).max()<1e-12
w=np.zeros((16,64,4),np.int64)
w[:,:,3]=-1
w[:,:,1]=np.arange(64)
w[:,:,2]=rng.integers(0,256,(16,64))
w[:,:,3].flat[:int(p['budget'])-1024]=13
receiver=RVQ().decode(torch.from_numpy(w)).numpy()
signs=2*((w[:,:,:,None]>>np.arange(8))&1)-1
manual=(signs*(w[:,:,:,None]>=0)*np.array([1.6,.8,.4,.2])[None,None,:,None]).sum(2).reshape(16,-1)
np.testing.assert_allclose(receiver,manual,atol=4e-7)
path=Path('/tmp/test.npz')
def measure(z,w):
    np.savez(path,z=z,words=w)
    return score(p,j,path)
errors=measure(j,w)
assert errors[:2]==[0,0]
y=L@j
diff=L@receiver-y
window=.54-.46*np.cos(2*np.pi*np.arange(512)/512)
def spec(a):
    return np.abs(np.fft.rfft(a*window,norm='ortho'))
np.testing.assert_allclose(errors[2:], [abs(diff).mean(),abs(spec(y+diff)-spec(y)).mean(),abs(np.diff(diff)).mean()],atol=1e-7)
print('Independent field calibration, type centering, DCT support, exact capacity, byte order and loss checks passed')
for mode in ['budget','prefix','missing-base','overflow','negative','dtype','shape','nan','peak']:
    z=j.copy()
    u=w.copy()
    if mode=='budget':u[-1,-1,3]=0
    if mode=='prefix':u[0,0,2]=-1
    if mode=='missing-base':u[0,0,1]=-1
    if mode=='overflow':u[0,0,0]=256
    if mode=='negative':u[0,0,0]=-2
    if mode=='dtype':u=u.astype(np.float64)
    if mode=='shape':u=u[:15]
    if mode=='nan':z[0,0]=np.nan
    if mode=='peak':z[0,0]=10.01
    try:
        measure(z,u)
    except AssertionError:
        print(mode,'rejected')
    else:
        raise RuntimeError(mode)
