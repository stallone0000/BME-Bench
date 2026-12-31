import sys
sys.path[:0] = ['/workspace','/tests']
import numpy as np
import torch
from scans import scan,encode,CONFIG
from recon.pipeline import reconstruct,partitions, Stage
from recon.models.utils import sens_expand,sens_reduce

torch.set_num_threads(1)
np.random.seed(0)
torch.manual_seed(0)
for base in [1357,42197]:
    for i in range(len(CONFIG)):
        for j in range(2):
            (y,s,shot,noise), truth = scan(i,base+j)
            masks=list(partitions(y,shot))
            fit,val=masks[-2]
            for a,b in masks[:2]:
                assert not (a&b).any() and np.array_equal(a|b,fit)
            assert not (fit&val).any() and np.array_equal(fit|val,shot>=0)
            for a,b in masks:
                assert set(shot[a])==set(range(4))
print('Checked splits, 48 acquisitions')
to_ri=lambda x:torch.view_as_real(torch.from_numpy(x))
x=truth[0]
k=torch.view_as_complex(sens_expand(to_ri(x[:,None]),to_ri(s))).numpy()
adj=torch.view_as_complex(sens_reduce(to_ri(y),to_ri(s))).numpy()[:,0]
err=np.linalg.norm(k-encode(x,s))/np.linalg.norm(k)
ip=abs(np.vdot(k,y)-np.vdot(x,adj))/abs(np.vdot(k,y))
print('Forward relative error',err,'adjoint inner product error',ip)
assert err<1e-5 and ip<1e-5
original=Stage.forward
calls=[]
def monitor(self,*args):
    calls.append((self.mix.detach().softmax(0).tolist(),self.log_lam.detach().exp().item()))
    return original(self,*args)
Stage.forward=monitor
for i in [0,5,8]:
    inputs,_=scan(i,1357)
    calls.clear()
    reconstruct(*inputs)
    print('Regime',i+1,'stage calls',len(calls),'initial and selected weights, penalty',calls[0],calls[-1])
