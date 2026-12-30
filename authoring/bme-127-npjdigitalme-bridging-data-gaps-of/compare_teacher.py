from pathlib import Path
import sys
sys.path[:0]=['/workspace','/frozen']
import torch,numpy as np
def load(folder):
    path=Path(folder)/'audit.py'
    ns={'__file__':str(path)}
    exec(path.read_text().split('\ninterface()')[0],ns)
    return ns
old,new=load('/frozen'),load('/tests')
peak=0
for i in range(12):
    (_,_,k),_,data=old['make'](i)
    d=data[-1].numpy()
    u=1/np.bincount(d)[d]
    A=np.stack([np.ones(k)]+[.35+1.30*((np.arange(k)>>h)%2) for h in range(3)])
    def trajectory(ns):
        torch.manual_seed(27043+i*123)
        models=(ns['LSTMBasedModel'](1,3,6,10),ns['AutoregressiveDecoder'](20,6),ns['ConditionLinearDiscriminator'](k+1,1,20,12))
        return list(ns['trajectory']([m.double().eval() for m in models],data,A,u))
    a,b=trajectory(old),trajectory(new)
    for aa,bb in zip(a,b):
        for x,y in zip(aa,bb):
            peak=max(peak,abs(x-y).max())
            np.testing.assert_allclose(x,y,atol=2e-9,rtol=2e-8)
    print(i,peak,flush=True)
