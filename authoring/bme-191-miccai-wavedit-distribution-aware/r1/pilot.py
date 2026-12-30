import sys,time
sys.path[:0]=['/workspace','/tests']
from service import *
from reference import truth
import numpy as np
torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.set_default_dtype(torch.float64)
def mae(x):return x.abs().mean().item()
def errors(s, outputs, targets, active):
    m,j,h=outputs
    M,I,H=targets
    d=fold(encode(j-I))/s.scale
    mid=fold(m-M)/(.01+.81*s.scale.square()).sqrt()
    return [mae((j-I)*(1+(s.atlas>.12).double()))/(1+(s.atlas>.12).double().mean().item()),mae(d[:,1:][active[:,1:]]),mae(mid[active]),mae(h-H),mae(d[:,0][active[:,0]])]
t=time.monotonic()
for seed in map(int,sys.argv[1:]):
 for k,name in enumerate(PROTOCOLS):
    s=Study(name,seed+k)
    ref=atlas=s.atlas
    for stage in range(3):
        f=s.field(stage,atlas)
        out=VolumeFlow().sample(f,s.noise,atlas,s.scale,32)
        tar=truth(s.field(stage,ref))
        print(seed,name,stage,*['%.6g'%x for x in errors(s,out,tar,~f.acquired)],round(time.monotonic()-t,2),flush=True)
        atlas=s.next_atlas(*out[1:])
        ref=s.next_atlas(*tar[1:])
