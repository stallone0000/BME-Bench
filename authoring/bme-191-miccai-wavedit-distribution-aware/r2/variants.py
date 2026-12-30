import sys, types
from pathlib import Path
import torch
body = Path('/audit/v1.sh').read_text().split("<<'PY'\n")[1].rsplit('\nPY',1)[0]
import numpy as np
import time
sys.path[:0]=['/workspace','/tests']
from hidden_physics import *
from dense_reference import solve_dense_reference
from flow import VolumeFlow
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.set_grad_enabled(False)
configs=[
(.004,5,7,3),(.003,5,8,4),(.005,5,8,4),(.003,4,7,3),(.003,4,5,2),(.004,4,6,2),(.004,5,9,4),(.004,6,9,4),
(.003,5,9,4),(.004,4,6,3)]
modules=[]
for off,pred,corr,lag in configs:
    m=types.ModuleType("sampling")
    exec(body.replace("1.004",str(1+off)).replace("state, 5)",f"state, {pred})").replace("state, 7)",f"state, {corr})").replace("i >= 3",f"i >= {lag}"),m.__dict__)
    modules.append(m)
for k,name in enumerate(REGIMES):
    seed,sub=106,0
    gen = torch.Generator().manual_seed(seed+k*10000)
    P,truth=build_phantom_and_truth(STUDY_SHAPES[name][sub],name,sub,gen)
    p=haar_dwt_3d(P)
    z=torch.randn(p.shape,generator=gen)
    sigma=build_sigma(p.shape,name,gen)
    ac,obs,mat=scan(truth,[0],sub)
    f=HiddenPreviewField(z,p,sigma,ac,obs,name,0,seed+100000+k*10000,mat,torch.zeros_like(p))
    tar=solve_dense_reference(f)
    for cfg,m in zip(configs,modules):
        sys.modules['sampling']=m
        out=VolumeFlow().sample(f,z,P,sigma,32)
        print(name,*cfg,*['%.4g'%x for x in compute_preview_metrics(P,f,*out,*tar)],flush=True)
