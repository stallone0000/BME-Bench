from pathlib import Path
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange,repeat
from functools import partial
import math
sys.path.append('/workspace')
from reader import calibrated
import reader

# Evaluate the real upstream call path using its unfused scan at the CUDA ABI.
root = Path('/upstream')
src=(root/'tools/mamba/mamba_ssm/ops/selective_scan_interface.py').read_text()
exec(src[src.index('def selective_scan_ref('):src.index('class MambaInnerFnNoOutProj')])
def mamba_inner_fn_no_out_proj(xz,w,b,weight_x,weight_delta,A,B,C,D,delta_bias,delta_softplus):
    x,z=xz.chunk(2,dim=1)
    v=F.silu(F.conv1d(x,w,b,groups=w.shape[0],padding=w.shape[-1]-1)[:,:,:x.shape[-1]])
    row=F.linear(v.transpose(1,2),weight_x)
    dt,B,C=row.split([weight_delta.shape[-1],A.shape[1],A.shape[1]],-1)
    return selective_scan_ref(v,F.linear(dt,weight_delta).transpose(1,2),A,B.transpose(1,2),
                C.transpose(1,2),D,z,delta_bias,delta_softplus)
src=(root/'tools/mamba/mamba_ssm/modules/mamba_simple.py').read_text()
from typing import Optional
from torch import Tensor
exec(src[src.index('class Mamba('):src.index('class Block(')])
src=(root/'neural_methods/model/MsMamba.py').read_text()
trunc_normal_=nn.init.trunc_normal_
DropPath=lambda _:nn.Identity()
exec(src[src.index('def _init_weights('):])
torch.manual_seed(72)
a=MsMamba().eval()
b=calibrated()
weights=torch.load(root/'pretrained_models/MRNIRP_MSMamba.pth',map_location='cpu',weights_only=True)
a.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()})
for k,v in a.state_dict().items():
    assert torch.equal(v,b.state_dict()[k.replace('mamba','ssm')])
print('equal state entries',len(weights))
with torch.inference_mode():
 for _ in range(3):
    x=torch.randn(1,160,3,16,16)
    y=torch.randn(1,160,1,16,16)
    q=a(x,y)
    p=b(x,y)
    print('abs max and relative L2',float((p-q).abs().max()),float((p-q).norm()/q.norm()))
    assert (p-q).norm()/q.norm()<1e-4
