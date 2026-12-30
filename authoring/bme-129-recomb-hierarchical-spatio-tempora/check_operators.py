import ast
from pathlib import Path
import torch
from einops import rearrange,repeat
from models import scan,component_window_partition,component_window_reverse,Encoder
from rotary import apply_rotary_emb
torch.manual_seed(7)
fn = '/upstream/FunctionalMamba/mamba/mamba_ssm/ops/selective_scan_interface.py'
tree = ast.parse(Path(fn).read_text())
tree.body=[n for n in tree.body if getattr(n,'name','')=='selective_scan_ref']
exec(compile(tree,fn,'exec'))
u=torch.randn(10,64,4,dtype=torch.float64)
d=.13+.19*torch.sigmoid(2*u[...,:1]-u[...,1:2])
y=selective_scan_ref(u.mT.float(),d.expand_as(u).mT.float(),-torch.ones(4,1),
                     (-torch.expm1(-d)/d).mT.float(),torch.ones(4,1))
diff=(y.mT-scan(u)).abs().max()
print('scan max absolute error',diff.item())
assert diff<2e-6
x=torch.randn(3,16,16,4,dtype=torch.float64)
assert torch.equal(component_window_reverse(component_window_partition(x,4),4,16,16),x)
for sym in (False,True):
    f=torch.randn(16,2,dtype=x.dtype).repeat_interleave(2,-1)
    r=apply_rotary_emb(f,apply_rotary_emb(f,x,sym=sym),sym=sym,reverse=True)
    print('sym',sym,'round-trip max absolute error',(r-x).abs().max().item())
    assert torch.allclose(x,r,rtol=0,atol=1e-12)
e=Encoder()
x=torch.randn(8,16,16,dtype=torch.float64,requires_grad=True)
v=torch.randn_like(x)
def objective(x):
    return sum(t.square().mean() for t in e(x))
objective(x).backward()
deriv=(x.grad*v).sum()
fd=(objective(x+v*1e-5)-objective(x-v*1e-5))/2e-5
print('directional gradient difference',(fd-deriv).abs().item())
assert (fd-deriv).abs()<1.e-7
