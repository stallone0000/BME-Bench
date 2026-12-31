"""Compare the trimmed branches and scan to their original forward implementations."""
from pathlib import Path
import ast
import torch
import torch.nn as nn
from instrument import Temporal, Spatial, selective_scan_fn
torch.manual_seed(201)
def load_node(path,name):
    nodes = ast.walk(ast.parse(Path(path).read_text()))
    return next(n for n in nodes if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name)
scope=dict(torch=torch,nn=nn,selective_scan_fn=selective_scan_fn)
for path,name in [('/encoder.py','MultiScaleConv'),('/encoder.py','TimeSelfAttention'),
                  ('/spatial.py','forward_corev0')]:
    exec(compile(ast.Module([load_node(path,name)],type_ignores=[]),path,'exec'),scope)
with torch.no_grad():
    block = Temporal().eval()
    orig = scope['MultiScaleConv'](2,2,block.multi_scale.ablation)
    attn = scope['TimeSelfAttention'](2,1)
    attn.load_state_dict(block.attn.state_dict())
    for p in orig.parameters():
        p.zero_()
    for i in range(3):
        getattr(orig,'branch'+str(i+1))[0].weight[:2].copy_(
                getattr(block.multi_scale,'branch'+str(i+1))[0].weight)
        orig.fusion[0].weight[:,i*32:i*32+2].copy_(block.multi_scale.fusion[0].weight[:,i*2:i*2+2])
    x=torch.randn(8,2,12,10)
    y=x+orig(x)
    z=y+attn(y)
    torch.testing.assert_close(z,block(x))
    print('Encoder maximum difference',float((z-block(x)).abs().max()))
    print('Branch and attention RMS contributions',float((y-x).square().mean().sqrt()),float((z-y).square().mean().sqrt()))
    scan=Spatial()
    u=torch.rand(6,2,16,16)
    u[:,1]=1
    y=sum(scope['forward_corev0'](scan,u)).view_as(u)[:,0]
    torch.testing.assert_close(y,scan(u),rtol=0,atol=0)
    print('Scan maximum difference',float((y-scan(u)).abs().max()))
    print('State contribution RMS',float((y-4*.38*u[:,0]).square().mean().sqrt()))
