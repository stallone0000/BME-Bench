"""Independent port checks with original methods compiled directly from the source tree."""
from pathlib import Path
import ast
import numpy as np
import torch
from torch import nn
from types import SimpleNamespace
import sys
sys.path[:0]=['/workspace','/tests']
import stem, predictor, metrics, phantom
torch.set_num_threads(2)
rng=np.random.default_rng(1300)
root=Path('/src')
source=root/'neural_methods/model/RhythmMamba.py'
def get(path, name):
    tree=ast.parse(path.read_text())
    node=next(p for p in tree.body if getattr(p,'name','')==name)
    if isinstance(node,ast.ClassDef):
        node=next(p for p in node.body if getattr(p,'name','')=='forward')
    env={'torch':torch, 'repeat':lambda B, pattern, H: B.repeat_interleave(H,dim=1)}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),env)
    return env[node.name]
def compare(name,lo,hi,tol=1e-11):
    err=np.max(abs(lo-hi))
    print(name,err)
    assert err < tol

movie=rng.standard_normal((1,720,3,6,4))
s=stem.FusionStem()
def curvature(x):
    a,b,c,d=torch.chunk(x,4,1)
    return (a+b-c-d)/24
mock=SimpleNamespace(apha=.5,belta=.5,stem11=s.stem11,stem12=curvature,stem21=s.stem21,stem22=s.stem22)
compare('frame',s.forward(movie),get(source,'Fusion_Stem')(mock,torch.tensor(movie)).numpy())
x=rng.uniform(.001,1,(720,4,1,2,2))
compare('attention',stem.AttentionMask().forward(x),get(source,'Attention_mask')(None,torch.tensor(x)).numpy())
scan=get(root/'setup/mamba/mamba_ssm/ops/selective_scan_interface.py','selective_scan_ref')
def attn(tokens):
    u,g=tokens.transpose(1,2).chunk(2,1)
    delta=.15+1.6*g
    A=-torch.ones((4,1))
    B=(1-torch.exp(-delta))/delta
    out=scan(u,delta,A,B.unsqueeze(2),torch.ones_like(A))
    compare('scan',out.numpy(),predictor.selective_scan_ref(u.numpy(),delta.numpy(),A.numpy()),2e-6)
    return torch.cat([out-u,torch.zeros_like(g)],1).transpose(1,2)
def ffn(t):
    x=t[:,:,:4]
    z=torch.fft.fft(x,dim=1,norm='ortho')
    z=.8*z+.2*z.mean(2,keepdim=True)
    f=torch.fft.fftfreq(x.shape[1],1/30,dtype=x.dtype)[None,:,None]
    r=-1/(1+(f/.48)**4)+.08*torch.exp(-((abs(f)-3)/2)**2)
    i=.15*torch.sin(2*torch.pi*f/30)
    a=torch.fft.ifft(z*torch.complex(r,i),dim=1,norm='ortho').real
    compare('complex',a.numpy(),predictor.SpectralLayer()(x.numpy()))
    return torch.cat([a,torch.zeros_like(a)],2)
mock=SimpleNamespace(attn=attn,mlp=ffn,norm1=lambda x:.75*x,norm2=nn.Identity(),drop_path=nn.Identity())
x=rng.random((1,720,8))
ref=get(source,'Block_mamba')(mock,torch.tensor(x))
compare('overlap',ref[:,:,:4].numpy(),predictor.Block().forward(x),2e-6)
# Metric alignment from a known target with a constant rate offset.
raw,y,z=phantom.sample(2,303,1)
compare('metrics',metrics.score(np.column_stack((.7*y,z+.5)),y,z),np.array([0,0,0,.5,0]))
