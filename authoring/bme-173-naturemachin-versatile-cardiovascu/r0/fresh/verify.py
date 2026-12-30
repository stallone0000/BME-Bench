import sys
import time
import os
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).parent))
from phantom import simulate, REGIMES
from limits import CAPS, POOL

sys.path.insert(0,'/workspace')
from network import Backbone

def require(test, why):
    if not test:
        raise ValueError(why)

def read(root, name, shape):
    f=root/(name+'.npy')
    size=int(np.prod(shape))*8
    require(f.is_file() and not f.is_symlink() and f.stat().st_size<=size+1024,name)
    with f.open('rb') as stream:
        require(np.lib.format.read_magic(stream)==(1,0),name)
        layout,order,dtype=np.lib.format.read_array_header_1_0(stream)
        require(layout==shape and dtype==np.dtype('<f8'),name)
        data=np.fromfile(stream,dtype=dtype,count=size//8).reshape(shape, order='F' if order else 'C')
    require(np.isfinite(data).all(),name)
    return data

def frozen():
    torch.manual_seed(123)
    torch.set_num_threads(1)
    net=Backbone(dict(channels=48,nheads=4,layers=2,diffusion_embedding_dim=48,num_steps=50),'cpu',256)
    pars=np.fromfile('/workspace/weights.bin','<f4')
    for tensor in net.state_dict().values():
        tensor.copy_(torch.tensor(pars[:tensor.numel()].reshape(tensor.shape)))
        pars=pars[tensor.numel():]
    return net.eval()

@torch.inference_mode()
def replay(net,a,submitted):
    K,C,L=a['atlas'].shape
    R=len(a['probe'])
    target=a['target']
    slots=a['channels']
    dest=target if target not in slots else 3
    packed=torch.zeros((K,R,4,L))
    for j,m in enumerate(slots):
        packed[:,:,m]=torch.tensor(a['atlas'][:,j,None])
    if dest==3:
        packed[:,:,target,a['gap']]=-2.5
    mask=torch.full((256,256),-torch.inf)
    for j in range(4):
        for m in [*slots,j]:
            mask[j*L:(j+1)*L,m*L:(m+1)*L]=0.
    alpha=np.cumprod(1-np.linspace(.01,np.sqrt(.5),50)**2)
    z=torch.tensor(a['probe']).expand(K,R,L)
    require(np.max(abs(submitted[:,:,0]-z.numpy()))<=3e-5,'initial latent')
    for u,t in enumerate(range(48,0,-8)):
        packed[:,:,dest]=z
        pred=net(packed.reshape(-1,1,256),torch.full((K*R,),t),mask,dest,target).reshape(K,R,L)
        scale=float(np.sqrt((1-alpha[t-8])/(1-alpha[t])))
        z=scale*z+float(np.sqrt(alpha[t-8])-scale*np.sqrt(alpha[t]))*pred
        require(np.max(abs(submitted[:,:,u+1]-z.numpy()))<=3e-5,'trajectory')
    return submitted[:,:,-1].copy()

def metrics(a,k,truth,mass,bank):
    target=a['target']
    k=k.ravel()
    w=mass.reshape(len(k),-1)
    require((w>=0).all() and (w<=1).all() and np.max(abs(w.sum(1)-1))<=1e-6,'probability')
    w=w/w.sum(1,keepdims=True)
    if target in a['channels']:
        j=list(a['channels']).index(target)
        bank=np.where(a['gap'],bank,a['atlas'][:,j,None])
    if target==1:
        require(np.all((95+32*bank>=25)&(95+32*bank<=230)),'pressure bound')
    def err(x):
        x=x.reshape(len(x),-1)
        return np.sqrt(np.mean((w@x-x[k])**2))
    x=a['atlas']
    avg=bank.mean(1)
    physical=np.sqrt(np.mean((w@avg-truth[k])**2))
    distance=np.sqrt(np.mean((bank[:,None]-bank[None,:])**2,axis=(2,3)))
    energy=np.mean(np.sum(w*(distance[k]-.5*(w@distance)),axis=1))
    return np.array([err(x),err(np.diff(x)),err(bank),physical,energy])

def run(seed):
    start=time.monotonic()
    with tempfile.TemporaryDirectory() as folder:
        episodes=[]
        for i in range(len(REGIMES)):
            root=Path(folder)/str(i)
            root.mkdir()
            a,k,truth=simulate(i,seed)
            np.savez(root/'input.npz',**a)
            episodes.append((root,a,k,truth))
        subprocess.run([sys.executable,'-IB','/tests/runner.py',folder],check=True,timeout=420)
        print('inference',round(time.monotonic()-start,2),flush=True)
        net=frozen()
        scores=[]
        for i,(root,a,k,truth) in enumerate(episodes):
            K=len(a['atlas'])
            mass=read(root,'mass',(*k.shape,K))
            paths=read(root,'paths',(K,len(a['probe']),7,64))
            bank=replay(net,a,paths)
            result=metrics(a,k,truth,mass,bank)
            scores.append(result)
            print('case',i,*['%.9f'%v for v in result],flush=True)
        pooled=np.mean(scores,axis=0)
        print('pooled',*['%.9f'%v for v in pooled])
        print('elapsed',round(time.monotonic()-start,2))
        return np.all(pooled<=POOL) and np.all(np.array(scores)<=CAPS)

if __name__=='__main__':
    sys.exit(0 if run(80471441) else 1)
