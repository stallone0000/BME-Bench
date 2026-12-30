import time, sys, json
import numpy as np
import torch
import panel
from phantom import families,sample

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)

def rms(x):
    return np.sqrt(np.mean(x**2))

def means(x,lab,ng):
    s=np.zeros((ng,x.shape[1]))
    np.add.at(s,lab,x)
    n=np.bincount(lab,minlength=ng)
    return s/np.maximum(n[:,None],1),n

@torch.no_grad()
def score(model,inputs,truth,result):
    p,h=result
    n=len(p)
    y,l=truth
    b=inputs['block']
    assert isinstance(p,np.ndarray) and isinstance(h,np.ndarray)
    assert p.shape==y.shape and h.shape==(n,4,24)
    for v in (p,h):
        assert v.dtype in [np.float32,np.float64] and np.isfinite(v).all()
    assert p.min()>=0 and np.max(np.abs(p.astype(float).sum(1)-1))<=1e-5
    assert (h.astype(float)**2).mean((1,2)).max()<=.25**2
    z=panel.encode_panel(model,np.vstack((p,y)))
    z[:n]+=torch.tensor(h,dtype=torch.float32)
    r,q=(v.numpy().astype(float) for v in panel.readout(model,z))
    assert q.min()>0 and np.isfinite(r).all()
    anchor=unit(model.get_representation(panel.encode_panel(model,inputs['reference'])).numpy().astype(float))
    e=unit(r[:n])-unit(r[n:])
    ident=rms(e@anchor.T)
    centers,_=means(e,l,6)
    state=rms(e-centers[l])
    context=rms(means(e,b,len(inputs['standard']))[0])
    gene=np.sqrt(.5*np.mean(np.sum((np.sqrt(q[:n])-np.sqrt(y))**2,axis=1)))
    diff=np.log1p(q[:n]*1e4)-np.log1p(y*1e4)
    contrast,k=means(diff,(b//4*6+l)*2+(b%4>=2),96)
    ok=k.reshape(48,2).min(1)>=4
    de=rms((contrast[1::2]-contrast[::2])[ok])
    return np.array([ident,state,context,gene,de])

def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    net=panel.frozen()
    with np.load(panel.ROOT/'panel.npz') as f:
        atlas=dict(f)
    total=int(sys.argv[2])
    seed=int(sys.argv[1])
    out=[]
    t=time.monotonic()
    for j,(name,*_) in enumerate(families):
        row=[]
        for rep in range(total):
            inputs,truth=sample([seed,j,rep],j)
            inputs.update(atlas)
            ans=net.intervene(**{k:v.copy() for k,v in inputs.items()})
            row.append(score(net,inputs,truth,ans))
        out.append(np.mean(row,axis=0))
        print(name,*out[-1],flush=True)
    print('pooled',*np.mean(out,axis=0))
    print('elapsed',time.monotonic()-t)
    print('memory',open('/sys/fs/cgroup/memory.peak').read().strip())
if __name__=='__main__':
    main()
