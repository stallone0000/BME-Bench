import resource
import time
import sys
import numpy as np
import torch
from phantom import generate, PROFILES
sys.path.insert(0,'/workspace')
from calibration import screen, instrument
import inverse

def check(x):
    if not x: raise ValueError("Protocol violation")

@torch.no_grad()
def audited(net,e):
    # Independently replay the full masked sequence at each prefix.
    q=net.vae_quant_proxy[0]
    words=[]
    for i,side in enumerate(net.patch_nums):
        x=e.new_zeros(len(e),net.L-1,1)
        for k in range(i):
            a,b=net.begin_ends[k+1]
            f=q.embed_to_fhat(words+[e.new_zeros(len(e),1,l,l) for l in net.patch_nums[i:]])[k]
            x[:,a-1:b-1]=torch.nn.functional.interpolate(f,size=net.patch_nums[k+1],mode='area').flatten(2).transpose(1,2)
        a,b=net.begin_ends[i]
        logits=net(x,e)[:,a:b]
        words.append((logits.softmax(-1)@q.embedding.weight).view(len(e),1,side,side))
    return torch.cat(q.embed_to_fhat(words),dim=1)

def metrics(net,p,e,z):
    n,r=z.shape
    j=len(p['initial'])
    pr,m=inverse.infer(p)
    for x,shape in ((pr,(n,r,j)),(m,(n,j,8))):
        check(type(x) is np.ndarray and x.shape==shape and x.dtype in (np.float32,np.float64))
        check(np.isfinite(x).all())
    pr=pr.astype(float)
    m=m.astype(float)
    check((pr>=0).all() and (pr<=1+1e-7).all() and np.max(abs(pr.sum(2)-1))<=1e-6)
    check(abs(m).max()<=12)
    cond=torch.tensor(m.reshape(-1,8),dtype=torch.float32)
    outputs=[]
    for chunk in cond.split(96):
        y=net.render(chunk.clone())
        check(type(y) is torch.Tensor and y.dtype==torch.float32 and y.shape==(len(chunk),4,8,8))
        check(torch.isfinite(y).all() and y.abs().max()<=10)
        outputs.append(y.detach().clone())
    fields=torch.cat(outputs)
    idx=torch.arange(0,len(cond),max(1,len(cond)//32))
    check(torch.max(torch.abs(fields[idx]-audited(net,cond[idx])))<=2e-4)
    truth=screen(torch.tensor(e,dtype=torch.float32)).numpy().astype(float)
    view=fields[:,-1].numpy().astype(float).reshape(n,j,8,8).clip(-1,1)
    weight=pr[:,0]
    y=np.einsum('nj,njxy->nxy',weight,view)
    tag=np.eye(j)[z]
    a=(weight[:,:,None]*m).sum(1)
    log=-np.log(np.maximum(1e-12,pr[np.arange(n)[:,None],np.arange(r),z])).mean()
    return np.array([np.mean((a-e)**2), ((pr-tag)**2).sum(2).mean(),log,
        ((y-truth)**2).mean(),
        ((weight[:,:,None,None]*view-tag[:,0,:,None,None]*truth[:,None])**2).sum(1).mean(),
        (((pr**2)*(1-tag)).sum(-1)*np.mean(y*y,(1,2))[:,None]).mean()])

def run(seed):
    torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)
    net=instrument()
    start=time.monotonic()
    rows=[]
    for i in range(len(PROFILES)):
        row=metrics(net,*generate(i,seed))
        rows.append(row)
        print(i,*row,'elapsed',round(time.monotonic()-start,2),flush=True)
    print('pool',*np.mean(rows,0),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
    return np.array(rows)

if __name__=='__main__':
    run(631199)
