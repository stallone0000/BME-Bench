import hashlib
from pathlib import Path
import os
import resource
import sys
import subprocess
import tempfile
import time
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phantom import generate, PROFILES
from seal import HASHES

POOL=np.array([.66,.385,.755,.416,.48,.187])
LIMIT=np.array([.705,.459,.893,.438,.509,.204])

def check(x):
    if not x: raise ValueError("Protocol violation")

def prepare(folder):
    workspace=Path('/workspace')
    (folder/'models').mkdir()
    for name,sha in HASHES.items():
        if name=='prefix': continue
        data=(workspace/name).read_bytes()
        if name.endswith('var_eeg.py'):
            submitted=data
            data=data[:HASHES['prefix']]
        check(hashlib.sha256(data).hexdigest()==sha)
        (folder/name).write_bytes(data)
    sys.path.insert(0,str(folder))
    from calibration import screen, instrument
    net=instrument()
    (folder/'models/var_eeg.py').write_bytes(submitted)
    (folder/'inverse.py').write_bytes((workspace/'inverse.py').read_bytes())
    (folder/'worker.py').write_bytes((HERE/'worker.py').read_bytes())
    return net,screen

def exchange(proc,folder,p):
    n=p['eeg'].shape[1]
    np.savez(folder/'input.npz',**p)
    proc.stdin.write(b'next\n')
    proc.stdin.flush()
    def read(shape,dtype):
        raw=proc.stdout.read(int(np.prod(shape))*np.dtype(dtype).itemsize)
        x=np.frombuffer(raw,dtype=dtype).reshape(shape)
        check(np.isfinite(x).all())
        return x
    return read((n,6,6),'d'), read((n,6,8),'d'),read((n*6,4,8,8),'f')

@torch.no_grad()
def audit(net,m,fields):
    # All levels checked using masked teacher context, including the last.
    q=net.vae_quant_proxy[0]
    cond=torch.tensor(m.reshape(-1,8),dtype=torch.float32)
    for e,f in zip(cond.split(96),torch.tensor(fields).split(96)):
        context=[]
        for i,side in enumerate(net.patch_nums[1:]):
            small=torch.nn.functional.interpolate(f[:,i:i+1],size=side,mode='area')
            context.append(small.flatten(2).transpose(1,2))
        values=net(torch.cat(context,dim=1),e).softmax(-1)@q.embedding.weight
        levels=[values[:,a:b].reshape(len(e),1,side,side)
                for (a,b),side in zip(net.begin_ends,net.patch_nums)]
        reference=torch.cat(q.embed_to_fhat(levels),dim=1)
        check(torch.max(torch.abs(f-reference))<=2e-4)

def metrics(net,screen,pr,m,fields,e,z):
    n,r=z.shape
    j=6
    check((pr>=0).all() and (pr<=1+1e-7).all() and np.max(abs(pr.sum(2)-1))<=1e-6)
    check(abs(m).max()<=12 and abs(fields).max()<=10)
    audit(net,m,fields)
    truth=screen(torch.tensor(e,dtype=torch.float32)).numpy().astype(float)
    view=fields[:,-1].astype(float).reshape(n,j,8,8).clip(-1,1)
    weight=pr[:,0]
    y=np.einsum('nj,njxy->nxy',weight,view)
    tag=np.eye(j)[z]
    a=(weight[:,:,None]*m).sum(1)
    log=-np.log(np.maximum(1e-12,pr[np.arange(n)[:,None],np.arange(r),z])).mean()
    return np.array([np.sqrt(np.mean((a-e)**2)), ((pr-tag)**2).sum(2).mean(),log,
        np.sqrt(((y-truth)**2).mean()),
        np.sqrt(((weight[:,:,None,None]*view-tag[:,0,:,None,None]*truth[:,None])**2).sum(1).mean()),
        np.sqrt((((pr**2)*(1-tag)).sum(-1)*np.mean(y*y,(1,2))[:,None]).mean())])

def run(seed):
    torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    rows=[]
    with tempfile.TemporaryDirectory() as root:
        folder=Path(root)
        net,screen=prepare(folder)
        folder.chmod(0o755)
        with subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,user=65534,group=65534,extra_groups=[]) as proc:
            try:
                for i in range(len(PROFILES)):
                    p,e,z=generate(i,seed)
                    row=metrics(net,screen,*exchange(proc,folder,p),e,z)
                    rows.append(row)
                    print(i,*row,'elapsed',round(time.monotonic()-start,2),flush=True)
            finally:
                proc.stdin.close()
                if proc.poll() is None and len(rows)<len(PROFILES): proc.kill()
            check(proc.wait(timeout=10)==0)
    print('pool',*np.mean(rows,0),'rss',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,flush=True)
    return np.array(rows)

if __name__=='__main__':
    result=run(88623571)
    check(np.all(result<=LIMIT) and np.all(result.mean(0)<=POOL))
