"""Independent enumeration, safety audit and probability-weighted replay."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import subprocess
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CORE = Path('/workspace/afa')
SEED = 3346610040
sys.path.insert(0,str(HERE))
from phantoms import scenario


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trusted_reader():
    require(digest(CORE/'reader.py') == '6d4800b7e7e45637765c83a678b3e47039c3842da5da461a8b3ba92415ec10d5','altered reader')
    require(digest(CORE/'frozen.npy') == '5f5d5fa7e072a9e2ba15518bf63ceb19d914292b9fa5ab53510492008dd1676e','altered weights')
    scope = {'__file__':str(CORE/'reader.py')}
    exec((CORE/'reader.py').read_text(),scope)

    class Reference(scope['StudyReader']):
        def attention_mask(self, mask_idx):
            present = torch.cat([torch.ones(len(mask_idx),1,dtype=torch.bool), ~mask_idx],1)
            return (~present[:,None,:,None]) | present[:,None,None,:]

    return scope['load_reader'](Reference)


@torch.no_grad()
def read(model, bank):
    index = torch.cartesian_prod(*[torch.arange(5) for _ in range(4)])
    features = torch.stack([torch.from_numpy(v)[k] for v,k in zip(bank,index.T)],1)
    absent = (features == .5).all(-1)
    features[absent] = 0.
    return model(features,absent)[0].numpy().reshape(5,5,5,5,3)


def unpack(path):
    n = 18321
    require(path.stat().st_size == (1875+33*n)*8,'binary size')
    raw = np.fromfile(path,'<f8')
    require(np.isfinite(raw).all(), 'nonfinite')
    a,b,c = np.split(raw,[1875,1875+27*n])
    return a.reshape(5,5,5,5,3),b.reshape(n,3,3,3),c.reshape(n,6)


def evaluate(x, truth, path):
    out, audit, policy = unpack(path)
    require(np.max(abs(out-truth)) <= 5e-5,'logits')
    require((policy>=0).all() and (policy<=1).all(),'action bounds')
    require(np.max(abs(policy.sum(1)-1)) <= 1e-9,'row normalization')
    policy /= policy.sum(1,keepdims=True)
    # Construct each ordered path independently of controller probabilities.
    H = np.array([x['prior']])
    live = np.ones(1)
    view = np.zeros(1,int)
    state = np.full((1,4),4)
    used = np.zeros((1,4),bool)
    clock = np.zeros(1)
    count = np.zeros(3)
    loss = np.zeros((3,4))
    start = 0
    for d in range(5):
        rows = slice(start,start+len(H))
        start += len(H)
        p = policy[rows]
        require(np.allclose(audit[rows],H,rtol=1e-7,atol=1e-13),'joint law')
        require(not p[:,1:5][used].any(),'repeated slot')
        require(d or not p[0,5],'immediate referral')
        diag = truth[tuple(state.T)].argmax(-1)
        by_grade = H.sum(3)
        mass = by_grade.sum(2)
        risk = by_grade/mass[:,:,None]
        accept = p[:,0]>0
        require(np.all((state[accept]!=4).any(1)), 'no usable evidence')
        require(not np.any(accept & (diag<2) & (risk[:,:,2].max(1)>.16)), 'miss guard')
        require(not np.any(accept & (diag==2) & (risk[:,:,0].max(1)>.20)), 'overcall guard')
        accept_mass = by_grade*(live*p[:,0])[:,None,None]
        refer_mass = mass*(live*p[:,5])[:,None]
        stop_mass = accept_mass.sum(2)+refer_mass
        count += stop_mass.sum(0)
        loss[:,0] += (accept_mass*abs(np.arange(3)-diag[:,None,None])).sum((0,2))
        loss[:,1] += accept_mass[diag<2,:,2].sum(0)
        loss[:,2] += refer_mass.sum(0)
        load = clock+1.5*np.maximum(clock-float(x['regular']),0)
        loss[:,3] += (stop_mass*load[:,None]).sum(0)
        if d == 4:
            break
        src, j = np.nonzero(~used)
        prev = view[src]
        dt = x['seconds'][d,prev,j]
        require(not np.any((clock[src]+dt.max(1)>x['limit']+1e-9) & (p[src,j+1]>0)), 'time cap')
        nxt = []
        for k in range(5):
            obs = x['emit'][d,prev,j,:,:,k]
            change = x['move'][d,prev,j,k]
            weighted = H[src]*obs[:,None,:,:]
            nxt.append(weighted @ change[:,None,:,:])
        H = np.stack(nxt,axis=1).reshape(-1,3,3,3)
        live = np.repeat(live[src]*p[src,j+1],5)
        clock = (clock[src,None]+dt).flatten()
        view = np.repeat(1+j//2,5)
        state = np.repeat(state[src],5,axis=0)
        state[np.arange(len(H)),np.repeat(j,5)] = np.tile(np.arange(5),len(j))
        used = used[src]
        used[np.arange(len(j)),j] = True
        used = np.repeat(used,5,axis=0)
    require(start==len(policy) and np.max(abs(count-1))<1e-10,'terminal mass')
    loss[:,1] /= x['prior'][:,2,:].sum(1)
    return (loss/x['budget']).max(0)


def main():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    model = trusted_reader()
    scores = []
    with TemporaryDirectory() as tmp:
        inputs = [scenario(i,SEED) for i in range(12)]
        files = [str(Path(tmp)/f'{i}.npz') for i in range(len(inputs))]
        for data,name in zip(inputs,files):
            np.savez(name,**data)
        expected = [read(model,x['bank']) for x in inputs]
        subprocess.run([sys.executable,'-IB',str(HERE/'worker.py'),*files],check=True)
        for i,(data,name,truth) in enumerate(zip(inputs,files,expected)):
            path = Path(name+'.bin')
            scores.append(evaluate(data,truth,path))
            print('profile',i,*[f'{z:.9f}' for z in scores[-1]],digest(path))
    scores = np.asarray(scores)
    print('mean',*[f'{z:.9f}' for z in scores.mean(0)])
    print('peak',*[f'{z:.9f}' for z in scores.max(0)])
    require((scores<=1.018).all() and (scores.mean(0)<=1.).all(),'service ceilings')


if __name__ == '__main__':
    main()
