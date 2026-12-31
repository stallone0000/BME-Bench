import ast
import hashlib
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from phantom import cohort, sites, calibration

hashes = {'worker.py': '2d79b6024d7ba9c22c2057d20e9bcee1da900171da5bd4679654b671f1aa26e6', 'pipeline.py': 'dd302b5cdf286240b8a9cbe3e049d6d951c3841b1635142d8096b28ba53218b0', 'layers.py': '76d9ab52ddfd8d676b322665d02cd44b469f9de6d36fcbdb62b7aca64d149544'}
for file, digest in hashes.items():
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file

def stable(file, count, method):
    tree = ast.parse(Path(file).read_text())
    tree.body = tree.body[:count]
    if method == 'project':
        target = tree.body[-1].body[1]
    else:
        target = tree.body[-1]
    assert target.name == method and isinstance(target,ast.FunctionDef)
    target.body = []
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()

assert stable('EchoViewAggregator.py',6,'project') == 'e0547de55782e3e3d349b9dd760e6c30d5385b875af351487ebea8408555359a'
assert stable('processing.py',3,'encode') == 'db41f596dd6bcadb0cefb8a1c18497cb984f28dbec10cd5625a73a138a4d5807'

sys.path.insert(0, '/workspace')
from layers import AttentionPooling, CLIPLoss

# Recompute the masked attention with the canonical fixed matrices.
torch.set_num_threads(2)
torch.manual_seed(0)
attention = AttentionPooling(4, 1).double()
with torch.no_grad():
    m = attention.mha
    m.in_proj_weight.zero_()
    m.in_proj_weight[0,3] = 2
    m.in_proj_weight[4,0] = 1
    m.in_proj_weight[8:] = torch.eye(4)
    m.out_proj.weight.copy_(torch.eye(4))
    m.in_proj_bias.zero_()
    m.out_proj.bias.zero_()


def volumes(x):
    d,s = x.T
    assert np.all((d>=40)&(d<=300)&(s>=5)&(s<=255)&(s<=.9*d)&(s>=.1*d))
    return np.c_[d,s,d-s,100*(1-s/d)]


def pool(tokens, pad):
    assert tokens.shape == (*pad.shape,3) and np.all(tokens[pad] == 0)
    assert np.max(abs(tokens[:,:,0])) <= 30 and np.max(abs(tokens[:,:,1:])) <= 500
    x = np.concatenate([tokens,np.ones_like(tokens[:,:,:1])],axis=2)
    return volumes(attention(torch.tensor(x),torch.tensor(pad*1.)).detach().numpy()[:,1:3])


def embedding(x):
    return torch.tensor(np.c_[(x-[145,70,75,53])/[32,26,20,11],np.full(len(x),3.)])


def score( gallery, target, query, perm):
    y = volumes(target)
    q = volumes(query)
    err = np.abs(y-q)
    e = gallery[np.argsort(perm)]
    ecg, echo = embedding(q), embedding(e)
    loss = CLIPLoss(.003)({'ecg_global_token_aligned':ecg},{'echo_global_token_aligned':echo})
    z = torch.nn.functional.normalize
    best = (z(ecg)@z(embedding(gallery)).T).argmax(1).numpy()
    match = np.mean(abs(y-y[perm[best]])/[32,26,20,11])
    return np.r_[np.mean(abs(e[:,:2]-target)),err.mean(0)[[0,3,2]],loss.item(),match]


limit = np.array([1.86,3.55,1.26,2.78,4.00,.129])
worst = np.array([2.48,4.22,1.47,3.56,4.70,.154])


def verify(seed):
    start = time.monotonic()
    scores = []
    proc = subprocess.Popen([sys.executable,'-B','worker.py',str(2*len(sites))],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    class Pipe:
        read = proc.stdout.read
        write = proc.stdin.write
    def send(*xs):
        for x in xs:
            np.save(Pipe(),x,allow_pickle=False)
        proc.stdin.flush()
    def read():
        x = np.lib.format.read_array(Pipe(),allow_pickle=False)
        assert x.dtype in (np.float32,np.float64) and np.isfinite(x).all()
        return x.astype(float)
    try:
        for i, site in enumerate(sites*2):
            r = np.random.default_rng([seed,i])
            train, ref = cohort(r,320,calibration)
            (x,rr,v,m), truth = cohort(r,512,site)
            perm = r.permutation(len(x))
            send(*train,x,rr)
            cal = pool(read(),train[3])
            query = read()
            assert query.shape == truth.shape
            send(v[perm],m[perm])
            gallery = pool(read(),m[perm])
            row = score(gallery,truth,query,perm)
            row[0] = .5*(row[0]+np.mean(abs(cal[:,:2]-ref)))
            scores.append(row)
            if i%12 == 11:
                print('block', i//12, *np.mean(scores[-12:], axis=0), flush=True)
        proc.stdin.close()
        assert proc.wait(timeout=12) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    scores = np.array(scores).reshape(2,len(sites),6).mean(0)
    for i, row in enumerate(scores):
        print(i,*row)
    print('mean',*scores.mean(0))
    print('max',*scores.max(0))
    print('elapsed',time.monotonic()-start)
    assert (scores <= worst).all() and (scores.mean(0) <= limit).all()


if __name__ == '__main__':
    verify(310572)
