from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
from phantom import cohort, SITES
sys.path.insert(0, '/opt/clinical')
from model import load_decoder, forecast, UnifiedSeqEHRDataset

NAMES = ('late', 'early', 'dating', 'repeat', 'score')
POOLED = np.array([.054,.0101,.194,.015,.0000231])
LOCAL = np.array([.070,.0128,.231,.0181,.0000295])


def check(first, mass, n, t):
    assert first.shape == (n,6,3) and first.dtype.kind in 'iu'
    assert mass.shape == (n,6) and mass.dtype.kind == 'f'
    assert (first>=1).all() and (first<=t+1).all()
    assert np.isfinite(mass).all() and (mass>=0).all() and (mass<=1).all()
    assert (abs(mass.astype(float).sum(1)-1)<=1e-7).all()


def metrics(net,panel,truth,first,mass):
    n,t = panel['day'].shape
    check(first,mass,n,t)
    mass = mass.astype(float)
    first = first.astype(int)
    path = np.concatenate([truth[:,None,:],first],1)
    active = path[:,:,None,:] <= np.arange(1,t+1)[None,None,:,None]
    pred = (mass[:,:,None,None]*active[:,1:]).sum(1)
    actual = active[:,0]
    late = ((1-pred[actual])**2).mean()
    early = (pred[~actual]**2).mean()
    dist = np.diff(pred,prepend=0,append=1,axis=1)
    dating = ((dist - (truth[:,None,:]==np.arange(1,t+2)[None,:,None]))**2).sum(1).mean()
    # Batch-independent columns preserve per-record counts.
    labels = active.transpose(2,0,1,3).reshape(t,-1)
    weights = UnifiedSeqEHRDataset()._compute_temporal_weights(labels)
    weighted = (labels*weights).reshape(t,n,7,3).transpose(1,2,0,3)
    repeat = ((weighted[:,0]-(mass[:,:,None,None]*weighted[:,1:]).sum(1))**2).mean()
    # Evaluate each distinct proposed history only once for that patient.
    keys = np.column_stack((np.repeat(np.arange(n),7),path.reshape(-1,3)))
    unique, inv = np.unique(keys,axis=0,return_inverse=True)
    sub = {k:panel[k][unique[:,0]] for k in ('day','tier')}
    scores = forecast(net,sub,unique[:,None,1:])[inv.ravel()].reshape(n,7,2,3)
    score = ((scores[:,0]-(mass[:,:,None,None]*scores[:,1:]).sum(1))**2).mean()
    return np.array([late,early,dating,repeat,score])


def evaluate(seed):
    started = time.monotonic()
    torch.set_num_threads(2)
    net = load_decoder()
    rows = []
    with tempfile.TemporaryDirectory() as d:
        files = [Path(d)/f'panel{i}.npz' for i in range(len(SITES))]
        suites = [cohort(seed,i) for i in range(len(files))]
        for f,(p,_) in zip(files,suites):
            np.savez(f,**p)
        subprocess.run(['python3','/opt/clinical/run.py',*files],cwd='/workspace',check=True)
        for i,(f,(p,y)) in enumerate(zip(files,suites)):
            with np.load(str(f)+'.out.npz',allow_pickle=False) as data:
                m = metrics(net,p,y,data['first'],data['mass'])
            print(i, m.tolist(), flush=True)
            rows.append(m)
    m = np.array(rows)
    pooled = m.mean(0)
    print('POOLED',pooled.tolist(),'MAX',m.max(0).tolist())
    print('Failed site counts', (m>LOCAL).sum(0).tolist(), 'elapsed',time.monotonic()-started)
    ok = bool((m<=LOCAL).all() and (pooled<=POOLED).all())
    print('reward',int(ok))
    return ok


if __name__ == '__main__':
    sys.exit(0 if evaluate(317091) else 1)
