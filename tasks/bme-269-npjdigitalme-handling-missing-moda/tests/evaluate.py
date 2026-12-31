import io
import hashlib
import subprocess
from pathlib import Path
import sys
import time
import numpy as np
from scipy.optimize import brentq
import torch
sys.path.insert(0,str(Path(__file__).parent))
from cohort import H, N, SITES, cohort

ROOT = Path('/workspace')
sys.path.insert(0,str(ROOT))
assert hashlib.sha256((ROOT/'backbone.py').read_bytes()).hexdigest() == '479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59'
from backbone import MultimodalSurvivalLearner

POOL = np.array([0.083, 0.01945, 0.02245, 0.183, 0.0363])
CAP = np.array([0.093, 0.027, 0.02845, 0.215, 0.0478])


def fit(s, labels):
    event, t = labels.T
    times, deaths = np.unique(t[event==1],return_counts=True)
    risk = t[None,:]>=times[:,None]
    def gradient(b):
        w = np.exp(b*s)
        return deaths @ ((risk @ (s*w))/(risk @ w)) - event@s
    b = (.25 if gradient(.25)>=0 else 2. if gradient(2.)<=0
         else brentq(gradient,.25,2.))
    inc = deaths/(risk @ np.exp(b*s))
    return b,(H[:,None]>=times) @ inc


def survival(s,b,h):
    return np.exp(-np.exp(b*s[:,None])*h)


class Submission:
    def __init__(self, proc):
        self.proc = proc

    def exchange(self, cmd, size, *args):
        self.proc.stdin.write(cmd)
        for arg in args:
            buffer = io.BytesIO()
            np.save(buffer,np.ascontiguousarray(arg),allow_pickle=False)
            self.proc.stdin.write(buffer.tell().to_bytes(8,"little"))
            self.proc.stdin.write(buffer.getvalue())
        self.proc.stdin.flush()
        return np.frombuffer(self.proc.stdout.read(8*size),dtype=np.float64)

    def restore(self,c,l,x):
        return self.exchange(b'R',x.size,c,l,x).reshape(x.shape)

    def calibrate(self,s,labels):
        result = self.exchange(b'C',4,s,labels)
        return result[0],result[1:]


@torch.no_grad()
def audit(net, data):
    # Branches are independent. Reuse exactly their forward outputs on deletion.
    cache = []
    hook = net.shared_net.register_forward_pre_hook(lambda _,args: cache.append(args[0]))
    score = net.scores(data)
    hook.remove()
    hidden = torch.cat(cache,0)[N:]
    minus = []
    for m in range(3):
        state = hidden.clone()
        state[:,4*m:4*m+4] = 0
        minus.append(net.cs_subnets(net.shared_net(state,None)).flatten().numpy())
    return score,minus


def assess(net, data, clean, method, loss):
    central, local, x, labels = data
    y = np.stack([method(central[:,m], local[:,m], x[:,m]) for m in range(3)],1)
    assert isinstance(y,np.ndarray) and y.dtype==np.float64 and y.shape==x.shape
    assert np.array_equal(np.isnan(y),np.isnan(x)) and np.nanmax(abs(y))<=12
    (ref,drop0),(pred,drop) = audit(net,clean),audit(net,y)
    b0, h0 = fit(ref[:N],labels)
    b,h = loss.calibrate(pred[:N].copy(), labels.copy())
    assert np.ndim(b)==0 and .25<=float(b)<=2.
    b,h = float(b),np.asarray(h,dtype=float)
    assert h.shape==(3,) and 0<h[0] and h[-1]<=20 and np.all(np.diff(h)>=0)
    a0, a = survival(ref[N:],b0,h0), survival(pred[N:],b,h)
    for v in (a0,a):
        assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1 and (np.diff(v)<=0).all()
    # Opposing one-sided costs, early missed mortality vs late false alarms.
    e = a-a0
    early = np.mean(np.abs(e[:,:2])+np.maximum(e[:,:2],0))
    late = np.mean(np.abs(e[:,1:])+np.maximum(-e[:,1:],0))
    # Censor-comparable ranking flips relative to the paired audit.
    event,t = labels.T
    i,j = np.nonzero((event[:,None]==1)&(t[:,None]<t[None,:]))
    flips = np.mean((.5*(np.sign(pred[i]-pred[j])-np.sign(ref[i]-ref[j])))**2)
    influence = []
    for m in range(3):
        take = np.isfinite(x[N:,m]).any(1) & np.isfinite(np.delete(x[N:],m,axis=1)).any((1,2))
        delta = b*(pred[N:][take]-drop[m][take])-b0*(ref[N:][take]-drop0[m][take])
        influence.append(np.abs(delta).mean())
    return np.array([np.nanmean(abs(y-clean)),early,late,flips,np.mean(influence)])


def main(seed):
    tic = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    net = MultimodalSurvivalLearner()
    with subprocess.Popen([sys.executable,'-I','-B','/tests/worker.py'],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        return suite(seed,net,Submission(proc),tic)


def suite(seed,net,submission,tic):
    values=[]
    for site in range(len(SITES)):
        draws = []
        for replica in range(3):
            data, clean = cohort(seed+replica,site,net)
            draws.append(assess(net,data,clean,submission.restore,submission))
        row = np.mean(draws,axis=0)
        row[3] = np.sqrt(row[3])
        print(f'{site:02d}', *[f'{v:.8f}' for v in row],flush=True)
        values.append(row)
    pooled = np.mean(values,axis=0)
    print('mean', *[f'{v:.8f}' for v in pooled])
    print('max', *[f'{v:.8f}' for v in np.max(values,axis=0)])
    print('seconds',round(time.monotonic()-tic,3))
    return bool(np.all(pooled<=POOL) and np.all(np.array(values)<=CAP))


if __name__=='__main__':
    if not main(379421):
        sys.exit(1)
