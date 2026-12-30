"""Parent owns the closed-loop experiment, sampler, comparisons and reward."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import resource
import subprocess
import sys
import time
import traceback

start = time.monotonic()
isolated, output = map(Path, sys.argv[1:])
sys.path[:0] = [str(Path(__file__).parent),str(isolated)]
import numpy as np
from limits import LOCKED, STARTER, POOLED, WORST, STANDARD_RECOIL
from hidden_regimes import Experiment, REGIMES
SEED = 473291
REPS = 40
checks = []
rows = {}
report = dict(seed=SEED, reps=REPS, cases=checks, regimes=rows,
              metrics=['illumination','broad','recoil','reference','contact'])


def check(name, ok, **details):
    checks.append(dict(id=name, **{'pass':bool(ok)}, details=details))


def neighbors(z):
    sq = ((z[:,None,:]-z[None,:,:])**2).sum(-1)
    np.fill_diagonal(sq, np.inf)
    return np.argsort(sq,axis=1,kind='stable')[:,:8]


def score(ex, p):
    r,b,c = ex.truth
    d2 = np.square(p[0]-r).sum(1)
    lost = .85*(1-np.exp(-.5*d2/ex.data['focus']**2))
    near = neighbors(r)[:,:,None]==neighbors(p[-1])[:,None,:]
    return [lost.mean(), np.linalg.norm(p[3]-b,axis=1).mean(),
            np.linalg.norm(p[6]-c,axis=1).mean(), np.linalg.norm(p[-1]-r,axis=1).mean(),
            1-near.sum()/(8*len(r))]


def play(worker, ex, record=None):
    from models.engine import Section
    data = ex.data
    aims = []
    seen = []
    def predict(t,state):
        fresh = None
        if t in (7,4):
            fresh = ex.capture(len(aims)-1, aims)
            if record is not None:
                record.append(fresh)
        pickle.dump((t,state,data if t==8 else None,fresh),worker.stdin,protocol=5)
        worker.stdin.flush()
        packet = worker.stdout.read(1+state.nbytes)
        if len(packet) != 1+state.nbytes:
            raise RuntimeError('incomplete readout')
        seen.append(packet[0])
        p = np.frombuffer(packet, dtype='<f8', offset=1).reshape(state.shape).copy()
        if t in (8,5):
            aims.append(p.copy())
        return p
    trace, final = Section(data,predict).run()
    if not seen[-1]:
        raise RuntimeError('missing section encoder')
    if not np.isfinite(final).all() or abs(final).max()>1.:
        raise ValueError('invalid final map')
    return np.stack(trace+[final])


def probe(worker):
    from copy import deepcopy
    a = Experiment(SEED, 'oblique', 500)
    original = []
    p = play(worker,a,original)
    for index, cut in [(0,1),(1,4)]:
        other = deepcopy(a)
        other.rngs[index] += 1
        y = play(worker,other)
        before = float(abs(p[:cut]-y[:cut]).max())
        after = float(abs(p[3 if index==0 else 6]-y[3 if index==0 else 6]).max())
        check('causal_'+str(index),before<=1e-9 and after>1e-6,before=before,after=after)
    play(worker,Experiment(SEED,'lane',501))
    repeat = float(abs(p-play(worker,a)).max())
    check('repeat',repeat<=1e-9,error=repeat)
    other = deepcopy(a)
    for label in ('lane','kind'):
        other.data[label] = (17-other.data[label])*271
    label_error = float(abs(p-play(worker,other)).max())
    check('labels',label_error<=1e-9,error=label_error)
    # Replay exactly the same observations, with all corresponding axes relabelled.
    other = deepcopy(a)
    d = other.data
    m = len(d['anchor'])
    order = np.arange(len(d['x'])-m)[::-1]
    perm = np.r_[np.arange(m)[::-1],order+m]
    d['anchor'] = d['anchor'][::-1].copy()
    for field in ('x','kind','lane','noise','read'):
        d[field] = d[field][perm]
    d['mix'] = d['mix'][perm][:,perm]
    def replay(j,aims):
        c = original[j].copy()
        for key in ('mix','count'):
            c[key] = c[key][order][:,order]
        c['efficiency'] = c['efficiency'][order]
        return c
    other.capture = replay
    y = play(worker,other)[:,order]
    err = float(np.linalg.norm((y-p)[[0,3,6,8]],axis=2).mean(1).max())
    check('permutation',err<=.002,error=err)


def compare(name, values, limits):
    rows[name] = values.tolist()
    for key,v,l in zip(report['metrics'],values,limits):
        check(name+'/'+key,v<=l,value=v,ceiling=l)


def grade():
    sha = lambda path:hashlib.sha256((isolated/path).read_bytes()).hexdigest()
    if not all(sha(f)==h for f,h in LOCKED.items()):
        raise ValueError('immutable file changed')
    check('fixed_sources',True)
    for f,h in STARTER.items():
        check('edited/'+f,sha(f)!=h)
    import torch
    torch.set_num_threads(2)
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1,user_api="blas")
    options = dict(user=65534,group=65534,extra_groups=[]) if os.geteuid()==0 else {}
    env = {k:os.environ[k] for k in ('PATH','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS',
                                    'MKL_NUM_THREADS','TORCH_NUM_THREADS','NUMEXPR_NUM_THREADS')}
    w = subprocess.Popen([sys.executable,'-IB',str(isolated/'worker.py')],cwd=isolated,
                         stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env,**options)
    try:
        means = []
        for name in REGIMES:
            scores = []
            for rep in range(REPS):
                ex = Experiment(SEED,name,rep)
                scores.append(score(ex,play(w,ex)))
            means.append(np.mean(scores,axis=0))
            thresholds = WORST.copy()
            c = ex.params[0]
            if np.sqrt(2.)*c["slip"]*c["recoil"] <= 2*ex.data["focus"]:
                thresholds[2] = STANDARD_RECOIL
            compare(name,means[-1],thresholds)
            print(name,means[-1],flush=True)
        compare('pooled',np.mean(means,axis=0),POOLED)
        probe(w)
        pickle.dump(None,w.stdin)
        w.stdin.flush()
        check('worker',w.wait(timeout=10)==0)
    finally:
        if w.poll() is None:
            w.kill()
        w.wait()


try:
    grade()
except Exception:
    check('execution',False,error=traceback.format_exc(limit=5))
rss = sum(resource.getrusage(who).ru_maxrss for who in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN))/1024
elapsed = time.monotonic()-start
check('rss',rss<=3072,mib=rss)
check('time',elapsed<=570,seconds=elapsed)
reward = float(all(c['pass'] for c in checks))
report.update(reward=reward,elapsed=elapsed,peak_mib=rss)
(output/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')
(output/'reward.txt').write_text(str(reward)+'\n')
