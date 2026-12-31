import sys, json, subprocess, time, resource
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cohort import generate, REGIMES

SEED = 92714813
N = 200
POOL = np.array([.30,.30,.30,.10,.09])
WORST = np.array([.40,.40,.40,.15,.15])

def check(ok):
    if not ok:
        raise ValueError('Invalid probability matrix or evidence assignment')

def measure(chart, truth, reply):
    order, calls, ids = truth
    b,k = order.shape
    p,y = map(np.asarray,reply)
    check(p.shape==(b,k,k) and p.dtype.kind in 'ifu' and (p>=0).all() and (p<=1).all())
    for axis in [1,2]:
        check((np.abs(p.sum(axis)-1)<=1e-6).all())
    check(y.shape==ids.shape and y.dtype.kind in 'iu')
    check((y>=-1).all() and (y<3*b*k).all())
    for h, panel in enumerate(chart['panels']):
        used = set()
        for pair in y[h]:
            row = None
            for j,idx in enumerate(pair):
                if idx == -1:
                    continue
                q,pos = divmod(int(idx),3)
                check(q//k==h and (row is None or row==q))
                row = q
                m = chart['notes'][q+k]['sentences'][pos]
                check(m['gene']==panel[j] and not m['family'] and not m['planned'] and m['call']!='NA')
            if row is not None:
                check(row not in used)
                used.add(row)
    oracle = np.eye(k)[order].transpose(0,2,1)
    release = y!=-1
    wrong = y!=ids
    altered = (calls=='POS') | (calls=='VUS')
    neg = calls=='NEG'
    na = calls=='NA'
    return np.array([[(np.square(p-oracle)).sum(),b*k],
                     [(altered & wrong).sum(),altered.sum()],
                     [(neg & wrong).sum(),neg.sum()],
                     [(release & wrong).sum(),release.sum()],
                     [(na & release).sum(),na.sum()]])

def run(seed=SEED,n=N):
    start = time.monotonic()
    totals = []
    worker = subprocess.Popen([sys.executable,'-I','-B','worker.py'],stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE,text=True)
    try:
        for name,seq in zip(REGIMES, np.random.SeedSequence(seed).spawn(len(REGIMES))):
            r = np.random.default_rng(seq)
            total = np.zeros((5,2))
            for _ in range(n):
                chart, truth = generate(r,name)
                print(json.dumps(chart),file=worker.stdin,flush=True)
                response = worker.stdout.readline(65536)
                total += measure(chart, truth, json.loads(response))
            totals.append(total)
            print(name,*np.round(total[:,0]/np.maximum(1,total[:,1]),7), flush=True)
        worker.stdin.close()
        check(worker.wait()==0)
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
    totals = np.array(totals)
    pooled = totals.sum(axis=0)
    result = pooled[:,0]/np.maximum(1,pooled[:,1])
    worst = (totals[:,:,0]/np.maximum(1,totals[:,:,1])).max(axis=0)
    print('pooled',*np.round(result,8))
    print('worst',*np.round(worst,8))
    print('time',round(time.monotonic()-start,3),'rss_kib',
          *(resource.getrusage(w).ru_maxrss for w in (0,-1)))
    return bool((result<=POOL).all() and (worst<=WORST).all())

if __name__=='__main__':
    sys.exit(0 if run() else 1)
