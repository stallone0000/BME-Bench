import sys, time, subprocess, json, traceback
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
sys.path.insert(0,'/tests')
from phantoms import PLAN, make

names = ['rms','interface','volume','cycle','bending']
mean = np.array([.108,.158,.0083,.000405,.00224])
cap = np.array([.167,.251,.0154,.00048,.00470])
root = Path(sys.argv[1])
start = time.monotonic()
cases = []
def record(family,ok,**data):
    cases.append(dict(family=family,passed=bool(ok),**data))

def jac(u):
    a = np.stack(np.gradient(u,axis=(2,3,4)),axis=-1)
    return np.linalg.det(np.moveaxis(a,1,-2)+np.eye(3))

def measure(u,s,t,m,edge):
    spacing = np.array(s)[None,:,None,None,None]
    err = (((u-t)*spacing)**2).sum(1)
    j = jac(u)
    volume = abs(np.log(j[m].clip(1e-12))-np.log(jac(t)[m].clip(1e-12))).mean()
    p = np.indices(u.shape[2:])
    cycle = u.copy()
    bend = []
    for i in range(2):
        for k in range(3):
            cycle[i,k] += map_coordinates(u[1-i,k],p+u[i],order=1,mode='nearest')
            bend.append(((np.diff(u[i],n=2,axis=k+1)*spacing[0]/s[k]**2)**2).mean())
    metrics = np.array([np.sqrt(err[m].mean()),np.percentile(np.sqrt(err[edge]),95),
                        volume,np.sqrt(((cycle*spacing)**2).sum(1)[m].mean()),np.sqrt(np.mean(bend))])
    if not np.isfinite(metrics).all():
        raise ValueError('invalid scores')
    return metrics,j.min()

def grade():
    subprocess.run(['sha256sum','-c','/tests/immutable.sha256'],cwd='/workspace',check=True)
    record('runtime',True)
    truths = []
    for i in range(len(PLAN)):
        x,*truth = make(i)
        truths.append(truth)
        np.save(root/f'x{i}.npy',x)
    (root/'pitch').write_text(json.dumps([v[0] for v in truths]))
    tic = time.monotonic()
    subprocess.run([sys.executable,'-IB','/tests/run_gpu.py',str(root)],cwd=root,check=True,timeout=510)
    rss,gpu,calls = json.loads((root/'usage').read_text())
    record('inference',0<gpu<=2**31 and rss>0 and rss+gpu<=3*2**30 and calls>=208,
           rss=rss,gpu=gpu,calls=calls,seconds=time.monotonic()-tic)
    scores = []
    for i,truth in enumerate(truths):
        u = np.load(root/f'u{i}.npy',allow_pickle=False,mmap_mode='r')
        if u.dtype!=np.float32 or u.shape!=truth[1].shape or not np.isfinite(u).all():
            raise ValueError('invalid decoder output')
        v,j = measure(u.astype(float),*truth)
        scores.append(v)
        record(PLAN[i][1],(v<=cap).all() and j>0,index=i,min_j=j,
               scores=dict(zip(names,v)),failed=[k for k,b in zip(names,v>cap) if b]+['jacobian']*int(j<=0))
    avg = np.mean(scores,0)
    record('mean',(avg<=mean).all(),scores=dict(zip(names,avg)),failed=[k for k,b in zip(names,avg>mean) if b])

try:
    grade()
except Exception as exc:
    traceback.print_exc()
    record('execution',False,error=str(exc)[:500])
elapsed = time.monotonic()-start
record('time',elapsed<=575,seconds=elapsed)
def counts(rows):
    p = sum(c['passed'] for c in rows)
    return dict(total=len(rows),**{'pass':p,'fail':len(rows)-p})
families = {k:counts([c for c in cases if c['family']==k]) for k in sorted({c['family'] for c in cases})}
logs = Path('/logs/verifier')
(logs/'results.json').write_text(json.dumps(dict(counts=counts(cases),families=families,cases=cases),indent=2,allow_nan=False))
(logs/'reward.txt').write_text('0.0\n' if counts(cases)['fail'] else '1.0\n')
