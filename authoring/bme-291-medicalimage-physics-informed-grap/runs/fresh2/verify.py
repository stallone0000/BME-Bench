import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0,'/tests')
from phantom import make
from score import score
from limits import limits

SEED = 80739261
REPS = 32
names = ['field','secondary','wall','continuity','momentum']
hard = ['speed','no_slip','flux']
bounds = [2.5,1e-9,1e-5]
mark = b'# --- implementation ---\n'
digests = json.loads(Path('/tests/prefix.json').read_text())

def evaluate():
    for file,digest in digests.items():
        path = Path('/workspace',file)
        assert path.is_file() and not path.is_symlink()
        body = path.read_bytes()
        prefix,split,_ = body.partition(mark)
        assert split and hashlib.sha256(prefix+split).hexdigest()==digest
    groups = [[] for _ in range(12)]
    stats = []
    proc = subprocess.Popen([sys.executable,'-IB','-c',Path('/tests/worker.py').read_text()],
        cwd='/',stdin=subprocess.PIPE,stdout=subprocess.PIPE,user=60001,group=60001,
        extra_groups=[],env={'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1',
        'MKL_NUM_THREADS':'1','TORCH_NUM_THREADS':'1','HOME':'/tmp','PATH':os.environ['PATH']})
    try:
        for task in np.random.default_rng(SEED).permutation(REPS*12):
            r,i = divmod(int(task),REPS)
            d,v = make(r,i,SEED)
            buf = io.BytesIO()
            np.savez(buf,**vars(d))
            proc.stdin.write(str(buf.tell()).encode()+b'\n'+buf.getvalue())
            proc.stdin.flush()
            n = len(d.pos)
            result = []
            for shape in [(n,3),(n,),(n,3),(d.wall.sum(),3)]:
                val = np.frombuffer(proc.stdout.read(int(np.prod(shape))*8),np.float64).reshape(shape)
                assert np.isfinite(val).all()
                result.append(val)
            scores,checks = score(d,v,result)
            assert np.isfinite(scores+checks).all()
            groups[r].append(scores)
            stats.append(checks)
        proc.stdin.close()
        assert not proc.stdout.read(1) and proc.wait()==0
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
    means = np.mean(groups,axis=1)
    return np.vstack([means,means.mean(0)]),np.max(stats,axis=0)

start = time.monotonic()
cases = []
def check(group,name,value,limit):
    cases.append(dict(family=group,name=name,value=float(value),limit=limit,**{'pass':bool(value<=limit)}))

try:
    scores,checks = evaluate()
    for name,value,limit in zip(hard,checks,bounds):
        check('safety',name,value,limit)
    for i,row in enumerate(scores):
        for name,value,limit in zip(names,row,limits[i],strict=True):
            check('pooled' if i==12 else f'R{i+1:02}',name,value,limit)
except Exception as exc:
    cases.append({'family':'execution','name':type(exc).__name__,'pass':False})
passed = sum(c['pass'] for c in cases)
ok = passed==len(cases)==68
report = dict(seconds=time.monotonic()-start,counts={'pass':passed,'total':len(cases)},cases=cases,
              families={g:all(c['pass'] for c in cases if c['family']==g) for g in {c['family'] for c in cases}})
Path('results.json').write_text(json.dumps(report,allow_nan=False))
print(report['counts'],report['seconds'],flush=True)
Path('reward.txt').write_text('1.0\n' if ok else '0.0\n')
