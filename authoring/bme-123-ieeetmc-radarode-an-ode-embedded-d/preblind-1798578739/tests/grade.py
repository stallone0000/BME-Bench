import sys, json, subprocess, stat, os
from pathlib import Path
sys.path[:0] = ['/tests/reference','/tests']
import numpy as np
import torch
from nets.readout import cycles, assemble
from phantom import record, REGIMES

logs = Path('/logs/verifier')
stage = Path(sys.argv[1])
cases = []
names = ['R','RR','T','wave','cycle']
def check(name, passed, **data):
    cases.append(dict(name=name, **{'pass':bool(passed)}, **data))

def copy_sources():
    stage.chmod(0o755)
    dest = stage/'nets'
    dest.mkdir(mode=0o755)
    src = Path('/workspace/nets')
    if src.is_symlink():
        raise ValueError('module directory')
    for ref in Path('reference/nets').glob('*.py'):
        candidate = src/ref.name
        st = candidate.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size > 2**20:
            raise ValueError('source')
        data, fixed = candidate.read_bytes(), ref.read_bytes()
        marker = b'# EDIT BELOW\n'
        if marker in fixed:
            prefix = fixed[:fixed.index(marker)+len(marker)]
            if not data.startswith(prefix):
                raise ValueError('prefix')
        elif data != fixed:
            raise ValueError('immutable')
        (dest/ref.name).write_bytes(data)
        (dest/ref.name).chmod(0o644)

def score(y, truth, n, label, a, b):
    if not (np.isfinite(y).all() and (abs(y[:,1:])<=1).all()
            and (y[:,0]>=0).all() and (y[:,0]<n).all() and (np.diff(y[:,0])>0).all()):
        raise ValueError('coordinates')
    w,t = assemble(y[:,0],a,n)
    v,h = assemble(truth[:,0],b,n)
    dr = 5*(y[:,0]-truth[:,0])
    ratio = a.max(1)/b.max(1)
    metrics = [abs(dr).mean(),abs(np.diff(y[:,0]-truth[:,0])).mean()*5,
               5*abs(t-h).mean(),np.sqrt(np.mean((w-v)**2)),np.sqrt(np.mean((a-b)**2))]
    gap = np.diff(y[:,0]).min()*5
    check(label, abs(dr).max()<=5.25 and gap>=450 and ratio.min()>=.935 and ratio.max()<=1.065,
          errors=metrics,max_r=abs(dr).max(),min_gap=gap,ratio=[ratio.min(),ratio.max()])
    return metrics

def limits(label,values,ceilings):
    for key,value,limit in zip(names,np.mean(values,0),ceilings):
        check(label+'/'+key,value<=limit,value=value,limit=limit)

def run():
    copy_sources()
    check('sources',True)
    pooled = []
    with subprocess.Popen([sys.executable,'-IB','/tests/worker.py'],cwd=stage,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            for k,name in enumerate(REGIMES):
                records = []
                for j in range(9):
                    inputs,truth = record(k,j)
                    n = inputs[0].shape[1]
                    proc.stdin.write(f'{n}\n'.encode())
                    for array in inputs:
                        proc.stdin.write(array.tobytes())
                    proc.stdin.flush()
                    data = proc.stdout.read(769)
                    if len(data)!=769 or data[-1:]!=b'+':
                        raise RuntimeError('worker')
                    y = np.frombuffer(data[:-1],dtype=float).reshape(32,3).copy()
                    records.append((y, truth, n, f'{name}/{j}'))
                # Independent rows share one integration call per regime.
                beats = np.vstack([arr for y, truth, _, _ in records for arr in (y, truth)])
                traces = cycles(beats).reshape(len(records), 2, 32, 200)
                group = [score(*recording, a, b)
                         for recording, (a, b) in zip(records, traces)]
                limits(name,group,[.98,1.37,1.18,.0164,.00296])
                pooled.extend(group)
        finally:
            proc.stdin.close()
    if proc.returncode:
        raise RuntimeError('worker exit')
    limits('pooled',pooled,[.83,1.15,1.01,.0116,.00248])

try:
    run()
except Exception as e:
    check('execution',False,error=type(e).__name__)
families = {}
for c in cases:
    family = c['name'].split('/')[0]
    families[family] = families.get(family,True) and c['pass']
p = sum(c['pass'] for c in cases)
counts = dict(total=len(cases), **{'pass':p,'fail':len(cases)-p})
(logs/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases),allow_nan=False))
print(counts, families)
if p==len(cases)==174:
    (logs/'reward.txt').write_text('1.0\n')
