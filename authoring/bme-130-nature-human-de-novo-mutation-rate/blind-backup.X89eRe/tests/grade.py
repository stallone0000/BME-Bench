import os
import shutil
import sys
import subprocess
import hashlib
import signal
import time
from pathlib import Path
import json
import numpy as np
from cohort import sample, REGIMES
from metrics import tally, AXES, POOL, LOCAL

root=Path(sys.argv[1])
root.chmod(0o755)
hashes={
    'panel':'fab801664a79c329d3edf5476e48b6885256a8e101bce03ce6f8361a298457e4',
    'consistency':'514bc63c3907c8bc980e4b806abf428c23c360e35f1c09bfd29e1b72d3a8b597',
    'inheritance':'ff1870f3953770d603a2391f1d7b1e61f16685935c11b6ceed487ba595765950'}
starters={'consistency':'98374b32b306db5aea577b8dea0465ea351410645d6249fa64394c6654f43e58',
          'inheritance':'66497bb510f47244af94b97cdd2726d2a397b86173bbb8269e6e16e018b9c365'}
def stage():
    for name,digest in hashes.items():
        path=Path('/workspace')/(name+'.py')
        if path.is_symlink() or not path.is_file() or path.stat().st_size>512*1024:
            raise ValueError('invalid submission file '+name)
        data=path.read_bytes()
        prefix=data
        if name in starters:
            boundary=b'# EDIT BELOW\n'
            prefix=data[:data.index(boundary)+len(boundary)]
            if hashlib.sha256(data).hexdigest()==starters[name]:
                raise ValueError('unextended '+name)
        if hashlib.sha256(prefix).hexdigest()!=digest:
            raise ValueError('protected source changed '+name)
        (root/path.name).write_bytes(data)
    shutil.copyfile('/tests/worker.py',root/'worker.py')

def run(size):
    target=root/'predictions'
    peak=0
    with target.open('wb') as fd:
        proc=subprocess.Popen(['/usr/bin/python3','-I','-B','worker.py',str(fd.fileno())],
              pass_fds=(fd.fileno(),),cwd=root,user=65534,group=65534,extra_groups=[],
              env=dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',
                       OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),
              start_new_session=True,stdout=subprocess.DEVNULL,stdin=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                if time.monotonic()-start>580:
                    raise TimeoutError('worker timeout')
                if target.stat().st_size>size:
                    raise ValueError('excess output')
                try:
                    for line in Path(f'/proc/{proc.pid}/status').read_text().splitlines():
                        if line.startswith('VmHWM:'):
                            peak=max(peak,int(line.split()[1]))
                except (FileNotFoundError,ProcessLookupError):
                    pass
                if peak>3*1024**2:
                    raise MemoryError('worker exceeded 3 GiB')
                time.sleep(.05)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
    if proc.returncode or target.stat().st_size!=size:
        raise RuntimeError(f'worker exit {proc.returncode}, output {target.stat().st_size}/{size}')
    return target,peak

def validate(p,o,c,v):
    if any(not np.isfinite(x).all() or x.min()<0 or x.max()>1 for x in (o,c,v)):
        raise ValueError('probability bounds')
    if c[0].any() or (np.abs(v.sum(2)-1)>1e-7).any() or (v[~p.valid]!=np.eye(13)[0]).any():
        raise ValueError('boundary, normalization or mask')
    if (c[1:]<abs(np.diff(o,axis=0))-1e-7).any() or (c[1:]>1-abs(o[:-1]+o[1:]-1)+1e-7).any():
        raise ValueError('incompatible marginals')

start=time.monotonic()
scopes=[*REGIMES,'pooled']
families={name:{} for name in scopes}
cases=[]
meta={}
try:
    stage()
    panels=[]
    size=0
    for name in REGIMES:
        for j in range(6):
            p,y=sample(name,j)
            np.savez(root/f'{len(panels):03}.npz',**vars(p))
            size+=p.valid.size*17*8
            panels.append((name,p,y))
    for path in root.iterdir():
        path.chmod(0o644)
    target,meta['sampled_peak_kib']=run(size)
    totals={name:np.zeros((6,2)) for name in scopes}
    with target.open('rb') as fd:
        for name,p,y in panels:
            out=[np.fromfile(fd,dtype=np.float64,count=p.valid.size*m).reshape(*p.valid.shape,m)
                 for m in (2,2,13)]
            validate(p,*out)
            values=tally(p,y,out)
            totals[name]+=values
            totals['pooled']+=values
    for name,x in totals.items():
        families[name]={a:float(num/den) if den else None for a,(num,den) in zip(AXES,x)}
except Exception as exc:
    meta['error']=f'{type(exc).__name__}: {exc}'[:500]
for name in scopes:
    for axis,limit in zip(AXES,POOL if name=='pooled' else LOCAL):
        value=families[name].get(axis)
        cases.append(dict(family=name,axis=axis,value=value,limit=limit,
                          **{'pass':value is not None and value<=limit}))
passed=sum(c['pass'] for c in cases)
counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed}
meta['seconds']=time.monotonic()-start
Path('results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases,
                                                **meta),indent=2,allow_nan=False)+'\n')
print(counts,meta)
if passed==len(cases):
    Path('reward.txt').write_text('1.0\n')
