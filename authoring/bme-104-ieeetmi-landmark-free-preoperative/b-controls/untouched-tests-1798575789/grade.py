import os,sys,hashlib,subprocess,time,signal,json,shutil,stat
from pathlib import Path
sys.path.insert(0,'/tests')
import numpy as np
from phantom import groups,acquisition,score

work=Path(sys.argv[1])
src=Path('/workspace')
fixed={'engine.py':'d69c19ff7d60612358325b81536a67a119fbb00e05d70f6cff45aef932152072',
       'models/operators.py':'ca9d2f14c2cfa4a15fa5394a29f3288cf962a7e112813489df6c82c7bad33574',
       'models/__init__.py':hashlib.sha256(b'').hexdigest()}
names='pose material visible silhouette strain scale'.split()
limits=np.array([[2.85, 0.083, 0.05, 0.0034, 0.074, 0.022], [3.85, 0.13, 0.11, 0.009, 0.097, 0.054], [5.3, 0.22, 0.176, 0.0165, 0.167, 0.087]])
cases=[]
def record(key,ok,**extra):
    cases.append(dict(name=key,passed=bool(ok),**extra))

def evaluate():
    (work/'models').mkdir(mode=0o755)
    for p in [src/'engine.py',*(src/'models').glob('*.py')]:
        if not stat.S_ISREG(p.lstat().st_mode): continue
        dest=work/p.relative_to(src)
        dest.write_bytes(p.read_bytes())
        dest.chmod(0o644)
    for name,h in fixed.items():
        if hashlib.sha256((work/name).read_bytes()).hexdigest()!=h: raise ValueError(name)
    sys.path.insert(0,str(work))
    import engine
    shutil.copyfile('/tests/worker.py',work/'worker.py')
    for i in range(36):
        raw,_=acquisition(*divmod(i,3))
        np.savez(work/f'{i}.npz',**raw)
    tmp=work/'tmp'
    tmp.mkdir()
    os.chown(tmp,65534,65534)
    env=dict(PATH='/usr/bin:/bin',HOME=str(tmp),TMPDIR=str(tmp),PYTHONHASHSEED='0',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    start=time.monotonic()
    peak=0
    with (work/'packed').open('w+b') as out:
        fd=out.fileno()
        p=subprocess.Popen(['/usr/bin/python3','-sB','worker.py',str(fd)],cwd=work,env=env,
            user=65534,group=65534,extra_groups=[],pass_fds=(fd,),start_new_session=True,
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
        try:
            while p.poll() is None:
                peak=max(peak,int(Path('/sys/fs/cgroup/memory.current').read_text()))
                if peak>3*2**30: raise MemoryError('combined working memory')
                if time.monotonic()-start>480: raise TimeoutError('worker')
                if out.tell()>36*1630*8: raise ValueError('oversize')
                time.sleep(.05)
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
        out.seek(0)
        values=np.fromfile(out,'<f8',36*1630+1)
    record('execution',p.returncode==0 and values.size==36*1630,exit=p.returncode,
           seconds=time.monotonic()-start,peak_bytes=peak)
    errors=np.full((12,3,6),np.inf)
    for g,group in enumerate(groups):
        for j in range(3):
            key=f'{group}/{j}'
            i=g*3+j
            try:
                packed=values[i*1630:(i+1)*1630]
                if packed.size!=1630 or not np.isfinite(packed).all(): raise ValueError('missing or invalid state')
                raw,truth=acquisition(g,j)
                errors[g,j]=score(raw,truth,*engine.replay(raw,packed))
                if not np.isfinite(errors[g,j]).all(): raise ValueError('nonfinite metric')
                record(key,(errors[g,j]<=limits[2]).all(),errors=errors[g,j].tolist())
            except Exception as e:
                record(key,False,error=str(e)[:150])
        aggregate(group,errors[g].mean(0),1)
    aggregate('pooled',errors.mean((0,1)),0)

def aggregate(key,v,k):
    record(key,(v<=limits[k]).all(),failed=[n for n,x,b in zip(names,v,limits[k]) if not x<=b],
           errors=[float(x) if np.isfinite(x) else None for x in v])

try: evaluate()
except Exception as exc: record('execution',False,error=repr(exc)[:200])
passed=sum(c['passed'] for c in cases)
families={}
for c in cases:
    name=c['name'].split('/')[0]
    entry=families.setdefault(name,dict(total=0,passed=0))
    entry['total']+=1
    entry['passed']+=int(c['passed'])
Path('results.json').write_text(json.dumps(dict(counts=dict(total=len(cases),**{'pass':passed,'fail':len(cases)-passed}),
    families=families,cases=cases,metrics=names,limits=limits.tolist()),allow_nan=False,indent=2))
if passed==len(cases)==50: Path('reward.txt').write_text('1.0\n')
