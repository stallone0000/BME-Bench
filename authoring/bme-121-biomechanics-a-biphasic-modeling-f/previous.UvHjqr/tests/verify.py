import ctypes as ct
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
import numpy as np

sys.path.insert(0,'/tests')
from workloads import names, low, high, loads, specimen

root = Path(sys.argv[1])
candidate = root/'candidate'
trusted = root/'trusted'
workspace = Path('/workspace')
axes = 'geometry flux porosity pressure radial hoop'.split()
limits = np.array([[.450,.389,.392,1.01,1.26,1.23],
                   [.627,.592,.598,1.24,1.28,1.51]])
cases = []
peak = 0
active = None

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def terminate(*args):
    if active:
        try:
            os.killpg(active.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    if args:
        raise SystemExit(1)

signal.signal(signal.SIGTERM,terminate)

def restrict():
    for key,cap in [(resource.RLIMIT_AS,2600<<20),(resource.RLIMIT_CORE,0),
                    (resource.RLIMIT_FSIZE,64<<20),(resource.RLIMIT_NPROC,32)]:
        resource.setrlimit(key,(cap,cap))
    os.setgroups([])
    os.setgid(50121)
    os.setuid(50121)

def run(cmd,data=None):
    global peak,active
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out:
        inp.write(json.dumps(data).encode())
        inp.seek(0)
        active = subprocess.Popen(cmd,cwd=candidate,stdin=inp,stdout=out,stderr=subprocess.DEVNULL,
                                  preexec_fn=restrict,start_new_session=True,
                                  env=dict(PATH='/usr/bin:/bin',OPENBLAS_NUM_THREADS='1',
                                           OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
        try:
            while active.poll() is None:
                rss=0
                for path in Path('/proc').glob('[0-9]*/statm'):
                    try:
                        rss+=int(path.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                    except (OSError,IndexError):
                        continue
                peak=max(peak,rss)
                require(rss<=3<<30,'memory')
                time.sleep(.04)
            require(active.returncode==0,'process exit '+str(active.returncode))
            out.seek(0)
            buf=out.read(65537)
            require(len(buf)<=65536,'output length')
            if data is not None:
                return json.loads(buf)
        finally:
            terminate()
            active.wait()
            active=None

def build():
    import hashlib
    candidate.mkdir(mode=0o755)
    trusted.mkdir(mode=0o700)
    for line in Path('/tests/fixed.sha256').read_text().splitlines():
        digest,name=line.split()
        src=workspace/name
        require(src.is_file() and src.stat().st_size<1<<20,'source')
        content=src.read_bytes()
        require(hashlib.sha256(content).hexdigest()==digest,name)
        for base in (candidate,trusted):
            (base/name).parent.mkdir(parents=True,exist_ok=True)
            (base/name).write_bytes(content)
    for name in ('fit.py','src/NewtonSolver/NewtonSolver.cpp'):
        src=workspace/name
        require(src.is_file() and not src.is_symlink() and src.stat().st_size<=1<<20,name)
        shutil.copyfile(src,candidate/name)
    subprocess.run(['g++','-std=c++17','-O1','-DNDEBUG','-fPIC','-shared','-I.','-Isrc',
                    '-I/usr/include/eigen3','src/System/StateVector.cpp','/tests/reference.cpp',
                    '/tests/audit.cpp','-o','libwall.so'],cwd=trusted,check=True)
    sys.path.insert(0,str(trusted))
    import wall
    wall._lib.audit.argtypes=[ct.c_int,ct.c_double,ct.c_double,wall._arr,ct.c_double,wall._arr,wall._arr]
    lib=candidate/'libwall.so'
    lib.touch()
    os.chown(lib,50121,50121)
    run(['sh','build.sh'])
    os.chown(lib,0,0)
    lib.chmod(0o444)
    return wall

def fields(w,c,m,x):
    n=c['n']
    require(x.shape==(8,n+5) and np.isfinite(x).all(),'states')
    detail=np.full((8,n*7),np.nan)
    for p,row,out in zip(loads,x,detail):
        status=w._lib.audit(n,c['a0'],c['b0'],m,p,row,out)
        require(not status,'physics '+str(status))
    require(np.isfinite(detail).all(),'fields')
    pressure=np.cumsum(detail[:,n-1::-1],axis=1)[:,::-1]
    require(np.max(abs(pressure[:,n//2]/loads-x[:,-1]))<=1e-7,'midpoint')
    q,a,b=x[:,-4:-1].T
    ratios=np.stack([b-a,b+a,b*b-a*a],axis=1)
    return [ratios[2:]/ratios[1],-2*np.pi*q,detail[:,n:3*n],pressure[:,1:],
            detail[:,3*n:5*n],detail[:,5*n:]]

start="""import sys,json,numpy as np
sys.path.insert(0,'.')
c=json.load(sys.stdin)
"""
identify=start+"""import fit
v=np.asarray(fit.identify(c))
if v.dtype.kind not in 'iuf': raise ValueError()
print(json.dumps(v.astype(float).tolist(),allow_nan=False))
"""
sweep=start+"""import wall
print(json.dumps(wall.sweep(*c).tolist(),allow_nan=False))
"""

def evaluate(w,i):
    c,truth=specimen(i,w)
    fine=dict(c,n=2*c['n'])
    ref=fields(w,fine,truth,w.sweep(fine,truth,loads))
    # Compare cell averages at matching fractional wall depths.
    ref[3]=ref[3][:,1::2]
    m=np.array(run(['python3','-IB','-c',identify],c),float)
    require(m.shape==(8,) and np.all((low<=m)&(m<=high)) and m[-1] in (0,1),'material')
    geometry={k:c[k] for k in ['n','a0','b0']}
    x=np.array(run(['python3','-IB','-c',sweep],[geometry,m.tolist(),loads.tolist()]),float)
    pred=fields(w,c,m,x)
    native=fields(w,c,truth,w.sweep(c,truth,loads))
    for k in (2,4,5):
        native[k]=native[k].reshape(8,c['n'],2).mean(axis=2)
        ref[k]=ref[k].reshape(8,c['n'],4).mean(axis=2)
        pred[k]=pred[k].reshape(8,c['n'],2).mean(axis=2)
    def discrepancy(values):
        return np.array([np.mean(abs(u/v-1 if k<2 else u-v))
                         for k,(u,v) in enumerate(zip(values,ref))])
    # Normalize each physical field by its own mesh refinement error.
    err=discrepancy(pred)/np.maximum(discrepancy(native),1.e-12)
    require(np.isfinite(err).all(),'errors')
    return err

def record(family,name,ok,**kw):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**kw))
    print(cases[-1],flush=True)

def main():
    w=build()
    errors=[]
    for i in range(12):
        try:
            err=evaluate(w,i)
            errors.append(err)
            record(names[i//2],str(i),np.all(err<=limits[1]),errors=dict(zip(axes,err)))
        except Exception as exc:
            traceback.print_exc()
            record(names[i//2],str(i),False,error=str(exc)[:160])
    for k,axis in enumerate(axes):
        mean=np.mean(errors,axis=0)[k] if len(errors)==12 else None
        record('means',axis,mean is not None and mean<=limits[0,k],value=mean)

try:
    main()
except Exception as exc:
    traceback.print_exc()
    record('build','setup',False,error=str(exc)[:160])

def counts(rows):
    passed=sum(r['pass'] for r in rows)
    return dict(total=len(rows),fail=len(rows)-passed,**{'pass':passed})

report=dict(counts=counts(cases),cases=cases,peak_sample_bytes=peak,
            families={f:counts([r for r in cases if r['family']==f]) for f in names+['means','build']})
Path('results.json').write_text(json.dumps(report,allow_nan=False,indent=2))
if len(cases)==18 and all(r['pass'] for r in cases):
    Path('reward.txt').write_text('1.0\n')
