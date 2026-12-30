import ctypes as ct
import hashlib, json, os, resource, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tests')
from workloads import generate,design

start=time.monotonic()
base=Path(sys.argv[1])
work=base/'work'
tests=Path('/tests')
loads=[.8,2,4.7,8.1,12.5,16.3,19.6,22]
axes='geometry flux porosity pressure radial hoop'.split()
mean_limit=np.array([.450,.389,.392,1.01,1.26,1.23])
limit=np.array([.627,.592,.598,1.24,1.28,1.51])
low=[140,6,.8,3,.025,.30,.0013,0]
high=[280,22,3,7.5,.15,.52,.005,1]
worker=(tests/'worker.py').read_text()
records=[]
scores=[]
peak=0

def check(ok,reason):
    if not ok:
        raise ValueError(reason)

def restrict():
    resource.setrlimit(resource.RLIMIT_AS,(2600<<20,)*2)
    resource.setrlimit(resource.RLIMIT_FSIZE,(64<<20,)*2)
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def run(cmd,data=None):
    global peak
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p=subprocess.Popen(cmd,cwd=work,preexec_fn=restrict,start_new_session=True,
                           stdin=subprocess.PIPE,stdout=out,stderr=err)
        try:
            if data is not None: p.stdin.write(json.dumps(data).encode())
            p.stdin.close()
            while p.poll() is None:
                check(time.monotonic()-start<565,'time budget')
                path=Path('/sys/fs/cgroup/memory.current')
                if path.exists():
                    rss=int(path.read_text())-int(Path('/sys/fs/cgroup/memory.stat').read_text().split('file ')[1].split()[0])
                    peak=max(peak,rss)
                    check(peak<3<<30,'memory budget')
                time.sleep(.025)
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
        if p.returncode:
            err.seek(0)
            print(err.read(500),flush=True)
            raise ValueError('worker exit '+str(p.returncode))
        if data is not None:
            out.seek(0)
            raw=out.read(65537)
            check(len(raw)<=65536 and raw.count(b'\n')==1,'stdout')
            return np.array(json.loads(raw),float)

def build():
    global lib
    work.mkdir(mode=0o755)
    files=dict(line.split()[::-1] for line in (tests/'fixed.sha256').read_text().splitlines())
    files.update({'fit.py':None,'src/NewtonSolver/NewtonSolver.cpp':None})
    for name,digest in files.items():
        src=Path('/workspace')/name
        check(src.is_file() and not src.is_symlink() and src.stat().st_size<=2**20,name)
        buf=src.read_bytes()
        check(not digest or hashlib.sha256(buf).hexdigest()==digest,name)
        dest=work/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(buf)
        dest.chmod(0o444)
    subprocess.run(['g++','-std=c++17','-O3','-DNDEBUG','-fPIC','-shared','-Isrc','-I/usr/include/eigen3',
                    'src/System/StateVector.cpp',tests/'reference.cpp',tests/'audit.cpp','bridge.cpp',
                    '-o',base/'truth.so'],cwd=work,check=True)
    lib=ct.CDLL(str(base/'truth.so'))
    arr=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    lib.sweep.argtypes=[ct.c_int,ct.c_double,ct.c_double,arr,ct.c_int,arr,arr]
    lib.inspect.argtypes=[ct.c_int,ct.c_double,ct.c_double,arr,ct.c_double,arr,arr]
    # Sticky directory allows linker output but protects root-owned inputs.
    work.chmod(0o1777)
    try: run(['sh','build.sh'])
    finally: work.chmod(0o755)
    so=work/'libwall.so'
    check(so.is_file() and not so.is_symlink(),'library')
    os.chown(so,0,0)
    so.chmod(0o555)

def solve(c,m,p):
    n=c['n']
    idx=np.argsort(p)
    p=np.array(p)[idx]
    x=np.empty((len(p),n+5))
    status=lib.sweep(n,c['a0'],c['b0'],np.array(m,float),len(p),np.array(p,float),x)
    check(status==0 and np.isfinite(x).all(),'reference '+str(status))
    return x[np.argsort(idx)]

def fields(c,m,x,stride):
    n=c['n']
    check(x.shape==(8,n+5) and np.isfinite(x).all(),'state')
    q,a,b,mid=x[:,-4:].T
    check(((a>0)&(b>a)&(q<0)).all(),'radii or flux')
    ref=a[:,None]+(b-a)[:,None]*np.linspace(0,1,n+1)-x[:,:n+1]
    check((np.diff(ref)>0).all() and np.max(abs(ref[:,[0,-1]]-[c['a0'],c['b0']]))<=1e-8,'reference positions')
    buf=np.empty((8,1+11*n))
    for row,p,out in zip(x,loads,buf):
        check(lib.inspect(n,c['a0'],c['b0'],m,p,row,out)==0,'assembly')
    check(np.isfinite(buf).all() and buf[:,0].max()<=1e-7,'residual')
    cells=buf[:,1:].reshape(8,n,11)
    drops=cells[:,:,0]
    press=np.cumsum(drops[:,::-1],axis=1)[:,::-1]
    check((drops>0).all() and abs(press[:,n//2]/loads-mid).max()<=1e-7,'pressure')
    gp=cells[:,:,1:].reshape(8,2*n,5)
    r,phi,J=gp[:,:,:3].transpose(2,0,1)
    check(((J>0)&(phi>0)&(phi<1)).all(),'volume')
    area=2*(b-a)*(r*(1-phi)).mean(axis=1)
    check(abs(area/((c['b0']**2-c['a0']**2)*(1-m[5]))-1).max()<=1e-6,'solid area')
    geom=np.array([b-a,b+a,b*b-a*a])
    def avg(k): return gp[:,:,k].reshape(8,-1,2*stride).mean(axis=2)
    return geom[:,2:]/geom[:,1:2],-2*np.pi*q,avg(1),press[:,stride::stride],avg(3),avg(4)

def distance(x,target):
    return np.array([np.abs(a/b-1 if i<2 else a-b).mean() for i,(a,b) in enumerate(zip(x,target))])

def evaluate(i):
    c,m=generate(i,solve)
    fine=dict(c,n=2*c['n'])
    target=fields(fine,m,solve(fine,m,loads),2)
    denom=np.maximum(distance(fields(c,m,solve(c,m,loads),1),target),1e-12)
    def call(kind,data): return run([sys.executable,'-IB','-c',worker,kind],data)
    v=call('fit',c)
    check(v.shape==(8,) and np.all(v>=low) and np.all(v<=high) and v[7] in (0,1),'material')
    x=call('solve',[{k:c[k] for k in ('n','a0','b0')},v.tolist(),loads])
    score=distance(fields(c,v,x,1),target)/denom
    check(np.isfinite(score).all(),'nonfinite')
    scores.append(score)
    return score

def record(family,key,score=None,error=None):
    bound=mean_limit if family=='mean' else limit
    row=dict(family=family,id=key)
    if score is not None:
        row.update(scores=dict(zip(axes,score)),failed=[k for k,b in zip(axes,score>bound) if b])
    if error: row['error']=error
    row['pass']=not error and not row.get('failed')
    records.append(row)
    print(row,flush=True)

try:
    build()
    record('build','clean')
except Exception as exc:
    record('build','clean',error=str(exc) or type(exc).__name__)
for i,(family,*_) in enumerate(design):
    try:
        check(records[0]['pass'],'build failed')
        check(time.monotonic()-start<565,'time budget')
        record(family,i,evaluate(i))
    except Exception as exc:
        record(family,i,error=str(exc) or type(exc).__name__)
if len(scores)==12:
    record('mean','cohort',np.mean(scores,axis=0))
else:
    record('mean','cohort',error='missing scores')
def counts(rows):
    p=sum(r['pass'] for r in rows)
    return {'total':len(rows),'pass':p,'fail':len(rows)-p}
families={f:counts([r for r in records if r['family']==f]) for f in sorted(set(r['family'] for r in records))}
elapsed=time.monotonic()-start
if elapsed>565: record('budget','timeout',error='time budget'); families['budget']=counts(records[-1:])
Path('results.json').write_text(json.dumps(dict(counts=counts(records),families=families,cases=records,
    seconds=elapsed,peak_nonfile_bytes=peak),indent=2,allow_nan=False))
if not counts(records)['fail']: Path('reward.txt').write_text('1.0\n')
