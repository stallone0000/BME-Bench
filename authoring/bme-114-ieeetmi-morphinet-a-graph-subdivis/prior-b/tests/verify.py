import hashlib, json, os, shutil, signal, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
root=Path(sys.argv[1])
sys.path.insert(0,str(root))
from phantom import REGIMES, generate, N
hashes={
    "driver.py": "34ebbcb7451cd5ebc2527a846bd2a16b32ba6966a57ab5f39d7c757ba43fc23d",
    "heart.obj": "75af54c0c5f1f0aae087067fef191a5aff1e77996c356e673651a484b54bfaef",
    "model/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "model/geometry.py": "461dbdc006ddc427168e7b1e2931deac69c068d15dd2c6ffa6c8ce8b7122be02",
    "model/mesh_operations.py": "7779b544ccb7691cb4607b1b49c0e1bc8083237f6520389a3813ebb966a541ee",
    "model/networks.py": "feb21b2a7845aa6495a2ff38723116f1c80025f512690a1435e866791d9ccbb4",
}
names=['coarse','normal','tail','strain','jerk','pump']
mean=np.array([.560,.081,.285,.00575,.113,.174])
limit=np.array([.735,.128,.420,.00740,.137,.325])
cases=[dict(name=r[0],**{'pass':False}) for r in REGIMES]+[{'name':'pooled','pass':False}]
report=dict(cases=cases)
def geometry(x,f,u):
    def area(y):
        a,b,c=(y[...,v,:] for v in f.T)
        return np.cross(b-a,c-a)
    A=area(x)
    B=area(x+u)
    return [float(np.linalg.norm(u,axis=-1).max()),
            float(((A*B).sum(-1)/(A*A).sum(-1)).min()),
            float((np.linalg.norm(B,axis=-1)/np.linalg.norm(A,axis=-1)).max())]

def scores(x,n,l,e,a,b,v):
    def rms(y):
        return np.sqrt(np.mean(np.sum(y*y,axis=-1)))
    def lengths(y):
        return np.linalg.norm(y[...,e[:,0],:]-y[...,e[:,1],:],axis=-1)
    err=b-v
    pump=[]
    for k in [0,1]:
        def vol(y):
            return ConvexHull(y[l==k]).volume
        pump.append(100*abs(vol(x+b[-1])-vol(x+v[-1]))/vol(x))
    return np.array([rms(a-v[:,:N]),np.sqrt(np.mean((err*n).sum(-1)**2)),
                     np.quantile(np.linalg.norm(err,axis=-1),.95),
                     rms(((lengths(x+b)-lengths(x+v))/lengths(x))[...,None]),
                     rms(np.diff(np.concatenate([np.zeros_like(err[:1]),err]),n=3,axis=0)),
                     max(pump)])

def monitor(proc):
    start=time.monotonic()
    peak=0
    try:
        while proc.poll() is None:
            rss=0
            for pid in [os.getpid(),proc.pid]:
                try:
                    rss+=int(Path('/proc/%d/statm'%pid).read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                except FileNotFoundError:
                    pass
            peak=max(peak,rss)
            if peak>3*1024**3:
                raise MemoryError('RSS')
            if time.monotonic()-start>500:
                raise TimeoutError()
            time.sleep(.025)
        if proc.returncode:
            raise ValueError('inference exit %s'%proc.returncode)
    finally:
        report.update(inference_sec=time.monotonic()-start,peak_bytes=peak)
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

def grade():
    stage=root/'stage'
    (stage/'model').mkdir(parents=True)
    for path,digest in hashes.items():
        src=Path('/workspace')/path
        if not src.is_file() or src.resolve()!=src:
            raise ValueError(path)
        dest=stage/path
        shutil.copyfile(src,dest)
        same=hashlib.sha256(dest.read_bytes()).hexdigest()==digest
        if same==(path in ['model/networks.py','model/mesh_operations.py']):
            raise ValueError('submission boundary '+path)
    sys.path.insert(0,str(stage))
    from model.geometry import rest_mesh
    template,l,low,high,_,edges=rest_mesh()
    targets=[]
    for i in range(len(REGIMES)):
        data,v=generate(i,template,high)
        x=data['xyz']
        for d,p,r in (geometry(x[:N],low,v[:,:N]),geometry(x,high,v)):
            if not (d<=23.5 and p>=.30 and r<=1.35):
                raise ValueError(f'infeasible truth {i} {d} {p} {r}')
        targets.append((data['xyz'],data['normal'],v))
        np.savez(stage/('input%d.npz'%i),**data)
    shutil.copyfile(root/'worker.py',stage/'worker.py')
    root.chmod(0o711)
    for path in root.glob('*.py'):
        path.chmod(0o600)
    for path in stage.rglob('*'):
        path.chmod(0o755 if path.is_dir() else 0o644)
    stage.chmod(0o755)
    with (root/'out').open('w+b') as stream:
        proc=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=stage,stdout=stream,
                              user=65534,group=65534,extra_groups=[],start_new_session=True)
        monitor(proc)
        if stream.tell()!=12*7*(N+len(l))*3*8:
            raise ValueError('output size')
        stream.seek(0)
        values=[]
        for case,(x,n,v) in zip(cases,targets):
            a,b=[np.fromfile(stream,'<f8',7*k*3).reshape(7,k,3) for k in (N,len(l))]
            if not np.isfinite(a).all() or not np.isfinite(b).all():
                raise ValueError('nonfinite')
            bounds=[geometry(x[:N],low,a),geometry(x,high,b)]
            ok=all(d<=23.5 and p>=.30 and r<=1.35 for d,p,r in bounds)
            metrics=scores(x,n,l,edges,a,b,v)
            values.append(metrics)
            case.update(geometry=bounds,metrics=dict(zip(names,metrics)))
            case['pass']=bool(ok and (metrics<=limit).all())
        pooled=np.mean(values,axis=0)
        cases[-1].update(metrics=dict(zip(names,pooled)))
        cases[-1]['pass']=bool((pooled<=mean).all())

try:
    grade()
except BaseException as exc:
    report['error']=type(exc).__name__+' '+str(exc)[:200]
    cases[-1]['pass']=False
passed=sum(c['pass'] for c in cases)
report.update(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
              families={c['name']:c['pass'] for c in cases})
Path('results.json').write_text(json.dumps(report,allow_nan=False,indent=2))
Path('reward.txt').write_text('1.0\n' if passed==len(cases) else '0.0\n')
