import hashlib,json,os,resource,shutil,signal,subprocess,sys
from pathlib import Path
import numpy as np

root=Path('/tests')
work=Path('/workspace')
scratch=Path(sys.argv[1])
jail=scratch/'jail'
log=Path('/logs/verifier')
axes='tissue interface impulse moment markers deformation'.split()
pooled=np.array([0.0171, 0.00425, 0.00141, 0.00181, 0.00478, 0.0117])
single=np.array([0.02235, 0.00547, 0.00224, 0.00256, 0.0064, 0.01735])
lo=np.array([1]*4+[.10]*2+[1.18]*2+[.025]*2)
hi=np.array([4]*4+[.72]*2+[1.98]*2+[.36]*2)
cases=[]
def record(family,name,ok,**extra):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**extra))
def require(ok,msg):
    if not ok: raise ValueError(msg)
def limit(kind,value):
    resource.setrlimit(kind,(value,value))
def isolate():
    os.chroot(jail)
    os.chdir('/')
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    limit(resource.RLIMIT_AS,768<<20)
    limit(resource.RLIMIT_FSIZE,2<<20)
    limit(resource.RLIMIT_NPROC,1)
    limit(resource.RLIMIT_CORE,0)
def launch(argv,data=None):
    run=data is not None
    with (scratch/'stdout').open('w+b') as out,(scratch/'stderr').open('w+b') as err:
        with subprocess.Popen(argv,cwd=scratch,stdin=subprocess.PIPE,stdout=out,stderr=err,
                start_new_session=True,env={'PATH':'/usr/bin:/bin'},preexec_fn=isolate if run else
                lambda:limit(resource.RLIMIT_AS,2600<<20)) as child:
            try: child.communicate(data.encode() if run else None,timeout=30 if run else 160)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL)
                raise ValueError('timeout')
            err.seek(0)
            require(child.returncode==0,f'exit {child.returncode} '+err.read(300).decode(errors='replace'))
        if run:
            require(max(out.tell(),os.fstat(err.fileno()).st_size)<=2<<20,'output cap')
            out.seek(0)
            values=np.array([float(v) for v in out.read().split()])
            require(np.isfinite(values).all(),'nonfinite')
            return values
def build():
    (scratch/'core').mkdir()
    edits=['identify.cpp','core/constitutive_models.h','core/mpm_rigid_contact.h']
    fixed={p:h for h,p in (line.split() for line in (root/'fixed.sha256').read_text().splitlines())}
    for p in [*fixed,*edits]:
        f=work/p
        require(f.is_file() and not f.is_symlink() and f.resolve()==f and f.stat().st_size<=256*1024,p)
        data=f.read_bytes()
        if p in fixed: require(hashlib.sha256(data).hexdigest()==fixed[p],p)
        (scratch/p).write_bytes(data)
    shutil.copyfile(root/'observer.cpp',scratch/'observer.cpp')
    launch(['sh','build.sh'])
    jail.mkdir(mode=0o755)
    (scratch/'bench').rename(jail/'bench')
def rms(x): return np.sqrt(np.mean(x*x))
def fields(x,phase):
    y=x[2:-512*12].reshape(-1,84)
    f=x[-512*12:].reshape(-1,12)[:,3:].reshape(-1,3,3)
    lag=np.resize(phase,len(y))[:,None]
    loads=y[:,:12]
    z=(1-lag)*loads+lag*np.vstack([np.zeros(12),loads[:-1]])
    return [z[:,[0,1,2,6,7,8]],z[:,[3,4,5,9,10,11]],y[:,12:],f-np.eye(3)]
def replay(d,p):
    x=launch(['/bench'],d['replay']+' '.join(map(str,p))+'\n')
    require(len(x)==len(d['mid']),'trace size')
    require(.65<=x[0]<=1<=x[1]<=1.45,'determinant')
    return x
def grade():
    build()
    record('host','build',True)
    scores=[]
    for i in range(12):
        d=json.loads((root/f'{i}.json').read_text())
        try:
            x=replay(d,(hi+lo)/2)
            ratio=np.max(abs(x-d['mid'])/(.0003+.00002*np.abs(d['mid'])))
            record('midpoint',i,ratio<=1,ratio=ratio)
        except Exception as e: record('midpoint',i,False,error=str(e))
        try:
            p=launch(['/bench','fit'],d['fit'])
            phase=p[10:]
            p=p[:10]
            require(len(phase)==len(d['phase']) and (.02<=phase).all() and (phase<=.48).all(),'clock')
            require(p.size==10 and (lo<=p).all() and (p<=hi).all(),'parameter box')
            err=(p-d['p'])/(hi-lo)
            x=replay(d,p)
            s=np.array([rms(err[:6]),rms(err[6:])]+[rms(a-b)/rms(b) for a,b in zip(fields(x,phase),fields(np.array(d['truth']),d['phase']))])
            require(np.isfinite(s).all(),'invalid score')
            scores.append(s)
            for key,val,cap in zip(axes,s,single): record(key,i,val<=cap,value=val,limit=cap)
        except Exception as e:
            for key in axes: record(key,i,False,error=str(e))
    for j,key in enumerate(axes):
        val=np.mean(np.array(scores)[:,j]) if len(scores)==12 else None
        record(key,'mean',val is not None and val<=pooled[j],value=val,limit=pooled[j])
try: grade()
except Exception as e: record('host','execution',False,error=str(e))
def counts(rows):
    n=sum(c['pass'] for c in rows)
    return {'total':len(rows),'pass':n,'fail':len(rows)-n}
families={k:counts([c for c in cases if c['family']==k]) for k in sorted(set(c['family'] for c in cases))}
(log/'results.json').write_text(json.dumps(dict(counts=counts(cases),families=families,cases=cases),allow_nan=False,indent=2))
if all(c['pass'] for c in cases): (log/'reward.txt').write_text('1.0\n')
