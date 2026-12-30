import hashlib,io,json,os,stat,subprocess,sys
from pathlib import Path
work=Path(sys.argv[1])
sys.path[:0]=['/tests',str(work)]
cases=[]
def check(family,name,ok,**details):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**details))

def require(ok,label):
    if not ok:
        raise ValueError(label)

def prepare():
    files={line.split()[1]:line.split()[0] for line in Path('/tests/fixed.sha256').read_text().splitlines()}
    for name,digest in {**files,'detector.py':None,'leapCT.py':None}.items():
        src=Path('/workspace')/name
        require(stat.S_ISREG(src.lstat().st_mode),name)
        data=src.read_bytes()
        require(not digest or hashlib.sha256(data).hexdigest()==digest,name)
        (work/name).write_bytes(data)
        (work/name).chmod(0o444)
    check('integrity','fixed dependencies',True)

def send(x):
    proc.stdin.write(x.astype('<f8',copy=False).tobytes())
    proc.stdin.flush()

def receive(shape):
    n=int(np.prod(shape))*8
    buf=proc.stdout.read(n)
    require(len(buf)==n,'short response')
    v=np.frombuffer(buf,'<f8').reshape(shape)
    require(np.isfinite(v).all(),'nonfinite response')
    return v

def run(k):
    rng=np.random.default_rng(2851077+k)
    errors,drifts,offsets,readouts=[],[],[],[]
    for epoch,(a,x,D,C,H) in enumerate(exam(k)):
        if not epoch:
            ref=np.zeros_like(x)
            flat=np.zeros_like(C)
            memory=np.ones((2,len(C)))
        payload=io.BytesIO()
        np.savez(payload,**{key:v for key,v in a.items() if key not in ('mask','rays')},
                 reference=ref,flat=flat,memory=memory)
        raw=payload.getvalue()
        proc.stdin.write(len(raw).to_bytes(8,'little')+raw)
        z=np.zeros_like(x)
        mask=a['mask']
        locked=~a['valid'].any(-1)
        for stage in range(4):
            send(z)
            z,d,b,t,g=map(receive,[x.shape,D.shape,C.shape,(),()])
            label=f'{k}/{epoch}/{stage}'
            require(z.min()>=0 and z.max()<=2.5 and not z[:,~mask].any(),'image '+label)
            require(abs(d).max()<=.4 and np.array_equal(d[locked],a['encoder'][locked]),'drift '+label)
            require(abs(b).max()<=1.5 and t in (0,1) and 0<=g<=1.5,'parameters '+label)
            check('bounds',label,True)
            f=rng.standard_normal(x.shape)
            send(f)
            err=abs(receive(H.shape)-linear(project(a,f),d)).max()
            q=rng.standard_normal(H.shape)
            send(q)
            at=np.stack([m.T@u.ravel() for m,u in zip(a['rays'],linear(q,-d))]).reshape(x.shape)
            adj=abs(receive(x.shape)-at).max()
            check('forward',label,err<=1e-7,error=float(err))
            check('adjoint',label,adj<=1e-7,error=float(adj))
            z=prior.advance(z,mask,stage,int(t),float(g))
            require(np.isfinite(z).all(),'prior')
        ref,flat=z,b
        pred,memory,_=replay(a,z,d,b,memory)
        errors.append((z-x)[:,mask])
        drifts.append((d-D).ravel())
        offsets.append(b)
        readouts.append((pred-H).ravel())
    e=np.array(errors)
    power=lambda x: np.mean(np.square(x))
    cal=4*power(np.concatenate(drifts))+power(np.array(offsets)-C)+power(offsets[1]-offsets[0])
    return np.sqrt([power(e),power(e[1]-e[0]),power(e[:,1]-e[:,0]),cal,power(np.concatenate(readouts))])

proc=None
try:
    prepare()
    import numpy as np
    from sampler import Sampler
    from scans import exam,REGIMES,linear,project,replay
    prior=Sampler()
    home=work/'home'
    home.mkdir()
    os.chown(home,65534,65534)
    proc=subprocess.Popen([sys.executable,'-IB',str(work/'worker.py')],cwd=home,user=65534,group=65534,
        extra_groups=[],env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME=str(home),OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'),stdin=-1,stdout=-1,stderr=-3)
    axes=['attenuation','temporal','section','calibration','projection']
    values=[]
    for k in range(12):
        row=run(k)
        values.append(row)
        for axis,value,limit in zip(axes,row,[.001020,.000259,.000510,.001650,.008250]):
            check(REGIMES[k//3],f'{k}/{axis}',value<=limit,value=float(value),limit=limit)
    proc.stdin.close()
    check('protocol','clean exit',not proc.stdout.read(1) and proc.wait()==0)
    for axis,value,limit in zip(axes,np.mean(values,0),[.000930,.000225,.000423,.001350,.007150]):
        check('pooled',axis,value<=limit,value=float(value),limit=limit)
except Exception as exc:
    check('protocol',type(exc).__name__,False,reason=str(exc)[:160])
finally:
    if proc and proc.poll() is None:
        proc.kill()
        proc.wait()
    families={}
    for c in cases:
        f=c['family']
        families[f]=families.get(f,True) and c['pass']
    passed=sum(c['pass'] for c in cases)
    with open('results.json','w') as out:
        json.dump({'counts':{'total':len(cases),'pass':passed,'fail':len(cases)-passed},
                   'families':families,'cases':cases},out)
