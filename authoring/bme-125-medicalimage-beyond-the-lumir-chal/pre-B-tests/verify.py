import io,json,os,signal,subprocess,sys,tempfile,time,traceback
from pathlib import Path
import numpy as np
from anatomy import pair,families,exp
from scores import limits,direction,product

root=Path('/logs/verifier')
worker=Path('/tests/worker.py').read_text()
cases=[]
deadline=time.monotonic()+565
peak=0
def run(data,idx):
    global peak
    buf=io.BytesIO()
    np.savez(buf,**data)
    uid=51000+idx
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as path, tempfile.TemporaryFile() as out:
        os.chown(path,uid,uid)
        buf.seek(0)
        with tempfile.TemporaryFile() as inp:
            inp.write(buf.read())
            inp.seek(0)
            p=subprocess.Popen([sys.executable,'-IB','-c',worker],cwd=path,user=uid,group=uid,
                extra_groups=[],stdin=inp,stdout=out,start_new_session=True,
                env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME=path,OMP_NUM_THREADS='1',
                         MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS='1'))
            try:
                while p.poll() is None:
                    if time.monotonic()>deadline:raise TimeoutError('suite deadline')
                    stat=dict(l.split() for l in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
                    peak=max(peak,int(stat['anon'])+int(stat['shmem']))
                    if peak>=3<<30:raise MemoryError('combined memory')
                    time.sleep(.05)
                if p.returncode:raise ValueError('worker exit '+str(p.returncode))
            finally:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                p.wait()
        out.seek(0)
        return io.BytesIO(out.read())

def read(out,shape,dtype):
    a=np.frombuffer(out.read(np.prod(shape)*np.dtype(dtype).itemsize),dtype).reshape(shape)
    if not np.isfinite(a).all():raise ValueError('nonfinite')
    return a

def check(out,ref,dtype):
    a=read(out,ref.shape,dtype)
    tol=5e-5 if dtype=='f' else 1e-9
    diff=np.max(abs(a-ref)/(1+abs(ref)))
    if not diff<=tol:raise ValueError('relative residual '+str(diff))

def pull(a):
    c=(len(a)-3)//2
    src,u,w=np.split(a.astype(float),[c,c+3])
    size=np.array(u.shape[1:])[:,None,None,None]
    p=np.indices(u.shape[1:])+u
    lo=np.floor(p).astype(int)
    f=p-lo
    y=np.zeros_like(src)
    ds=np.zeros_like(src)
    du=np.zeros_like(u)
    for bits in product([0,1],repeat=3):
        b=np.array(bits)[:,None,None,None]
        ix=tuple(np.clip(lo+b,0,size-1))
        z=src[(slice(None),)+ix]
        coeff=np.where(b,f,1-f)
        wt=coeff.prod(0)
        y+=wt*z
        for l in range(c):np.add.at(ds[l],ix,w[l]*wt)
        for j in range(3):
            du[j]+=(2*bits[j]-1)*coeff[(j+1)%3]*coeff[(j+2)%3]*(z*w).sum(0)
    return y,ds,du

def operators():
    rng=np.random.default_rng(445129)
    data={}
    for dtype in 'fd':
        for c,size in enumerate([(7,9,11),(15,8,9),(9,12,56),(14,11,8)],1):
            shape=(1+c%2,2*c+3,*size)
            a=rng.uniform(-.6,.6,shape).astype(dtype)
            a[:,c:c+3]=rng.integers(-3,3,a[:,c:c+3].shape)+rng.uniform(.12,.88,a[:,c:c+3].shape)
            data['pull'+dtype+str(c)]=a
        for n in (0,3,7):
            data[dtype+str(n)]=rng.uniform(-.75,.75,(2,3,11,13,9)).astype(dtype)
    out=run(data,0)
    for k,a in data.items():
        if k.startswith('pull'):
            for ref in zip(*(pull(b) for b in a)):check(out,np.stack(ref),a.dtype.char)
        else:
            check(out,np.stack([exp(b.astype(float),np.indices(b.shape[1:]),int(k[-1])) for b in a]),a.dtype.char)
    assert not out.read()

def evaluate(i,row):
    s,x,r,sc=pair(i)
    data=dict(images=np.stack([a[0] for a in sc])[:,None,None],s=s)
    out=run(data,i+1)
    if i==0 and out.getvalue()!=run(data,21).getvalue():raise ValueError('nondeterministic')
    v=read(out,x.shape,'f')/s.astype('f')[:,None,None,None]
    ref=np.stack([exp(sign*v,x.astype('f')) for sign in (1,-1)])
    u=read(out,ref.shape,'f')
    assert not out.read()
    delta=np.max(abs(u-ref)/(1+abs(ref)))
    if not delta<=5e-5:raise ValueError('integration residual '+str(delta))
    u=u.astype(float)
    metrics,lows=zip(*(direction(s,x,r[j],r[1-j],sc[j],sc[1-j],u[j],u[1-j]) for j in range(2)))
    row.update(min_det=min(lows),directions=np.array(metrics).tolist())
    return np.mean(metrics,0)

def save():
    def count(rows):
        n=sum(r['pass'] for r in rows)
        return dict(total=len(rows),**{'pass':n},fail=len(rows)-n)
    groups={k:count([r for r in cases if r['family']==k]) for k in sorted(set(r['family'] for r in cases))}
    result=dict(counts=count(cases),families=groups,cases=cases,peak_bytes=peak)
    (root/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    if len(cases)==14 and not result['counts']['fail']:(root/'reward.txt').write_text('1.0\n')

scores=[]
for i in range(-1,13):
    row={'id':i,'family':'operators' if i<0 else 'pool' if i==12 else families[i%6],'pass':False}
    try:
        if time.monotonic()>deadline:raise TimeoutError('suite deadline')
        if i<0:
            operators()
            row['pass']=True
        else:
            if i==12:
                if len(scores)!=12:raise ValueError('incomplete suite')
                values=np.mean(scores,0)
            else:
                values=evaluate(i,row)
                scores.append(values)
            row['errors']=dict(zip(limits,values.tolist()))
            row['failed']=[k for k,v in row['errors'].items() if not v<=limits[k][int(i!=12)]]
            row['pass']=not row['failed']
    except Exception as exc:
        row['reason']=repr(exc)
        traceback.print_exc()
    cases.append(row)
    print(row['family'],row['pass'],row.get('errors',row.get('reason')),flush=True)
    save()
