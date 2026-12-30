import os,sys,tempfile,subprocess,time,json,signal
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/tests')
from phantom import generate,families
from metrics import score,limits,names,pool
torch.set_num_threads(1)
log=Path('/logs/verifier')
root=Path(sys.argv[1])
worker=Path('/tests/worker.py').read_text()
cases=[]
peak=0
deadline=time.monotonic()+576
def record(group,name,ok,**kw):
    row=dict(family=group,name=name,passed=bool(ok),**kw)
    cases.append(row)
    print(row,flush=True)
    def counts(rows):
        p=sum(c['passed'] for c in rows)
        return {'total':len(rows),'pass':p,'fail':len(rows)-p}
    summary={k:counts([c for c in cases if c['family']==k]) for k in dict.fromkeys(c['family'] for c in cases)}
    (log/'results.json').write_text(json.dumps(dict(counts=counts(cases),families=summary,cases=cases,peak_bytes=peak),indent=2,allow_nan=False))

def run(args,shapes):
    global peak
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        path=Path(tmp)
        np.savez(path/'inputs.npz',*args)
        os.chown(tmp,65534,65534)
        p=subprocess.Popen([sys.executable,'-IB','-c',worker],cwd=tmp,user=65534,group=65534,extra_groups=[],
            start_new_session=True,env=dict(os.environ,HOME=tmp,TMPDIR=tmp),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL)
        try:
            while p.poll() is None:
                if time.monotonic()>deadline: raise TimeoutError('suite deadline')
                cg=Path('/sys/fs/cgroup')
                if (cg/'memory.current').exists():
                    mem=int((cg/'memory.current').read_text())
                    stat=dict(line.split() for line in (cg/'memory.stat').read_text().splitlines())
                    peak=max(peak,mem-int(stat['inactive_file']))
                    if peak>=3*1024**3: raise MemoryError('memory budget')
                time.sleep(.08)
            if p.returncode: raise RuntimeError('worker exit '+str(p.returncode))
        finally:
            try: os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            p.wait()
        size=sum(int(np.prod(sh)) for sh in shapes)
        target=path/'outputs'
        if target.is_symlink() or not target.is_file() or target.stat().st_size!=size*args[0].itemsize:
            raise ValueError('output length')
        raw=np.fromfile(target,dtype=args[0].dtype,count=size)
        assert np.isfinite(raw).all()
        return [a.reshape(sh) for a,sh in zip(np.split(raw,np.cumsum([np.prod(sh) for sh in shapes[:-1]])),shapes)]

def pull(src,f):
    axes=[torch.arange(n,dtype=f.dtype) for n in f.shape[2:]]
    xyz=torch.meshgrid(*axes,indexing='ij')
    grid=torch.stack([2*((xyz[j]+f[:,j])/(len(axes[j])-1))-1 for j in (2,1,0)],-1)
    return torch.nn.functional.grid_sample(src,grid,padding_mode='border',align_corners=True)
def integrate(f,n):
    u=f/(2**n)
    for _ in range(n): u=u+pull(u,u)
    return u
def compare(a,b):
    tol=5e-5 if a.dtype==np.float32 else 1e-9
    ref=b.detach().numpy()
    if not (np.abs(a-ref)<=tol*(1+np.abs(ref))).all(): raise ValueError('numerical mismatch')

def operators():
    rng=np.random.default_rng(9381)
    for dtype,B,C,shape in [(np.float32,2,4,(7,19,56)),(np.float64,1,1,(21,8,13)),(np.float64,2,3,(9,16,11))]:
        src=rng.uniform(-.7,.7,(B,C,*shape)).astype(dtype)
        fs=(B,3,*shape)
        f=(rng.integers(-4,4,fs)+rng.uniform(.12,.88,fs)).astype(dtype)
        w=rng.uniform(-.5,.5,src.shape).astype(dtype)
        g=rng.uniform(-.6,.6,fs).astype(dtype)
        args=[src,f,w,g]
        a,b,wt,v=map(torch.from_numpy,args)
        a.requires_grad_()
        b.requires_grad_()
        y=pull(a,b)
        refs=[y,*torch.autograd.grad((y*wt).sum(),(a,b)),*[integrate(v,n) for n in (0,3,7)]]
        returned=run(args,[z.shape for z in refs])
        for j,(act,ref) in enumerate(zip(returned,refs)):
            try: compare(act,ref)
            except ValueError: raise ValueError('failed '+['pull','source gradient','flow gradient','n0','n3','n7'][j])
        record('operator',str(shape),True)
def main():
    try: operators()
    except Exception as exc:
        record('operator','interface',False,error=repr(exc))
        return
    rows=[]
    for i in range(12):
        family=families[i//2]
        try:
            a,b,s,l,truth=generate(i)
            shapes=[(j,3,*a.shape) for j in (1,2)]
            args=[a[None,None],b[None,None],s]
            v,u=run(args,shapes)
            if i==4:
                again=run(args,shapes)
                if not all(np.array_equal(x,y) for x,y in zip([v,u],again)): raise ValueError('repeat mismatch')
            flow=torch.from_numpy(np.concatenate([v,-v]))/torch.tensor(s,dtype=torch.float32).reshape(1,3,1,1,1)
            compare(u,integrate(flow,7))
            result=score(i,u.astype(float),truth,l,s)
            assert np.isfinite(result).all()
            rows.append(result)
            record(family,i,(result<=limits).all(),errors=dict(zip(names,result)))
        except Exception as exc:
            record(family,i,False,error=repr(exc))
            if isinstance(exc,(TimeoutError,MemoryError)): return
    if len(rows)==12:
        avg=np.mean(rows,axis=0)
        record('pool','mean',(avg<=pool).all(),errors=dict(zip(names,avg)))
        if all(c['passed'] for c in cases): (log/'reward.txt').write_text('1.0\n')
main()
