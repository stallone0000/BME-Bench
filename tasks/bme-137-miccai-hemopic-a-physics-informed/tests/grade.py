import hashlib,io,json,os,subprocess,sys,time,tempfile
from pathlib import Path
import numpy as np
from experiment import batch,replay,B,R,T,lo,hi

base=Path(__file__).parent
limits=np.loadtxt(base/'limits')
axes='Passage Transit Storage Arrival Response Flow'.split()
log=Path('/logs/verifier')
worker=(base/'worker.py').read_text()
start=time.monotonic()
peak=0
cases=[]
sources={}
active={}
batches = 10
scores=np.full((len(limits)-1,batches,len(axes)),np.nan)
def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def evaluate(path,data,truth):
    shapes=[(B,T),(B,R,7),(B,R,3,T),(B,R,3)]
    check(path.is_file() and not path.is_symlink() and path.stat().st_size==sum(np.prod(z)*8 for z in shapes),'output size')
    with path.open('rb') as stream:
        a,p,c,m=[np.fromfile(stream,float,count=np.prod(z)).reshape(z) for z in shapes]
    check(all(np.isfinite(x).all() for x in (a,p,c,m)),'nonfinite')
    check((a>=0).all() and abs(a[:,0]).max()<=1e-10 and abs(a.max(1)-1).max()<=1e-10,'arterial')
    check(((p>=lo)&(p<=hi)).all(),'parameter bounds')
    check((c>=0).all() and (m>0).all(),'sign')
    cc,mm,_=replay(a,p,data)
    check(abs(cc-c).max()<=1e-8 and abs(mm-m).max()<=1e-8,'replay')
    check(abs(m[...,2]*m[...,0]-60*m[...,1]).max()<=1e-8,'MTT')
    aa,pp,ct,mt=truth
    w=.2+.8*aa[:,None,None]
    def norm(x):
        return np.sqrt(np.sum(x*x,-1))
    def err(x,y):
        return abs(np.log(x/y)).mean()
    delta=c-ct
    return [np.sqrt(np.sum(w*delta[:,:,:2]**2,-1)/np.sum(w*ct[:,:,:2]**2,-1)).mean(),
            err(m[...,2],mt[...,2]),err(p[...,2],pp[...,2]),
            float(data['dt'])*abs(p[...,4]-pp[...,4]+data['lag']*(p[...,5]-pp[...,5])).mean(),
            (norm(delta[:,:,2]-delta[:,:,0])/norm(ct[:,:,2]-ct[:,:,0])).mean(),
            err(m[...,0],mt[...,0])]

def rss(pid):
    try:
        return int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
    except (FileNotFoundError,ProcessLookupError):
        return 0

def run(root):
    global peak
    for line in (base/'hashes').read_text().splitlines():
        sha,name=line.split()
        path=Path('/workspace')/name
        check(path.is_file() and not path.is_symlink(),name)
        sources[name]=path.read_bytes()
        check((hashlib.sha256(sources[name]).hexdigest()!=sha)==name.startswith('core/'),name)
    queue=list(np.ndindex(*scores.shape[:2]))[::-1]
    while queue or active:
        check(time.monotonic()-start<865,'deadline')
        if queue and len(active)<4:
            i,k=queue.pop()
            d=root/f'{i}-{k}'
            d.mkdir()
            for name,body in sources.items():
                dest=d/name
                dest.parent.mkdir(exist_ok=True)
                dest.write_bytes(body)
            data,truth=batch(i,k)
            with tempfile.TemporaryFile() as stream:
                np.savez(stream,**data)
                stream.seek(0)
                proc=subprocess.Popen([sys.executable,'-IB','-c',worker],cwd=d,stdin=stream,stdout=subprocess.DEVNULL,
                    env=dict(PATH=os.environ['PATH'],HOME=str(d),OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'))
            active[proc]=(i,k,d,data,truth)
        peak=max(peak,rss('self')+sum(rss(p.pid) for p in active))
        check(peak<=3*1024**3,'RSS')
        for proc in list(active):
            if proc.poll() is None:
                continue
            i,k,d,data,truth=active.pop(proc)
            check(proc.returncode==0,f'worker {i+1}.{k+1} exit {proc.returncode}')
            scores[i,k]=evaluate(d/'output',data,truth)
            (d/'output').unlink()
            cases.append(dict(name=f'replay-{i+1}.{k+1}',passed=True,errors=scores[i,k].tolist()))
        if len(active)==4 or not queue:
            time.sleep(.025)
    reg=scores.mean(1)
    for i,row in enumerate(np.vstack([reg.mean(0),reg])):
        for axis,val,cap in zip(axes,row,limits[i]):
            cases.append(dict(name=f'{i or "Pool"}-{axis}',passed=bool(val<=cap),value=val,limit=cap))
try:
    with tempfile.TemporaryDirectory(dir=sys.argv[1]) as temp:
        run(Path(temp))
except Exception as exc:
    cases.append(dict(name='execution',passed=False,error=str(exc)[:300]))
finally:
    for proc in active:
        proc.kill()
        proc.wait()
families={}
for case in cases:
    f=families.setdefault(case['name'].split('-')[0],dict(total=0,passed=0))
    f['total']+=1
    f['passed']+=int(case['passed'])
n=len(cases)
p=sum(x['passed'] for x in cases)
(log/'results.json').write_text(json.dumps(dict(counts={'total':n,'pass':p,'fail':n-p},families=families,cases=cases,
    peak_bytes=peak,seconds=time.monotonic()-start),allow_nan=False))
(log/'reward.txt').write_text('1.0\n' if p==n==scores.shape[0]*batches+limits.size else '0.0\n')
