import collections, hashlib, json, os, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from experiment import batch,replay,settings

root = Path(__file__).resolve().parent
work = Path('/workspace')
log = Path('/logs/verifier')
scratch = Path(sys.argv[1])
limits = np.loadtxt(root/'limits')
axes = 'Passage Transit Storage Arrival Response Flow'.split()
cases = []
scores = {}
start = time.monotonic()
peak = 0

def record(name,ok,**info):
    cases.append(dict(family=name,passed=bool(ok),**info))

def emit():
    families = {}
    for family in ['all']+sorted(set(c['family'] for c in cases)):
        rows = [c for c in cases if family=='all' or c['family']==family]
        passed = sum(c['passed'] for c in rows)
        families[family] = {'total':len(rows),'pass':passed,'fail':len(rows)-passed}
    counts = families.pop('all')
    (log/'results.json').write_text(json.dumps(dict(counts=counts,families=families,cases=cases,
        peak_rss_bytes=peak,seconds=time.monotonic()-start),allow_nan=False,indent=2))
    (log/'reward.txt').write_text('1.0\n' if counts['fail']==0 and len(scores)==60 else '0.0\n')

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def evaluate(path,d,truth):
    a0,p0,c0,m0 = truth
    with path.open('rb') as src:
        a,p,c,m = [np.fromfile(src,float,count=v.size).reshape(v.shape) for v in truth]
        check(not src.read(1),'extra data')
    check(all(np.isfinite(v).all() for v in (a,p,c,m)),'nonfinite')
    check(a.min()>=0 and abs(a[:,0]).max()<=1e-10 and abs(a.max(-1)-1).max()<=1e-10,'input curve')
    check((p>=[3,.18,2,.25,0,0,0]).all() and (p<=[140,13,40,2.5,7,1,.4]).all(),'bounds')
    cc,mm,_ = replay(d,a,p)
    check(c.min()>=0 and m.min()>0 and abs(c-cc).max()<=1e-8 and abs(m-mm).max()<=1e-8
          and abs(m[...,2]*m[...,0]-60*m[...,1]).max()<=1e-8,'physics')
    def rel(x,y,w=1):
        return np.sqrt(((x-y)**2*w).sum(-1)/(y**2*w).sum(-1)).mean()
    def ratio(x,y):
        return abs(np.log(x/y)).mean()
    delta = p-p0
    return np.array([rel(c[:,:,:2],c0[:,:,:2],.2+.8*a0[:,None,None]),
        ratio(m[...,2],m0[...,2]),ratio(p[...,2],p0[...,2]),
        d['dt']*abs(delta[...,4]+d['lag']*delta[...,5]).mean(),
        rel(c[:,:,2]-c[:,:,0],c0[:,:,2]-c0[:,:,0]),ratio(m[...,0],m0[...,0])])

def run():
    global peak
    files = {}
    for line in (root/'hashes').read_text().splitlines():
        digest,name = line.split()
        src = work/name
        check(src.is_file() and src.resolve()==src and src.stat().st_size<2**26,name)
        files[name] = src.read_bytes()
        check((hashlib.sha256(files[name]).hexdigest()!=digest)==name.startswith('core/'),name)
    record('source',True)
    pending = collections.deque((i,j) for j in range(5) for i in range(12))
    active = {}
    try:
        while pending or active:
            check(time.monotonic()-start<565,'timeout')
            while pending and len(active)<4:
                i,j = pending.popleft()
                wd = Path(tempfile.mkdtemp(dir=scratch))
                wd.chmod(0o755)
                for name,content in files.items():
                    (wd/name).parent.mkdir(exist_ok=True)
                    (wd/name).write_bytes(content)
                shutil.copyfile(root/'worker.py',wd/'worker.py')
                d,truth = batch(i,j)
                np.savez(wd/'input.npz',**d)
                uid = 31000+12*j+i
                (wd/'output').touch()
                os.chown(wd/'output',uid,uid)
                proc = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=wd,user=uid,group=uid,
                    extra_groups=[],start_new_session=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                    env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',
                             OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
                active[proc] = i,j,wd,d,truth
            rss = 0
            for pid in [os.getpid()]+[p.pid for p in active]:
                try:
                    rss += int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                except (OSError,IndexError):
                    pass
            peak = max(peak,rss)
            check(peak<=3*2**30,'aggregate memory')
            for proc in list(active):
                if proc.poll() is None:
                    continue
                i,j,wd,d,truth = active.pop(proc)
                try:
                    check(proc.returncode==0,f'worker exit {proc.returncode}')
                    s = evaluate(wd/'output',d,truth)
                    scores[i,j] = s
                    record('batch',True,regime=i+1,batch=j+1,errors=s.tolist())
                except Exception as e:
                    record('batch',False,regime=i+1,batch=j+1,error=str(e))
                shutil.rmtree(wd)
            time.sleep(.02)
    finally:
        for p in active:
            if p.poll() is None:
                os.killpg(p.pid,signal.SIGKILL)
            p.wait()
    record('resources',True)
    rows = {}
    for i in range(12):
        if all((i,j) in scores for j in range(5)):
            rows[i+1] = np.mean([scores[i,j] for j in range(5)],axis=0)
    if len(rows)==12:
        rows[0] = np.mean(list(rows.values()),axis=0)
    for i in range(13):
        for k,name in enumerate(axes):
            v = rows[i][k] if i in rows else None
            record(name,v is not None and v<=limits[i,k],regime=i,value=v,limit=limits[i,k])

try:
    run()
except Exception as e:
    record('verification',False,error=str(e))
emit()
