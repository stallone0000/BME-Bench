import sys,os,time,subprocess,hashlib,json,signal,stat
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0,'/tests')
from phantom import generate,replay

logs=Path('/logs/verifier')
limits=np.loadtxt('limits.txt')
axes='Passage Transit Storage Arrival Response Flow'.split()
cases=[]
deadline=time.monotonic()+570
def check(ok,label):
    if not ok: raise ValueError(label)
def record(group,name,ok,**details):
    cases.append(dict(family=group,name=name,**{'pass':bool(ok)},**details))
def finish():
    groups={}
    for item in cases:
        g=groups.setdefault(item['family'],dict(total=0,passed=0))
        g['total']+=1
        g['passed']+=int(item['pass'])
    n=len(cases)
    p=sum(x['pass'] for x in cases)
    result=dict(counts={'total':n,'pass':p,'fail':n-p},families=groups,cases=cases)
    (logs/'results.json').write_text(json.dumps(result,allow_nan=False))
    print(result['counts'],flush=True)
    (logs/'reward.txt').write_text('1.0\n' if n==p else '0.0\n')

def score(data,truth,raw):
    a,p,c,m=[x.reshape(s) for x,s in zip(np.split(raw,[2160,10224,217584]),
                [(36,60),(36,32,7),(36,32,3,60),(36,32,3)])]
    check(np.isfinite(raw).all(),'finite')
    check(a.min()>=0 and abs(a[:,0]).max()<=1e-10 and abs(a.max(1)-1).max()<=1e-10,'arterial')
    check((p>=[3,.18,2,.25,0,0,0]).all() and (p<=[140,13,40,2.5,7,1,.4]).all(),'bounds')
    cr,mr,_=replay(data,a,p)
    check(c.min()>=0 and m.min()>0 and abs(c-cr).max()<=1e-8 and abs(m-mr).max()<=1e-8,'physics')
    check(abs(m[...,0]*m[...,2]-60*m[...,1]).max()<=1e-8,'MTT')
    at,pt,ct,mt=truth
    def relative(x,y,w=1):
        return np.sqrt((w*(x-y)**2).sum(-1)/(w*y**2).sum(-1)).mean()
    diff=p-pt
    return [relative(c[:,:,:2],ct[:,:,:2],.2+.8*at[:,None,None]),
            abs(np.log(m[...,2]/mt[...,2])).mean(),abs(np.log(p[...,2]/pt[...,2])).mean(),
            data['dt']*abs(diff[...,4]+data['lag']*diff[...,5]).mean(),
            relative(c[:,:,2]-c[:,:,0],ct[:,:,2]-ct[:,:,0]),abs(np.log(m[...,0]/mt[...,0])).mean()]

def run(idx):
    try:
        k,j=divmod(idx,5)
        d,truth=generate(k,j)
        wd=Path(sys.argv[1])/str(idx)
        wd.mkdir(mode=0o755)
        for name,src in files.items():
            dest=wd/name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(src)
        np.savez(wd/'input.npz',**d)
        out=wd/'out'
        out.mkdir()
        uid=21000+idx
        os.chown(out,uid,uid)
        env={k:os.environ[k] for k in ('PATH','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')}
        env.update(HOME=str(out),TMPDIR=str(out))
        proc=subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=wd,user=uid,group=uid,
            extra_groups=[],env=env,start_new_session=True,stdout=subprocess.DEVNULL)
        active[idx]=str(proc.pid)
        try:
            while proc.poll() is None:
                check(time.monotonic()<deadline,'deadline')
                rss=0
                for pid in ('self',*list(active.values())):
                    try:
                        rss+=int(Path('/proc',pid,'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                    except (FileNotFoundError,ProcessLookupError): pass
                check(rss<=3*1024**3,'aggregate memory')
                time.sleep(.08)
        finally:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
            active.pop(idx,None)
        check(proc.returncode==0,'worker exit '+str(proc.returncode))
        path=out/'raw'
        st=path.lstat()
        check(stat.S_ISREG(st.st_mode) and st.st_size==221040*8,'output size')
        return score(d,truth,np.fromfile(path,dtype=np.float64))
    except Exception as exc:
        return str(exc)[:180]

def main():
    for line in Path('hashes').read_text().splitlines():
        sha,name=line.split()
        path=Path('/workspace')/name
        check(stat.S_ISREG(path.lstat().st_mode),name)
        files[name]=path.read_bytes()
        changed=hashlib.sha256(files[name]).hexdigest()!=sha
        check(changed==name.startswith('core/'),name)
    record('integration','sources',True)
    rows=[]
    with ThreadPoolExecutor(4) as ex:
        # Keep workers occupied across odd-sized regime boundaries.
        # Consume in batch order so reductions remain deterministic.
        results=ex.map(run,range(60))
        for k in range(12):
            fam='regime-%02d'%(k+1)
            batches=[next(results) for _ in range(5)]
            for j,b in enumerate(batches):
                record(fam,'batch-'+str(j),isinstance(b,list),result=b)
            if any(isinstance(b,str) for b in batches):
                results.close()
                return
            rows.append(np.mean(batches,0))
            print(fam,rows[-1],flush=True)
            for axis,val,limit in zip(axes,rows[-1],limits[k+1]):
                record(fam,axis,val<=limit,error=val,limit=limit)
    for axis,val,limit in zip(axes,np.mean(rows,0),limits[0]):
        record('pool',axis,val<=limit,error=val,limit=limit)
files={'worker.py':Path('worker.py').read_bytes()}
active={}
try: main()
except Exception as e: record('integration','failure',False,reason=str(e))
finish()
