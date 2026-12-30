import multiprocessing
import os,sys,time,resource,signal,subprocess,json,hashlib,stat,select,traceback
from pathlib import Path
from contextlib import contextmanager
sys.path.insert(0,'/tests')
from physics import *

start=time.monotonic()
root=Path(sys.argv[1])
work=root/'build'
source=Path('/workspace')
tests=Path('/tests')
cases=[]
peak=0
uid=65534

def record(family,name,ok,**kw):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**kw))

def limits_child():
    for kind,mib in [(resource.RLIMIT_AS,2600),(resource.RLIMIT_FSIZE,64),(resource.RLIMIT_CORE,0)]:
        resource.setrlimit(kind,(mib<<20,)*2)
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)

def monitor():
    global peak
    check(time.monotonic()-start<561,'deadline')
    total=0
    for folder in Path('/proc').glob('[0-9]*'):
        try:
            if folder.stat().st_uid==uid:
                total+=int((folder/'statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
        except (FileNotFoundError,ProcessLookupError):
            continue
    peak=max(peak,total)
    check(peak<3<<30,'RSS')

@contextmanager
def child(cmd,build=False):
    env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',
             MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1')
    proc=subprocess.Popen(cmd,cwd=work,env=env,stdin=subprocess.PIPE,
                          stdout=subprocess.DEVNULL if build else subprocess.PIPE,
                          stderr=subprocess.DEVNULL,preexec_fn=limits_child,start_new_session=True)
    def request(data):
        proc.stdin.write(json.dumps(data,allow_nan=False).encode()+b'\n')
        proc.stdin.flush()
        buf=bytearray()
        while True:
            monitor()
            if select.select([proc.stdout],[],[],.025)[0]:
                chunk=os.read(proc.stdout.fileno(),100001)
                check(len(chunk)>0,'missing response')
                buf.extend(chunk)
                check(len(buf)<=100000,'response length')
                if b'\n' in buf:
                    return json.loads(buf)
    try:
        yield request
        proc.stdin.close()
        while proc.poll() is None:
            monitor()
            time.sleep(.025)
        check(proc.returncode==0,'child exit')
        if not build:
            check(not os.read(proc.stdout.fileno(),1),'extra output')
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()

def build():
    work.mkdir(mode=0o755)
    fixed={path:digest for digest,path in (line.split() for line in (tests/'manifest').read_text().splitlines())}
    for name in [*fixed,'fit.py','src/NewtonSolver/NewtonSolver.cpp']:
        src=source/name
        check(all(not p.is_symlink() for p in [src,*src.parents]),'link')
        check(src.is_file() and src.stat().st_size<=1048576,'file')
        data=src.read_bytes()
        if name in fixed:
            check(hashlib.sha256(data).hexdigest()==fixed[name],'source integrity')
        dst=work/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(data)
        dst.chmod(0o444)
    work.chmod(0o1777)
    with child(['/bin/sh','build.sh'],True):
        pass
    work.chmod(0o755)
    lib=work/'libwall.so'
    check(stat.S_ISREG(lib.lstat().st_mode),'library')
    os.chown(lib,0,0)
    lib.chmod(0o444)
    check({p.name for p in work.iterdir()}=={'src','fit.py','bridge.cpp','wall.py','build.sh','libwall.so'},'build outputs')

fit="""import fit,json,numbers
v=list(fit.identify(json.loads(input())))
assert all(isinstance(x,numbers.Real) and not isinstance(x,bool) for x in v)
print(json.dumps(list(map(float,v)),allow_nan=False),flush=True)"""
bridge="""import wall,json,sys
for line in sys.stdin:
    print(json.dumps(wall.sweep(*json.loads(line)).tolist(),allow_nan=False),flush=True)"""

def evaluate(c,y,d):
    with child([sys.executable,'-s','-c',fit]) as ask:
        m=ask(c)
    check(isinstance(m,list) and len(m) in (8,11) and all(type(v) in (float,int) for v in m),'vector')
    if len(m)==8:
        m.extend([.012,.012,1.2])
    lo=[140,6,.8,3,.025,.30,.0013,0,.003,.003,.65]
    hi=[280,22,3,7.5,.15,.52,.005,1,.028,.028,1.7]
    check(m[7] in (0,1) and all(l<=v<=h for l,v,h in zip(lo,m,hi)),'domain')
    geom={k:c[k] for k in ('a0','b0','n')}
    with child([sys.executable,'-s','-c',bridge]) as ask:
        x=history(c,m,c['protocol'],lambda c,w,p:ask([geom,w.tolist(),p]))
    scores=errors(x,list(map(np.asarray,y)))/np.maximum(d,1e-12)
    check(np.isfinite(scores),'score')
    return scores

def evaluate_one(fixture):
    try:
        return evaluate(*fixture),None,peak
    except Exception as e:
        monitor()
        return np.full(6,np.nan),str(e)[:120],peak

def main():
    global peak
    build()
    record('integration','clean build',True)
    fixtures=json.loads((tests/'fixtures.json').read_text())
    groups=[c['regime'] for c,_,_ in fixtures]
    scores=[]
    # Each monitor samples the entire unprivileged workload. The workers
    # inherit the same deadline and read-only build. Keep fixture order.
    with multiprocessing.get_context('fork').Pool(2) as pool:
        for i,(row,error,rss) in enumerate(pool.imap(evaluate_one,fixtures)):
            peak=max(peak,rss)
            if error is None:
                record(groups[i],str(i),True,scores=row.tolist())
            else:
                record(groups[i],str(i),False,error=error)
            scores.append(row)
    for i,(group,bounds) in enumerate(limits.items()):
        values=np.mean(scores,axis=0) if not i else np.max(np.asarray(scores)[np.array(groups)==group],axis=0)
        for axis,v,b in zip(axes,values,bounds):
            record(axis,group,v<=b,value=float(v) if np.isfinite(v) else None,limit=b)
    monitor()
    record('resources','aggregate RSS and time',True)

try:
    np.seterr(over='raise',invalid='raise',divide='raise')
    main()
except Exception as e:
    traceback.print_exc()
    record('integration','verification',False,error=str(e)[:120])
def counts(rows):
    p=sum(r['pass'] for r in rows)
    return {'total':len(rows),'pass':p,'fail':len(rows)-p}
families={k:counts([r for r in cases if r['family']==k]) for k in sorted(set(r['family'] for r in cases))}
result=dict(counts=counts(cases),families=families,cases=cases,peak_bytes=peak,seconds=time.monotonic()-start)
Path('results.json').write_text(json.dumps(result,allow_nan=False,indent=2))
if len(cases)==48 and counts(cases)['fail']==0:
    Path('reward.txt').write_text('1.0\n')
