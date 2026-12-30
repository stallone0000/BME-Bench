import sys,os,time,json,hashlib,signal,subprocess,select,threading,contextlib,stat
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/tests')
from audit import *
root=Path(sys.argv[1])
deadline=time.monotonic()+562
# Pooled means and a common worst-case ceiling applied within each family.
limit=np.array([[.810,.670,.775,1.285,1.220,1.140],
                [.835,.685,.795,1.320,1.255,1.175]])
scales=np.array(json.loads(Path('/tests/scales.json').read_text()))
require(scales.shape==(16,) and np.isfinite(scales).all() and np.all(scales>0),'scales')
names=['pooled','luminal_capture','outer_capture','rapid_fixation','slow_washout']
axes='geometry flux uptake pressure radial hoop'.split()
records=json.loads(Path('/tests/cases.json').read_text())
peak=0
lock=threading.Lock()

def monitor():
    global peak
    require(time.monotonic()<deadline,'timeout')
    with lock:
        total=0
        for p in Path('/proc').glob('[0-9]*/status'):
            try:
                lines=p.read_text().splitlines()
            except OSError:
                continue
            if any(l.startswith('Uid:') and 61000<=int(l.split()[1])<=61032 for l in lines):
                total+=sum(int(l.split()[1]) for l in lines if l.startswith('VmRSS:'))
        peak=max(total,peak)
        require(peak<3*1024**2,'resident memory')

@contextlib.contextmanager
def child(index,cmd):
    uid=str(61000+index)
    monitor()
    p=subprocess.Popen(['setpriv','--reuid',uid,'--regid',uid,'--clear-groups','--no-new-privs',
        'prlimit','--as=2726297600','--fsize=67108864','--core=0','--',*cmd],
        cwd=root,start_new_session=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    def call(request):
        p.stdin.write(json.dumps(request).encode()+b'\n')
        p.stdin.flush()
        buf=bytearray()
        while True:
            monitor()
            if select.select([p.stdout],[],[],.025)[0]:
                data=os.read(p.stdout.fileno(),100001)
                require(data and len(buf)+len(data)<=100000,'missing or oversized response')
                buf.extend(data)
                if buf.endswith(b'\n'):
                    return json.loads(buf)
    try:
        yield call
        p.stdin.close()
        while p.poll() is None:
            monitor()
            time.sleep(.025)
        require(p.returncode==0 and not os.read(p.stdout.fileno(),1),'child exit')
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid,signal.SIGKILL)
        p.wait()

def build():
    hashes={line.split()[1]:line.split()[0] for line in Path('/tests/public.sha256').read_text().splitlines()}
    for name in [*hashes,'fit.py','src/NewtonSolver/NewtonSolver.cpp']:
        path=Path('/workspace')/name
        st=path.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_size<=1048576 and path.resolve()==path,'submission file')
        data=path.read_bytes()
        require(name not in hashes or hashlib.sha256(data).hexdigest()==hashes[name],'modified source')
        dest=root/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(data)
        dest.chmod(0o444)
    root.chmod(0o1777)
    with child(0,['sh','build.sh']):
        pass
    root.chmod(0o755)
    lib=root/'libwall.so'
    require(stat.S_ISREG(lib.lstat().st_mode),'library')
    os.chown(lib,0,0)
    lib.chmod(0o444)

worker="""import sys,json,numbers,numpy as np
sys.path.insert(0,'.')
if sys.argv[1]=='fit':
    from fit import identify
    x=np.asarray(identify(json.loads(input())),dtype=object)
    if x.shape not in ((8,),(11,)) or not all(isinstance(v,numbers.Real) and not isinstance(v,bool) for v in x):
        raise ValueError()
    print(json.dumps(list(map(float,x)),allow_nan=False),flush=True)
else:
    import wall
    for line in sys.stdin:
        case,m,P=json.loads(line)
        print(json.dumps(wall.sweep(case,m,[P/3,2*P/3,P]).tolist(),allow_nan=False),flush=True)
"""
def trial(i):
    c,target,base=records[i]
    row=dict(name=str(i),family=c['regime'],passed=False)
    try:
        with child(1+i,['python3','-IBc',worker,'fit']) as call:
            vals=call(c)
        require(isinstance(vals,list) and all(type(x) in (float,int) for x in vals),'type')
        m=np.array(vals+([.012,.012,1.2] if len(vals)==8 else []),float)
        require(m.shape==(11,) and m[7] in (0,1) and
                np.all(m>=[140,6,.8,3,.025,.30,.0013,0,.003,.003,.65]) and
                np.all(m<=[280,22,3,7.5,.15,.52,.005,1,.028,.028,1.7]),'domain')
        with child(17+i,['python3','-IBc',worker,'solve']) as call:
            def solve(c,v,P):
                states=np.array(call([dict(n=c['n'],a0=c['a0'],b0=c['b0']),v.tolist(),P]),float)
                require(states.shape==(3,c['n']+5) and np.isfinite(states).all(),'bridge')
                return states[-1]
            data=history(c,m,solve)
        raw=errors(data,list(map(np.array,target)))/np.maximum(base,1e-12)
        score=raw.copy()
        score[[0,1,2,3,5]]/=scales[i]
        row.update(raw=raw.tolist(),scale=scales[i])
        require(np.isfinite(score).all(),'scores')
        row.update(scores=score.tolist(),passed=bool(np.all(score<=limit[1])))
    except Exception as e:
        row['error']=str(e)[:120]
    return row

def main():
    build()
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(trial,range(16)))
    families={}
    for j,name in enumerate(names):
        subset=[r for r in rows if not j or r['family']==name]
        ok=all('scores' in r for r in subset)
        scores=(np.max if j else np.mean)([r['scores'] for r in subset],axis=0) if ok else None
        for k,axis in enumerate(axes):
            families[name+'/'+axis]=dict(value=float(scores[k]) if ok else None,limit=limit[min(j,1),k],
                                        passed=bool(ok and scores[k]<=limit[min(j,1),k]))
    for k in axes:
        rows.append(dict(name=k,family='pooled',**families['pooled/'+k]))
    passed=sum(r['passed'] for r in rows)
    Path('results.json').write_text(json.dumps(dict(counts={'total':len(rows),'pass':passed,'fail':len(rows)-passed},
        peak_kib=peak,families=families,cases=rows),allow_nan=False,indent=2))
    return passed==len(rows)
sys.exit(0 if main() else 1)
