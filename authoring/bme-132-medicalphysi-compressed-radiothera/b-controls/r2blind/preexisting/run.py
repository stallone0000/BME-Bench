import os,sys,json,pickle,socket,subprocess,time,signal,threading,traceback
from pathlib import Path
tests=Path(__file__).parent
sys.path.insert(0,str(tests))
import numpy as np
from courses import course,REGIMES
from score import assess,names,limits

tmp=Path(sys.argv[1])
workers=[]
peak=0
def monitor():
    global peak
    while True:
        rss=0
        for stat in Path('/proc').glob('[0-9]*/statm'):
            try: rss+=int(stat.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError,ValueError): pass
        peak=max(peak,rss)
        if peak>3*1024**3:
            os.kill(os.getpid(),signal.SIGTERM)
            return
        time.sleep(.1)

def launch(role,uid):
    parent,child=socket.socketpair()
    p=subprocess.Popen([sys.executable,'-IB',str(tmp/'worker.py'),str(child.fileno()),str(tmp/'src'),role],
        cwd=tmp,user=uid,group=uid,extra_groups=[],pass_fds=(child.fileno(),),
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
        env={**os.environ,'HOME':str(tmp)},start_new_session=True)
    workers.append((parent,p))
    child.close()
    def ask(args,shapes):
        parent.sendall(pickle.dumps((args,shapes),protocol=5))
        ans=[]
        for shape in shapes:
            size=8*int(np.prod(shape))
            data=parent.recv(size,socket.MSG_WAITALL)
            if len(data)!=size: raise ValueError('worker exited or incomplete answer')
            arr=np.frombuffer(data,'<f8').reshape(shape).copy()
            if not np.isfinite(arr).all(): raise ValueError('nonfinite answer')
            ans.append(arr)
        return ans
    return ask

def snapshot():
    src=tmp/'src'
    root=Path('/workspace')
    for f in root.rglob('*.py'):
        if f.is_symlink() or not f.is_file() or any(p.is_symlink() for p in f.parents): continue
        dest=src/f.relative_to(root)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(f.read_bytes())
        dest.chmod(0o644)
    if (src/'engine/__init__.py').read_bytes(): raise ValueError('package modified')
    import types
    framework=types.ModuleType('trusted')
    for name in ('factors','optimization'):
        prefix=(tests/(name+'.prefix')).read_bytes()
        f=src/'engine'/(name+'.py')
        if not f.read_bytes().startswith(prefix): raise ValueError('framework modified')
        exec(prefix,framework.__dict__)
    return framework

def stop(*args):
    for s,p in workers:
        try: os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError: pass
    if args: sys.exit(1)

def main():
    signal.signal(signal.SIGTERM,stop)
    threading.Thread(target=monitor,daemon=True).start()
    cases=[dict(family=r[0],variant=v,passed=False,errors=['incomplete']) for r in REGIMES for v in range(2)]
    def save_fallback():
        families={r[0]:dict(total=2,fail=2,**{"pass":0}) for r in REGIMES}
        Path("results.json").write_text(json.dumps(dict(counts={"total":12,"pass":0,"fail":12},families=families,cases=cases,error="timeout or resource limit")))
    save_fallback()
    error=None
    pooled={}
    try:
        framework=snapshot()
        cal,plan=launch('cal',41001),launch('plan',41002)
        scores=[]
        for idx,row in enumerate(cases):
            vals,bad,physical=assess(*course(*divmod(idx,2)),cal,plan,framework)
            if not all(np.isfinite(x) for x in vals if x is not None): raise ValueError('nonfinite metric')
            scores.append(vals)
            bad.extend(n for n,x,l in zip(names,vals,limits[1]) if x is not None and x>l)
            row.update(physical=physical,metrics={n:x for n,x in zip(names,vals) if x is not None},errors=bad,passed=not bad)
        for s,p in workers: s.shutdown(socket.SHUT_WR)
        end=time.monotonic()+15
        for s,p in workers:
            if p.wait(timeout=max(0,end-time.monotonic())): raise ValueError('worker exit')
        pooled={n:np.mean(xs) for n,xs in zip(names,zip(*scores)) if None not in xs}
        for n,l in zip(names,limits[0]):
            if n in pooled and pooled[n]>l:
                for row in cases:
                    row['errors'].append('pooled '+n)
                    row['passed']=False
    except Exception as exc:
        error=str(exc)
        if "row" in locals(): row.update(passed=False,errors=[error])
        traceback.print_exc()
    finally: stop()
    def counts(rows):
        passed=sum(r['passed'] for r in rows)
        return dict(total=len(rows),**{'pass':passed,'fail':len(rows)-passed})
    if error is not None and all(r['passed'] for r in cases):
        for row in cases: row.update(passed=False,errors=['worker failure'])
    result=dict(counts=counts(cases),families={r[0]:counts(cases[2*i:2*i+2]) for i,r in enumerate(REGIMES)},
                cases=cases,pooled=pooled,error=error,peak_bytes=peak)
    Path('results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    if not result['counts']['fail'] and error is None: Path('reward.txt').write_text('1.0\n')
main()
