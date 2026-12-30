import os,sys,time,signal,pickle,subprocess,threading,types
from pathlib import Path
sys.path.insert(0,'/tests')
from fallback import rows,save
import numpy as np
from fields import generate
from metrics import limits,evaluate

root = Path(sys.argv[1])
source = root/'src'
source.mkdir(mode=0o755)
peak = 0
active = set()


def monitor():
    global peak
    while True:
        rss = 0
        for p in Path('/proc').glob('[0-9]*/statm'):
            try:
                rss += int(p.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError,IndexError):
                continue
        peak = max(peak,rss)
        if peak>3*1024**3:
            for pid in active.copy():
                try: os.killpg(pid,signal.SIGKILL)
                except ProcessLookupError: pass
            os._exit(1)
        time.sleep(.1)


def snapshot():
    work = Path('/workspace')
    for p in work.rglob('*.py'):
        if p.is_symlink() or not p.is_file(): continue
        dest = source/p.relative_to(work)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes())
        dest.chmod(0o644)
    if (source/'engine/__init__.py').read_bytes(): raise ValueError('initializer')
    framework = {}
    for mod in ['optimization','factors']:
        prefix = Path(mod+'.prefix').read_bytes()
        if not (source/'engine'/(mod+'.py')).read_bytes().startswith(prefix):
            raise ValueError('framework '+mod)
        fixed = types.ModuleType(mod)
        exec(prefix,fixed.__dict__)
        framework[mod] = fixed
    return framework['factors'].split,framework['optimization'].Optimization


class Worker:
    def __init__(self,stage,uid):
        reader,writer = os.pipe()
        self.stream = os.fdopen(reader,'rb')
        self.proc = subprocess.Popen([sys.executable,'-I','-B','-c',Path('worker.py').read_text(),
                                     str(source),stage,str(writer)],cwd=source,pass_fds=(writer,),
                                     stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,
                                     user=uid,group=uid,extra_groups=[],start_new_session=True)
        active.add(self.proc.pid)
        os.close(writer)

    def request(self,payload,shapes):
        pickle.dump(payload,self.proc.stdin,protocol=5)
        self.proc.stdin.flush()
        arrays = []
        for shape in shapes:
            buf = self.stream.read(8*int(np.prod(shape)))
            a = np.frombuffer(buf,dtype='<f8').reshape(shape).copy()
            if not np.isfinite(a).all(): raise ValueError('finite')
            arrays.append(a)
        return arrays

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait(timeout=15): raise RuntimeError('worker exit')
        active.remove(self.proc.pid)


def main():
    split,Optimization = snapshot()
    signal.signal(signal.SIGTERM,lambda *_: sys.exit(1))
    threading.Thread(target=monitor,daemon=True).start()
    fit = Worker('fit',61021)
    plan = Worker('plan',61022)
    for i,row in enumerate(rows):
        c,A = generate(i)
        S,H,W = split(A,c['threshold_perc'],c['rank'])
        data,H,W = fit.request((c,S,H,W,A-S.toarray()-H@W),[S.data.shape,H.shape,W.shape])
        if data.min()<0 or any(np.abs(v).max()>10000 for v in (data,H,W)):
            raise ValueError('factor bounds')
        S.data = data
        x, = plan.request((c,S,H,W,None),[(A.shape[1],)])
        if x.min()<0 or x.max()>c['cap']:
            row.update(metrics={},errors=['fluence'])
            print(i,row['errors'],flush=True)
            continue
        # Exercise the immutable lifted dose expression independently of plan().
        model = Optimization(c)
        model.create_problem(S,H,W,[1.]*6)
        model.vars['x'].value = x
        model.vars['Wx'].value = W@x
        if not np.isfinite(model.dose.value).all():
            raise ValueError('lifted dose')
        met,errors = evaluate(c,A,S,H,W,x,model.dose.value)
        errors.extend(k for k,value in met.items() if value>limits[k][1])
        row.update(metrics=met,errors=errors)
        print(i,met,errors,flush=True)
    fit.close()
    plan.close()
    summary = {}
    for k,(bound,worst) in limits.items():
        # Never pool a partial bank of measurements.
        if any(k not in row['metrics'] for row in rows):
            continue
        values = [row['metrics'][k] for row in rows]
        summary[k] = [float(np.mean(values)),max(values)]
        if summary[k][0]>bound:
            for row in rows: row['errors'].append('pooled_'+k)
    for row in rows: row['pass'] = not row['errors']
    save(rows,dict(complete=True,metrics=summary,peak_rss_bytes=peak))


try:
    main()
except Exception as exc:
    print(type(exc).__name__,str(exc)[:140])
    save(rows,dict(failure=type(exc).__name__,detail=str(exc)[:140]))
finally:
    for pid in active.copy():
        try: os.killpg(pid,signal.SIGKILL)
        except ProcessLookupError: pass
