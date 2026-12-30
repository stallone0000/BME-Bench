import sys, os, signal, time, json, threading, subprocess, hashlib, pickle, stat
from pathlib import Path
import numpy as np
sys.path.insert(0,'/tests')
from views import names, patient, metrics, limits, errors, STEPS

root = Path(sys.argv[1])
logs = Path('/logs/verifier')
fixed = {'engine.py':'8fdbcb58ff65e8b1bc41deee9f9cc00bd6d448196abd60f735bbbaf897a77aa8',
         'models/operators.py':'ca9d2f14c2cfa4a15fa5394a29f3288cf962a7e112813489df6c82c7bad33574',
         'models/__init__.py':hashlib.sha256(b'').hexdigest()}
def stage():
    src = Path('/workspace')
    if (src/'models').is_symlink():
        raise ValueError('models directory')
    (root/'models').mkdir()
    for rel in [*fixed,'models/matching.py','models/deform.py']:
        if not stat.S_ISREG((src/rel).lstat().st_mode):
            raise ValueError('requires regular source')
    for p in [src/'engine.py',*(src/'models').glob('*.py')]:
        if not stat.S_ISREG(p.lstat().st_mode):
            continue
        rel = str(p.relative_to(src))
        data = p.read_bytes()
        if rel in fixed and hashlib.sha256(data).hexdigest()!=fixed[rel]:
            raise ValueError('changed '+rel)
        (root/rel).write_bytes(data)
    (root/'worker.py').write_bytes(Path('/tests/worker.py').read_bytes())
    tmp = root/'tmp'
    tmp.mkdir()
    os.chown(tmp,65534,65534)
    sys.path.insert(0,str(root))

cases = []
def add(family,name,**details):
    cases.append(dict(family=family,name=name,**{'pass':False},**details))
    return cases[-1]

source = add('execution','fixed source')
frames = [add(name,f'{j}.{e}') for name in names for j in range(3) for e in range(STEPS)]
batch = add('execution','batch and memory')
axes = [(add(name,metric,limit=limits[k,col]),rows,k) for col,groups in enumerate([
    [('pooled',slice(None))],[(name,slice(3*STEPS*g,3*STEPS*(g+1))) for g,name in enumerate(names)],
    [(names[h//3]+'/'+str(h%3),slice(h*STEPS,(h+1)*STEPS)) for h in range(18)]])
    for name,rows in groups for k,metric in enumerate(metrics)]
stats = {'peak_bytes':0}
def memory():
    fields = dict(row.split() for row in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
    used = sum(int(fields[key]) for key in ('anon','shmem','kernel'))
    stats['peak_bytes'] = max(stats['peak_bytes'],used)
    if used>3*2**30:
        raise MemoryError('3 GiB limit')

def run():
    stage()
    import engine
    source['pass'] = True
    env = dict(PATH='/usr/bin:/bin',HOME=str(root/'tmp'),TMPDIR=str(root/'tmp'),
               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',NUMBA_NUM_THREADS='1')
    stop = threading.Event()
    start = time.monotonic()
    proc = subprocess.Popen(['/usr/bin/python3','-IB','worker.py'],cwd=root,env=env,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,user=65534,group=65534,extra_groups=[],
        start_new_session=True,stderr=subprocess.DEVNULL)
    def kill():
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
    def watch():
        try:
            while not stop.is_set():
                memory()
                if time.monotonic()-start>480:
                    raise TimeoutError('480 s')
                stop.wait(.04)
        except Exception as exc:
            stats['limit_error'] = str(exc)
            kill()
    monitor = threading.Thread(target=watch,daemon=True)
    monitor.start()
    values = []
    try:
        for g in range(6):
            for j in range(3):
                state = engine.Sequence()
                prev = 0
                previous = None
                for raw,truth in patient(g,j):
                    case = frames[len(values)]
                    pickle.dump(raw,proc.stdin,protocol=5)
                    proc.stdin.flush()
                    buf = proc.stdout.read(1630*8)
                    if len(buf)!=1630*8:
                        raise ValueError('worker exited or short output')
                    packed = np.frombuffer(buf,dtype='<f8').copy()
                    if not np.isfinite(packed).all():
                        raise ValueError('nonfinite')
                    frame = state.frame(raw)
                    init,result = engine.replay(frame,packed)
                    c = packed[-22:]+.65*state.memory
                    X = (raw['V']+raw['bulk']@c[:6])+raw['gate'][:,None]*(raw['local']@c[6:])
                    if previous is None:
                        previous = raw['V']
                    vals,prev = errors(raw,truth,init,result,X,prev,previous)
                    previous = X
                    if not np.isfinite(vals).all():
                        raise ValueError('metric')
                    state.commit(raw,packed)
                    values.append(vals)
                    case.update(scores=vals,**{'pass':True})
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait()!=0:
            raise ValueError('worker termination')
        memory()
        if 'limit_error' not in stats and time.monotonic()-start<=480:
            batch['pass'] = True
    finally:
        stop.set()
        monitor.join()
        kill()
        proc.wait()
        stats['worker_sec'] = time.monotonic()-start
    scores = np.asarray(values)
    for case,rows,k in axes:
        score = float(scores[rows,k].mean())
        case.update(value=score,**{'pass':bool(score<=case['limit'])})

def counts(items):
    p = sum(c['pass'] for c in items)
    return {'total':len(items),'pass':p,'fail':len(items)-p}

try:
    run()
except Exception as exc:
    stats['error'] = type(exc).__name__+' '+str(exc)[:160]
families = {f:counts([c for c in cases if c['family']==f]) for f in sorted({c['family'] for c in cases})}
report = dict(counts=counts(cases),families=families,cases=cases,**stats)
(logs/'results.json').write_text(json.dumps(report,allow_nan=False)+'\n')
print(report['counts'],stats,flush=True)
if not report['counts']['fail']:
    (logs/'reward.txt').write_text('1.0\n')
