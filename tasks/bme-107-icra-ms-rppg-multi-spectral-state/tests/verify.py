import ast, hashlib, json, os, signal, subprocess, sys, time, threading
from pathlib import Path
import numpy as np
from bench import REGIMES, clip

root = Path('/workspace')
stock = Path('/tests/stock')
logs = Path('/logs/verifier')
names = ['pulse','increment','contrast','response','rate','change']
pool = np.array([.00225,.0034,.00415,.000033,.016,.023])
local = np.array([.00275,.0046,.0055,.000098,.0215,.0325])
keys = [(k,j) for k in REGIMES for j in range(3)]
cases = {key:dict(regime=key[0],clip=key[1],passed=False) for key in keys}
families = {}
peak = 0
failure = None
start = time.monotonic()

def syntax(path, name):
    tree = ast.parse(path.read_bytes())
    container = tree if name=='restore' else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Reader')
    node, = [n for n in container.body if isinstance(n,ast.FunctionDef) and n.name==name]
    node.body = []
    return ast.dump(tree)

def validate():
    for f,n in [('loader.py','restore'),('reader.py','rate')]:
        assert syntax(root/f,n)==syntax(stock/f,n), f
    assert (root/'scan.py').read_bytes()==(stock/'scan.py').read_bytes(), 'scan'
    assert hashlib.sha256((root/'calibration.bin').read_bytes()).hexdigest()=='9d5f0c9946f411b1027d7b4ef3e5161258f82033e9432c67a287c2d9ca501ef5','calibration'

def metrics(p,q,h,g,r,target):
    def e(a,b): return np.linalg.norm(a-b)/np.linalg.norm(b)
    def c(a): return a-a.mean(1,keepdims=True)
    def d(a): return a[15:]-a[:-15]
    u,v = h-h.mean(),g-g.mean()
    return np.array([e(p,q),e(np.diff(p,axis=0),np.diff(q,axis=0)),e(c(p),c(q)),
                     1-u@v/max(1e-15,np.linalg.norm(u)*np.linalg.norm(v)),
                     np.abs(r-target).mean(),np.abs(d(r)-d(target)).mean()])

def monitor(proc,done):
    global peak
    while not done.wait(.1):
        used = 0
        for path in Path('/proc').glob('[0-9]*/stat'):
            try:
                if int(path.read_text().rsplit(')',1)[1].split()[2])==proc.pid:
                    used += int((path.parent/'smaps_rollup').read_text().split('Pss:')[1].split()[0])
            except (OSError,IndexError): continue
        peak = max(peak,used)
        if peak>=3*1024**2:
            os.killpg(proc.pid,signal.SIGKILL)
            return

def run():
    validate()
    sys.path.insert(0,str(stock))
    import reader, torch
    reader.__file__ = str(root/'reader.py')
    torch.set_num_threads(1)
    net = reader.calibrated()
    path = sys.argv[1]+'/sample.npz'
    proc = subprocess.Popen([sys.executable,'-IB','/tests/worker.py',path],stdin=-1,stdout=-1,
                            cwd=root,start_new_session=True)
    done = threading.Event()
    threading.Thread(target=monitor,args=(proc,done),daemon=True).start()
    def alarm(*_): raise TimeoutError('suite deadline')
    signal.signal(signal.SIGALRM,alarm)
    signal.alarm(570)
    try:
        first = None
        for key in keys+[keys[0]]:
            sample,q,target = clip(*key)
            np.savez(path,**sample)
            proc.stdin.write(b'go\n')
            proc.stdin.flush()
            buf = proc.stdout.read(920*8)
            if len(buf)!=920*8: raise RuntimeError(f'worker stopped on {key}')
            if first is None: first=buf
            elif key==keys[0]:
                assert first==buf,'nonrepeatable'
                break
            out = np.frombuffer(buf,dtype='<f8')
            p,h,r = out[:640].reshape(160,4),out[640:800],out[800:]
            assert np.isfinite(out).all() and (abs(p)<=3).all() and (p.std(0)>=1e-6).all()
            assert r.min()>=40 and r.max()<=200
            hp = reader.response_of(net,sample,p)
            assert np.array_equal(h,hp),'reader mismatch'
            errors = metrics(p,q,hp,reader.response_of(net,sample,q),r,target)
            assert np.isfinite(errors).all()
            cases[key].update(passed=True,errors=errors.tolist())
        proc.stdin.close()
        assert proc.wait(timeout=15)==0 and not proc.stdout.read(1)
        validate()
        assert peak<3*1024**2
    finally:
        signal.alarm(0)
        done.set()
        try: os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError: pass

try:
    run()
except BaseException as exc:
    failure = type(exc).__name__+' '+str(exc)[:250]
    print(failure)
for k in [*REGIMES,'pooled']:
    subset = [v for v in cases.values() if k=='pooled' or v['regime']==k]
    limits = pool if k=='pooled' else local
    valid = all(v['passed'] for v in subset)
    values = np.mean([v['errors'] for v in subset],0) if valid else [None]*6
    families[k] = dict(zip(names,[dict(value=x,limit=y,passed=bool(valid and x<=y)) for x,y in zip(values,limits)]))
checks = [v['passed'] for v in cases.values()]+[x['passed'] for f in families.values() for x in f.values()]+[failure is None]
report = dict(counts={'total':len(checks),'pass':sum(checks),'fail':checks.count(False)},cases=list(cases.values()),
              families=families,failure=failure,peak_worker_kib=peak,seconds=time.monotonic()-start)
(logs/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if all(checks): (logs/'reward.txt').write_text('1.0\n')
