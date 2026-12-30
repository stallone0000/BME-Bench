import ast, hashlib, io, json, os, shutil, signal, struct, subprocess, sys, threading, traceback
from pathlib import Path
import numpy as np
from phantom import generate, DESIGNS

root = Path('/workspace')
logs = Path('/logs/verifier')
cases = []
families = {}
axes = ['pulse','increment','contrast','response','rate','change']
local = np.array([0.093, 0.155, 0.165, 0.104, 0.62, 0.63])
global_max = np.array([0.068, 0.113, 0.108, 0.031, 0.37, 0.41])
def record(group,name,ok,**details):
    cases.append(dict(family=group,name=name,**{'pass':bool(ok)},**details))
    families[group] = families.get(group,True) and bool(ok)

def skeleton(path,method):
    tree = ast.parse(path.read_bytes())
    scope = tree if method=='restore' else next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Reader')
    fn, = [n for n in scope.body if isinstance(n,ast.FunctionDef) and n.name==method]
    fn.body = []
    return ast.dump(tree)

def integrity():
    for name,method in [('loader.py','restore'),('reader.py','rate')]:
        assert skeleton(root/name,method)==skeleton(Path(name),method),name
    assert (root/'scan.py').read_bytes()==Path('scan.py').read_bytes()
    shutil.copyfile(root/'calibration.bin','calibration.bin')
    assert hashlib.sha256(Path('calibration.bin').read_bytes()).hexdigest()=='9d5f0c9946f411b1027d7b4ef3e5161258f82033e9432c67a287c2d9ca501ef5'
    record('integration','source and calibration',True)

def errors(p,q,r,g,h,target):
    def rel(a,b):
        return np.linalg.norm(a-b)/np.linalg.norm(b)
    def center(a):
        return a-a.mean(1,keepdims=True)
    u,v = h-h.mean(),target-target.mean()
    return np.array([rel(p,q),rel(np.diff(p,axis=0),np.diff(q,axis=0)),
        rel(center(p),center(q)),1-u@v/max(1e-15,np.linalg.norm(u)*np.linalg.norm(v)),
        abs(r-g).mean(),abs((r[15:]-r[:-15])-(g[15:]-g[:-15])).mean()])

def grade(name,data,limits):
    for axis,value,limit in zip(axes,np.mean(data,axis=0),limits):
        record(name,axis,np.isfinite(value) and value<=limit,value=float(value),limit=float(limit))

peak = 0
def monitor(proc):
    global peak
    while proc.poll() is None:
        total = 0
        pending = [os.getpid(),proc.pid]
        seen = set()
        while pending:
            pid = pending.pop()
            if pid in seen:
                continue
            seen.add(pid)
            base = Path('/proc')/str(pid)
            try:
                for children in base.glob('task/*/children'):
                    pending.extend(map(int,children.read_text().split()))
                status = (base/'status').read_text()
            except (ProcessLookupError,FileNotFoundError):
                continue
            # Use RSS conservatively when the worker runs under another uid.
            total += sum(int(line.split()[1]) for line in status.splitlines()
                         if line.startswith('VmRSS:'))
        peak = max(peak,total)
        if peak>=3*1024**2:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            return
        if stop.wait(.1):
            return

stop = threading.Event()
def abort_monitor(args):
    global peak
    peak = 3*1024**2
    threading.__excepthook__(args)
threading.excepthook = abort_monitor
def run():
    integrity()
    import reader
    net = reader.calibrated()
    proc = subprocess.Popen([sys.executable,'-IB','-c',Path('worker.py').read_text()],
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=root,start_new_session=True,
        user=65534,group=65534,extra_groups=[],env=dict(PATH=os.environ['PATH'],HOME='/tmp',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    watcher = threading.Thread(target=monitor,args=(proc,),daemon=True)
    watcher.start()
    def evaluate(sample):
        buf = io.BytesIO()
        np.savez(buf,**sample)
        proc.stdin.write(struct.pack('<I',buf.tell())+buf.getvalue())
        proc.stdin.flush()
        p = np.frombuffer(proc.stdout.read(5120),'<f8').reshape(160,4)
        assert np.isfinite(p).all() and abs(p).max()<=3 and p.std(0).min()>=1e-6,'invalid pulse'
        h = reader.response_of(net,sample,p)
        assert h.shape==(160,) and np.isfinite(h).all()
        proc.stdin.write(h.tobytes())
        proc.stdin.flush()
        r = np.frombuffer(proc.stdout.read(960),'<f8')
        assert r.shape==(120,) and np.isfinite(r).all() and 40<=r.min()<=r.max()<=200,'invalid rate'
        return p,h,r
    try:
        all_scores = []
        for j,(label,*_) in enumerate(DESIGNS):
            scores = []
            for i in range(3):
                sample,q,g = generate(j,i)
                p,h,r = evaluate(sample)
                if j==i==0:
                    first = p,r
                e = errors(p,q,r,g,h,reader.response_of(net,sample,q))
                assert np.isfinite(e).all()
                record(label,'clip'+str(i),True,errors=e.tolist())
                scores.append(e)
            grade(label,scores,local)
            all_scores.extend(scores)
        grade('pooled',all_scores,global_max)
        p,_,r = evaluate(generate(0,0)[0])
        record('integration','replay',np.array_equal(p,first[0]) and np.array_equal(r,first[1]))
        proc.stdin.close()
        assert proc.wait(timeout=10)==0 and not proc.stdout.read(1)
    finally:
        stop.set()
        watcher.join()
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        record('resources','combined KiB',0<peak<3*1024**2,peak=peak)

try:
    run()
except Exception as exc:
    traceback.print_exc()
    record('execution',type(exc).__name__,False,detail=str(exc)[:180])
passed = sum(c['pass'] for c in cases)
(logs/'results.json').write_text(json.dumps(dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
    families=families,cases=cases),allow_nan=False,indent=2))
if passed==len(cases):
    (logs/'reward.txt').write_text('1.0\n')
