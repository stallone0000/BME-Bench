import sys, os, io, shutil, subprocess, signal, json, threading, hashlib
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
logs = Path('/logs/verifier')
cases = []
names = ['attenuation','edge','change','drift','stripe','projection']
individual = [.0027,.0029,.0011,.00083,.036,.0119]
pooled = [.0022,.0023,.00082,.00061,.0185,.010]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def record(family, name, ok, **info):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**info))


def prepare():
    workspace = Path('/workspace')
    root.chmod(0o711)
    engine = root/'engine'
    engine.mkdir(mode=0o755)
    for line in Path('/tests/fixed.sha256').read_text().splitlines():
        digest, name = line.split()
        src = workspace/name
        require(src.is_file() and not src.is_symlink(),name)
        raw = src.read_bytes()
        require(hashlib.sha256(raw).hexdigest()==digest,name)
        (root/name).write_bytes(raw)
    for name in ['worker.py','geometry.py','leapCT.py','detector.py']:
        src = (workspace if name in ('detector.py','leapCT.py') else root)/name
        require(src.is_file() and not src.is_symlink(),name)
        shutil.copyfile(src,engine/name)
        (engine/name).chmod(0o644)
    sys.path[:0] = ['/tests',str(root)]
    return engine


def receive(shape):
    size = int(np.prod(shape))*8
    buf = proc.stdout.read(size)
    require(len(buf)==size,'short worker reply')
    a = np.frombuffer(buf,dtype='<f8').reshape(shape)
    require(np.isfinite(a).all(),'nonfinite')
    return a


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def evaluate(i, sampler):
    import scans
    data,X,D,C,clean = scans.scan(i)
    fam,n,v,b,*_ = scans.plans[i]
    tag = str(i+1)
    buf = io.BytesIO()
    np.savez(buf,**{k:w for k,w in data.items() if k not in ('rays','mask')})
    payload = buf.getvalue()
    send = proc.stdin.write
    send(len(payload).to_bytes(8,'little')+payload)
    mask = data['mask']
    lock = ~data['valid'].any(2)
    rng = np.random.default_rng(155101+i)
    x = np.zeros_like(X)
    for stage in range(4):
        send(x.tobytes())
        proc.stdin.flush()
        z,d,c,t,g = map(receive,[X.shape,D.shape,C.shape,(),()])
        ok = ((z>=0).all() and (z<=2.5).all() and not z[:,~mask].any()
              and (abs(d)<=.4).all() and (abs(c)<=1.5).all()
              and np.array_equal(d[lock],data['encoder'][lock])
              and t in (0,1) and 0<=g<=1.5)
        key = tag+'/'+str(stage)
        record(fam,key+'/physics',ok)
        require(ok,'invalid physical state')
        for label,shape,expected in [
                ('A',X.shape,lambda f:scans.forward(data['rays'],f,d,b)),
                ('AT',clean.shape,lambda f:scans.adjoint(data['rays'],f,d,n))]:
            probe = rng.standard_normal(shape)
            send(probe.tobytes())
            proc.stdin.flush()
            ref = expected(probe)
            err = float(np.max(abs(receive(ref.shape)-ref)))
            record(fam,key+'/'+label,err<=1e-7,error=err)
        x = sampler.advance(z.copy(),mask,stage,int(t),float(g))
    e = x-X
    values = [rms(e[:,mask]),rms(np.concatenate([np.diff(e,axis=j).ravel()
              for j in (1,2)])),rms((e[1]-e[0])[mask]),rms(d-D),rms(c-C),
              rms(scans.forward(data['rays'],x,d,b)+c-clean)]
    for name,val,limit in zip(names,values,individual):
        record(fam,tag+'/'+name,val<=limit,value=val,limit=limit)
    return values


peak = 0
def monitor():
    global peak
    stats = Path('/sys/fs/cgroup/memory.stat')
    while not stop.is_set():
        if stats.exists():
            fields = dict(line.split() for line in stats.read_text().splitlines())
            used = int(fields['anon'])+int(fields['shmem'])
        else:
            used = sum(int(p.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                       for p in Path('/proc').glob('[0-9]*/statm') if p.exists())
        peak = max(peak,used)
        if peak > 3*1024**3:
            os.killpg(proc.pid,signal.SIGKILL)
            return
        stop.wait(.05)


def interrupt(*args):
    raise TimeoutError('deadline')


proc = None
stop = threading.Event()
signal.signal(signal.SIGTERM,interrupt)
signal.signal(signal.SIGALRM,interrupt)
signal.alarm(575)
try:
    engine = prepare()
    from sampler import Sampler
    sampler = Sampler()
    proc = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=engine,
        user=65534,group=65534,extra_groups=[],start_new_session=True,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,
        env=dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',
                 OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1'))
    watcher = threading.Thread(target=monitor,daemon=True)
    watcher.start()
    scores = [evaluate(i,sampler) for i in range(12)]
    proc.stdin.close()
    require(proc.stdout.read(1)==b'' and proc.wait()==0,'bad worker exit')
    for name,val,limit in zip(names,np.mean(scores,0),pooled):
        record('pooled',name,val<=limit,value=float(val),limit=limit)
    record('execution','completed',True)
except Exception as exc:
    record('execution','completed',False,error=str(exc)[:160])
finally:
    signal.alarm(0)
    stop.set()
    if proc:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
    record('execution','memory',0<peak<=3*1024**3,peak_bytes=peak)


def counts(rows):
    p = sum(c['pass'] for c in rows)
    return {'total':len(rows),'pass':p,'fail':len(rows)-p}


families = {f:counts([c for c in cases if c['family']==f])
            for f in sorted(set(c['family'] for c in cases))}
result = dict(counts=counts(cases),families=families,cases=cases)
(logs/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if not result['counts']['fail']:
    (logs/'reward.txt').write_text('1.0\n')
