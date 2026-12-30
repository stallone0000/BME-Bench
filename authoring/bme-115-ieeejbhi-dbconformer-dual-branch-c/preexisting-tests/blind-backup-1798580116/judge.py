import ast, json, sys, hashlib, subprocess, threading, time, os, signal
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/tests')
import numpy as np
import torch
import trusted, bench

torch.set_num_threads(1)
torch.manual_seed(71)
log = Path('/logs/verifier')
cases = []
peak = 0
workers = {}
def watchdog():
    global peak
    while True:
        rss = 0
        for pid in (os.getpid(),os.getppid(),*tuple(workers.values())):
            if pid:
                try:
                    rss += int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                except (OSError,IndexError):
                    pass
        peak = max(peak,rss)
        if peak>3*2**30:
            os.kill(os.getpid(),signal.SIGTERM)
        time.sleep(.05)

def record(family,name,ok,**data):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**data))

def body(path):
    f, = [v for v in ast.parse(Path(path).read_text()).body if isinstance(v,ast.FunctionDef) and v.name=='EA_online']
    if ast.get_docstring(f) is not None:
        f.body.pop(0)
    return list(map(ast.dump,f.body))

def aligned(x,R,j):
    R = (j*R+np.cov(x))/(j+1)
    d,u = np.linalg.eigh(R+np.eye(20))
    return ((u/np.sqrt(d))@u.T)@x,R

@torch.inference_mode()
def replay(z):
    x = torch.tensor(z.copy(order='C'),dtype=torch.float32)[None]
    e,c = net.embedding(x),net.channel_embedding(x)
    p,q = e+net.pos_embedding_temporal,c+net.pos_embedding_spatial
    t,h = net.temporal_transformer(p),net.spatial_transformer(q)
    scores = net.spatial_attn_pool(h)
    a = scores.softmax(1)
    f = torch.cat((t.mean(1),(a*h).sum(1)),1)
    o = net.classifier(f)[1]
    return [v.numpy() for v in (t,a.squeeze(-1),o,x,e,x,c,p,t,q,h,h,scores,f,o)]

def read(worker,shape,dtype):
    size = int(np.prod(shape))*np.dtype(dtype).itemsize
    data = worker.stdout.read(size)
    if len(data)!=size:
        raise ValueError('worker stopped or invalid result')
    arr = np.frombuffer(data,dtype).reshape(shape)
    assert np.isfinite(arr).all()
    return arr

def maximum(x):
    return np.abs(x).max()

def evaluate(s,checks):
    worker = subprocess.Popen([sys.executable,'-IB','/tests/runner.py'],stdin=-1,stdout=-1)
    workers[s] = worker.pid
    R = clean = np.zeros((20,20))
    values = []
    try:
        for j,(packet,X,G) in enumerate(bench.session(s)):
            for v in packet.values():
                worker.stdin.write(v.tobytes())
            worker.stdin.flush()
            x,g,z = [read(worker,X.shape,float) for _ in range(3)]
            m,B = packet['modes'],packet['basis']
            assert maximum(x)<=100 and maximum(x-m@(m.T@x))<=1e-6,'field'
            spec = np.fft.rfft(x)
            spec[:,16:161] = 0
            assert maximum(np.fft.irfft(spec))<=1e-6,'spectrum'
            K = g@np.linalg.pinv(B)
            assert .45<=g.min() and g.max()<=1.60 and maximum(g-K@B)<=1e-6,'gain'
            if packet['pilot'].any():
                assert K[:,0].min()>=.82-1e-6 and K[:,0].max()<=1.23+1e-6,'reset'
            else:
                assert maximum(K[:,0]-last)<=1e-6,'continuity'
            last = K[:,-1]
            expected,R = aligned(x,R,j)
            assert maximum(z-expected)<=1e-6,'alignment'
            ref = replay(z)
            for i,v in enumerate(ref):
                y = read(worker,v.shape,np.float32)
                assert maximum(y-v)<=(1e-7 if i==1 else 2e-5),f'trace {i}'
                if i==1:
                    assert y.min()>=0 and abs(y.sum()-1)<=1e-6
            Z,clean = aligned(X,clean,j)
            H,O = replay(Z)[1:3]
            a,o = ref[1:3]
            M,margin = np.diff(O).item(),np.diff(o).item()
            checks.append((j,abs(M)<3 or M*margin>0,M,margin))
            u = ~packet['valid']
            err = (X-x)**2
            values.append([err.mean()/(X**2).mean(),err[u].mean()/(X[u]**2).mean(),
                           ((g-G)**2).mean(),(.5*abs(a-H).sum(dtype=float))**2])
        assert worker.stdout.read(1)==b'' and worker.wait()==0
        return values
    finally:
        if worker.poll() is None:
            worker.kill()
        worker.wait()
        workers.pop(s,None)

def score(name,values,limits):
    for axis,val,lim in zip(['field','erased','gain','weights'],np.sqrt(np.mean(values,0)),limits):
        record(name,axis,val<=lim,value=val,limit=lim)

def main():
    global net
    hashes = dict(blocks='a40c70b789d7b59042f3539a42a5a7a44285f69447bfc800c2b10084d440ce9a',
                  calibration='2309049ee7f2d11f2d51a6cbac9e897cc2632ef1d9dcef321840c1feb25304e5',
                  alignment='96bd6023477bf432c091b58d6df70148aa20c2c130cad01634480249c310380e',
                  decoder='b6b7da009a6bd13320a81fbdfa7217cc8563124e709a74b1b86a269ec20f4aa2')
    for key,h in hashes.items():
        path = Path(key+('.bin' if key=='calibration' else '.py'))
        record('source',key,(hashlib.sha256(path.read_bytes()).hexdigest()==h)==(key in ('blocks','calibration')))
    record('source','EA_online',body('alignment.py')==body('/tests/starter.txt'))
    if not all(c['pass'] for c in cases):
        return
    net = trusted.Backbone().load_calibration('calibration.bin')
    pooled = []
    # A worker owns exactly one subject. Only the parent orders and scores
    # the replies. Limit each batch to the two allocated CPU slots.
    with ThreadPoolExecutor(max_workers=2) as pool:
        for first in range(0,len(bench.names),2):
            batch = range(first,min(first+2,len(bench.names)))
            checks = {s: [] for s in batch}
            jobs = {s: pool.submit(evaluate,s,checks[s]) for s in batch}
            for s in batch:
                name = bench.names[s]
                error = None
                try:
                    values = jobs[s].result()
                except Exception as e:
                    error = repr(e)
                for j,ok,M,margin in checks[s]:
                    record(name,f'window {j}',ok,M=M,m=margin)
                if error is not None:
                    record(name,'integration',False,error=error)
                    return
                pooled.extend(values)
                if name == 'banks':
                    limits = [0.0515, 0.102, 0.0105, 0.0000275]
                elif name in ('transients', 'dense'):
                    limits = [0.039, 0.070, 0.0105, 0.0000235]
                elif s < 8:
                    limits = [0.0371, 0.0685, 0.0105, 0.0000235]
                elif s < 11:
                    limits = [0.040, 0.074, 0.0102, 0.000024]
                else:
                    limits = [0.072, 0.136, 0.0091, 0.000037]
                score(name,values,limits)
    score('pooled',pooled,[0.0381, 0.0655, 0.0068, 0.0000188])

threading.Thread(target=watchdog,daemon=True).start()
try:
    main()
except Exception as e:
    record('execution','error',False,error=repr(e))
families = {}
for c in cases:
    families[c['family']] = families.get(c['family'],True) and c['pass']
p = sum(c['pass'] for c in cases)
n = len(cases)
(log/'results.json').write_text(json.dumps(dict(counts={'total':n,'pass':p,'fail':n-p},families=families,cases=cases,peak_bytes=peak),allow_nan=False,indent=2))
if p==n==129:
    (log/'reward.txt').write_text('1.0\n')
