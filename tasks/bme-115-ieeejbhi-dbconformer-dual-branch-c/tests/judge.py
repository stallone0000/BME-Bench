import ast, hashlib, io, json, struct, subprocess, sys, tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from blocks import Backbone
from phantom import session,names,B
from tracegraph import attach,replay

torch.set_num_threads(1)
root = Path('/workspace')
limits = [[.0278,.045,.0083,.0000154]]*8+[[.0255,.045,.0087,.000014]]*3+[[.042,.075,.0087,.0000178],[.02582,.04302,.00666,.00001195]]
limits[4] = [.037,.071,.009,.0000188]
pinv = np.linalg.pinv(B)
def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def body(path):
    fn, = [a for a in ast.parse(path.read_bytes()).body if isinstance(a,ast.FunctionDef) and a.name=='EA_online']
    if ast.get_docstring(fn) is not None:
        fn.body.pop(0)
    return ast.dump(fn)

def align(x,R,j):
    centered = x-x.mean(axis=1,keepdims=True)
    R = (j*R+centered@centered.T/1023)/(j+1)
    d,Q = np.linalg.eigh(R+np.eye(20))
    return R,((Q/d**.5)@Q.T)@x

def sq(x):
    return np.mean(x.astype(float)**2)

def evaluate(i,j,data,packet,X,G,model,trace,state):
    x,g,z = (data[k] for k in 'xgz')
    M = packet['modes']
    check(abs(x).max()<=100 and abs(x-M@(M.T@x)).max()<=1e-6,'spatial/bounds')
    freq = np.fft.rfft(x)
    freq[:,16:161] = 0
    check(abs(np.fft.irfft(freq)).max()<=1e-6,'band')
    K = g@pinv
    check(g.min()>=.45 and g.max()<=1.60 and abs(g-K@B).max()<=1e-6,'gain')
    if packet['pilot'].any():
        check(K[:,0].min()>=.82-1e-6 and K[:,0].max()<=1.23+1e-6,'reset')
    else:
        check(abs(K[:,0]-state[2]).max()<=1e-6,'gain continuity')
    state[2] = K[:,8]
    state[0],expected = align(x,state[0],j)
    check(abs(z-expected).max()<=1e-6,'alignment')
    state[1],clean = align(X,state[1],j)
    trace.clear()
    _,H,O = replay(model,clean)
    trace.clear()
    outputs = replay(model,z)
    expected = dict(zip('tao',outputs))
    expected.update({k+str(idx):v for k,pair in trace.items() for idx,v in enumerate(pair)})
    for k,v in expected.items():
        a = data[k]
        check(a.shape==tuple(v.shape) and abs(a-v.numpy()).max()<=(1e-7 if k=='a' else 2e-5),k)
    check(data['a'].min()>=0 and abs(data['a'].sum(dtype=float)-1)<=1e-6,'simplex')
    _,a,o = outputs
    margin = (O[0,1]-O[0,0]).item()
    check(abs(margin)<3 or margin*(o[0,1]-o[0,0]).item()>0,'decision')
    u = ~packet['valid']
    return [sq(x-X)/sq(X),sq((x-X)[u])/sq(X[u]),sq(g-G),(.5*abs((a-H).numpy()).sum(dtype=float))**2], margin

@torch.inference_mode()
def run(i):
    rows,margins = [],[]
    state = [0.,0.,None]
    j = 0
    try:
        model = Backbone().load_calibration('/tests/calibration.bin')
        trace = {}
        attach(model,trace)
        with tempfile.TemporaryFile() as err:
            p = subprocess.Popen([sys.executable,'-B','/tests/worker.py'],cwd=root,stdin=-1,stdout=-1,stderr=err)
            try:
                for j,(packet,X,G) in enumerate(session(i)):
                    b = io.BytesIO()
                    np.savez(b,**packet)
                    p.stdin.write(struct.pack('<I',b.tell())+b.getvalue())
                    p.stdin.flush()
                    size, = struct.unpack('<I',p.stdout.read(4))
                    check(size<4000000,'protocol')
                    with np.load(io.BytesIO(p.stdout.read(size)),allow_pickle=False) as d:
                        row,m = evaluate(i,j,dict(d),packet,X,G,model,trace,state)
                    rows.append(row)
                    margins.append(m)
                p.stdin.close()
                check(p.wait()==0 and not p.stdout.read(1),'exit')
            except Exception as exc:
                p.kill()
                p.wait()
                err.seek(max(0,err.tell()-500))
                raise ValueError(str(exc)+' '+err.read().decode(errors='replace'))
    except Exception as exc:
        return [],dict(error=str(exc),window=j)
    return rows,dict(margins=margins)

cases = []
def record(name,ok,**details):
    cases.append(dict(family=name,passed=bool(ok),**details))

for k,h in [('alignment.py','96bd6023477bf432c091b58d6df70148aa20c2c130cad01634480249c310380e'),('decoder.py','b6b7da009a6bd13320a81fbdfa7217cc8563124e709a74b1b86a269ec20f4aa2')]:
    record(k,hashlib.sha256((root/k).read_bytes()).hexdigest()!=h)
for k in ['blocks.py','calibration.bin']:
    record(k,(root/k).read_bytes()==Path(k).read_bytes())
record('EA',body(root/'alignment.py')==body(Path('ea.txt')))
results = [([],dict(error='source gate'))]*12
if all(v['passed'] for v in cases):
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(run,range(12)))
allrows = [row for rows,_ in results for row in rows]
for i,(rows,details) in enumerate(results+[(allrows if len(allrows)==72 else [],{})]):
    name = (names+['pooled'])[i]
    if i<12:
        record(name,len(rows)==6,**details)
    scores = np.sqrt(np.mean(rows,axis=0)) if rows else [None]*4
    for axis,s,limit in zip(['Field','Erased','Gain','Weights'],scores,limits[i]):
        record(name,s is not None and s<=limit,axis=axis,score=s,limit=limit)
Path(sys.argv[1]).write_text(json.dumps(cases,allow_nan=False))
