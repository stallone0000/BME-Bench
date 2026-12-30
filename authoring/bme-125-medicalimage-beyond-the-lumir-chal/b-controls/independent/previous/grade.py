import json, os, sys, time, subprocess, tempfile, signal, resource
from pathlib import Path
sys.path.insert(0,'/tests')
import torch
import numpy as np
from phantom import pair, exponential, REGIMES
from metrics import score, LIMIT, POOL, NAMES

cases = []
deadline = time.monotonic()+560
peak = 0
def record(name,family,ok,**data):
    cases.append(dict(name=name,family=family,passed=bool(ok),**data))
    print(cases[-1],flush=True)
    groups = {}
    for c in cases:
        g = groups.setdefault(c['family'],dict(total=0,fail=0))
        g['total'] += 1
        g['fail'] += int(not c['passed'])
        g['pass'] = g['total']-g['fail']
    passed = sum(c['passed'] for c in cases)
    counts = {'total':len(cases),'pass':passed,'fail':len(cases)-passed}
    Path('/logs/verifier/results.json').write_text(json.dumps(dict(counts=counts,
        families=groups,cases=cases,peak_bytes=peak),allow_nan=False,indent=2))

def run(args,arrays,nbytes):
    global peak
    with tempfile.TemporaryDirectory(dir="/tmp") as path:
        os.chown(path,65534,65534)
        with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as out:
            for a in arrays:
                inp.write(a.tobytes())
            inp.seek(0)
            p = subprocess.Popen([sys.executable,'-I','-B','-c',Path('/tests/worker.py').read_text(),
                                 *map(str,args)],cwd=path,stdin=inp,stdout=out,stderr=subprocess.DEVNULL,
                                 start_new_session=True,user=65534,group=65534,extra_groups=[],
                                 env={**os.environ,'HOME':path,'TMPDIR':path})
            try:
                while p.poll() is None:
                    if time.monotonic()>deadline:
                        raise TimeoutError('suite budget')
                    stat = Path('/sys/fs/cgroup/memory.stat')
                    if stat.exists():
                        mem = dict(line.split() for line in stat.read_text().splitlines())
                        peak = max(peak,int(mem['anon'])+int(mem['shmem']))
                    if peak>=3*2**30 or out.tell()>nbytes:
                        raise ValueError('resource or output limit')
                    time.sleep(.05)
            finally:
                try:
                    os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
            peak = max(peak,1024*sum(resource.getrusage(i).ru_maxrss for i in (0,-1)))
            if p.returncode or out.tell()!=nbytes:
                raise ValueError(f'worker exit {p.returncode} or invalid output length')
            out.seek(0)
            return out.read()

def close(a,b,tol):
    delta = np.abs(a-b)/(1+np.abs(b))
    if not np.isfinite(delta).all() or delta.max()>tol:
        raise ValueError(f'numerical discrepancy {delta.max()}')

def operators():
    inputs,refs = [],[]
    rng = np.random.default_rng(9521)
    for dtype in ['f','d']:
        for b,c,shape,n in [(2,4,(7,13,56),0),(1,1,(19,8,11),3),(2,3,(12,21,9),7)]:
            src = rng.uniform(-1,1,(b,c,*shape)).astype(dtype)
            flow = (rng.integers(-2,2,(b,3,*shape))+rng.uniform(.1,.9,(b,3,*shape))).astype(dtype)
            w = rng.uniform(-.4,.4,src.shape).astype(dtype)
            inputs.extend([src,flow,w])
            a,f = [torch.tensor(x,requires_grad=True) for x in (src,flow)]
            grid = torch.tensor(np.indices(shape),dtype=f.dtype)+f
            import itertools
            y = torch.zeros_like(a)
            lower = grid.floor().long()
            frac = grid-lower
            for bits in itertools.product((0,1),repeat=3):
                idx = 0
                weight = 1.
                for j,h in enumerate(shape):
                    idx = idx*h+(lower[:,j]+bits[j]).clamp(0,h-1)
                    weight = weight*(frac[:,j] if bits[j] else 1-frac[:,j])
                values = a.flatten(2).gather(2,idx.flatten(1)[:,None].expand(-1,c,-1))
                y = y+weight[:,None]*values.reshape_as(a)
            refs.extend(t.detach().numpy() for t in (y,*torch.autograd.grad((y*torch.tensor(w)).sum(),(a,f))))
            u = flow.astype(float)/2**n
            from phantom import sample
            for _ in range(n):
                u += np.array([[sample(ch,np.indices(shape)+vec) for ch in vec] for vec in u])
            refs.append(u.astype(dtype))
    data = run(['operator'],inputs,sum(a.nbytes for a in refs))
    for a in refs:
        close(np.frombuffer(data[:a.nbytes],a.dtype).reshape(a.shape),a,5e-5 if a.dtype.char=='f' else 1e-9)
        data = data[a.nbytes:]

def evaluate(i):
    images,s,masks,truth = pair(i)
    shape = images[0].shape
    buf = run([*shape,*s],images,9*images[0].nbytes)
    if i==0 and buf!=run([*shape,*s],images,9*images[0].nbytes):
        raise ValueError("nondeterministic replay")
    result = np.frombuffer(buf,'f').reshape(3,3,*shape)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite')
    v = (result[0]/s.astype('f')[:,None,None,None]).astype(float)
    fields = result[1:].astype(float)
    for u,sign in zip(fields,(1,-1)):
        close(u,exponential(sign*v,np.indices(shape)),5e-5)
    return score(i,fields,truth,masks,s)

def report(name,family,values,low=None):
    limits = POOL if name=='pool' else LIMIT
    record(name,family,(values<=limits).all(),errors=dict(zip(NAMES,values)),
           failed_axes=[n for n,a,b in zip(NAMES,values,limits) if a>b],min_det=low)

try:
    operators()
    record('sampler and integration','operators',True)
except Exception as e:
    record('sampler and integration','operators',False,error=str(e))
scores = []
for i in range(12):
    family = REGIMES[i%6]
    try:
        vals,low = evaluate(i)
        report(str(i),family,vals,low)
        scores.append(vals)
    except Exception as e:
        record(str(i),family,False,error=str(e))
if len(scores)==12:
    report('pool','aggregate',np.mean(scores,axis=0))
else:
    record('pool','aggregate',False,error='incomplete fields')
record('memory','resources',peak<3*2**30,bytes=peak)
if all(c['passed'] for c in cases):
    Path('/logs/verifier/reward.txt').write_text('1.0\n')
