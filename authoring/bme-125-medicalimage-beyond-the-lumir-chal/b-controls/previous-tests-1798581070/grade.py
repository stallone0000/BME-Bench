import os,sys,tempfile,subprocess,json,threading,time,signal
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/tests')
from metrics import score,names,limits
from phantom import make,regimes

logs = Path('/logs/verifier')
cases = []
peak = 0
error = ''
def record(family,key,ok,**data):
    cases.append(dict(family=family,id=key,passed=bool(ok),**data))
    print(key,ok,data,flush=True)

def save():
    def counts(rows):
        n = sum(x['passed'] for x in rows)
        return dict(total=len(rows),**{'pass':n},fail=len(rows)-n)
    families = {f:counts([x for x in cases if x['family']==f]) for f in sorted(set(x['family'] for x in cases))}
    results = dict(counts=counts(cases),families=families,cases=cases,peak_bytes=peak,error=error)
    (logs/'results.json').write_text(json.dumps(results,indent=2,allow_nan=False))
    if not error and len(cases)==25 and all(x['passed'] for x in cases):
        (logs/'reward.txt').write_text('1.0\n')

def monitor():
    global peak,error
    while proc.poll() is None:
        try:
            mem = int(Path('/sys/fs/cgroup/memory.current').read_text())
        except OSError:
            mem = sum(int(p.read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
                      for p in Path('/proc').glob('[0-9]*/statm') if p.exists())
        peak = max(peak,mem)
        if peak >= 3*1024**3:
            error = 'memory'
            os.killpg(proc.pid,signal.SIGKILL)
            return
        time.sleep(.05)

def call(kind,b,c,shape,prec,inputs,outputs):
    proc.stdin.write((json.dumps([kind,b,c,shape,prec])+'\n').encode())
    for a in inputs:
        proc.stdin.write(a.tobytes())
    proc.stdin.flush()
    result = []
    for dims in outputs:
        raw = proc.stdout.read(int(np.prod(dims))*prec)
        arr = np.frombuffer(raw,'f' if prec==4 else 'd').reshape(dims)
        if not np.isfinite(arr).all():
            raise ValueError('nonfinite')
        result.append(arr)
    assert proc.stdout.read(2)==b'OK'
    return result

def sample(a,u):
    axes = [torch.arange(n,dtype=u.dtype) for n in u.shape[2:]]
    grid = torch.stack(torch.meshgrid(*axes,indexing='ij'))
    p = (grid+u).movedim(1,-1)
    norm = 2*(p/(u.new_tensor(u.shape[2:])-1)-.5)
    return torch.nn.functional.grid_sample(a,norm.flip(-1),padding_mode='border',align_corners=True)

def expmap(u,n):
    u = u/(2**n)
    for _ in range(n):
        u = u+sample(u,u)
    return u

def close(a,b):
    tol = 5e-5 if a.itemsize==4 else 1e-9
    return bool(np.all(np.abs(a-b)<=tol*(1+np.abs(b))))

def operators():
    rng = np.random.default_rng(93173)
    for prec in [4,8]:
        def noise(dims):
            return rng.uniform(-1,1,dims).astype('f' if prec==4 else 'd')
        for b,c,shape in [(1,1,(7,11,56)),(2,4,(23,16,19)),(2,3,(11,32,9))]:
            dims = (b,c,*shape)
            vec = (b,3,*shape)
            a,u,w = noise(dims),noise(vec),noise(dims)
            u = np.sign(u)*(.15+.7*np.abs(u))+np.rint(3*noise(vec))
            got = call('pull',b,c,shape,prec,[a,u,w],[dims,dims,vec])
            x,y = [torch.tensor(t,requires_grad=True) for t in (a,u)]
            z = sample(x,y)
            ref = [z,*torch.autograd.grad(z,(x,y),torch.tensor(w))]
            checks = [close(g,h.detach().numpy()) for g,h in zip(got,ref)]
            record('sampling',f'pull-{prec}-{c}',all(checks),checks=checks)
        for n in [0,3,7]:
            u = noise(vec)*.45
            got, = call(n,b,3,shape,prec,[u],[vec])
            record('integration',f'exp-{prec}-{n}',close(got,expmap(torch.tensor(u),n).numpy()))

def clinical():
    scores = []
    for i in range(12):
        images,s,r,l = make(i)
        shape = images.shape[1:]
        def predict():
            return call(s,1,1,shape,4,images,[(1,3,*shape),(2,3,*shape)])
        vel,fields = predict()
        stable = i!=0 or all(np.array_equal(a,b) for a,b in zip((vel,fields),predict()))
        z = torch.tensor(vel)/torch.tensor(s).view(1,3,1,1,1)
        integrated = close(fields,expmap(torch.cat([z,-z]),7).numpy())
        u = fields.astype(float)
        try:
            rows = [score(u[k],u[1-k],r[k],r[1-k],l[k],l[1-k],s,745+2*i+k) for k in (0,1)]
            values = np.mean([a for a,_ in rows],0)
            assert np.isfinite(values).all()
            scores.append(values)
            record(regimes[i%6],i,stable and integrated and np.all(values<=limits[1]),
                   metrics=dict(zip(names,values)),minimum=min(b for _,b in rows),
                   deterministic=stable,integration=integrated)
        except (ValueError,AssertionError) as exc:
            record(regimes[i%6],i,False,reason=str(exc))
    if len(scores)==12:
        pool = np.mean(scores,0)
        record('aggregate','pool',np.all(pool<=limits[0]),metrics=dict(zip(names,pool)))
    else:
        record('aggregate','pool',False)

if __name__=='__main__':
    work = sys.argv[1]
    os.chown(work,65534,65534)
    proc = subprocess.Popen([sys.executable,'-I','-B','-c',Path('/tests/worker.py').read_text()],
        user=65534,group=65534,extra_groups=[],cwd=work,start_new_session=True,
        stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=dict(os.environ,HOME=work))
    threading.Thread(target=monitor,daemon=True).start()
    try:
        operators()
        clinical()
    except Exception as e:
        error = error or repr(e)
        record('execution','worker',False,reason=error)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()
        save()
