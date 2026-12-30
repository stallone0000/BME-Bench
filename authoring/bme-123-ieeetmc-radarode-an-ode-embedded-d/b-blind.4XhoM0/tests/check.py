import tempfile
import os,sys,json,time,stat,resource,socket,signal
from pathlib import Path
import numpy as np
import torch
import scipy.signal, scipy.optimize
root=Path(__file__).parent
sys.path.insert(0,str(root))
from signals import names,session
from reference.readout import cycles,assemble

def regimes():
    k = np.arange(160)
    family, i = divmod(k, 40)
    dense = i % 2 == 1
    fast = (family == 2) | (i % 5 == 1)
    return {
        **{name: family == j for j, name in enumerate(names)},
        'Sparse': ~dense,
        'Dense': dense,
        'Fast': fast,
        'Long': ~fast,
        'Fast sparse': fast & ~dense,
        'Fast dense': fast & dense,
        'Long sparse': ~fast & ~dense,
        'Long dense': ~fast & dense,
        'Pooled': np.ones(len(k), dtype=bool),
    }

limits = {
    'Recovery': [1.416, 2.136, 1.68, 0.01896, 0.004135, 0.03805],
    'Alternans': [1.394, 2.075, 1.657, 0.01868, 0.004102, 0.03762],
    'Reflection': [1.402, 2.086, 1.609, 0.02306, 0.004138, 0.03777],
    'Reposition': [1.337, 2.023, 1.59, 0.01793, 0.00391, 0.035],
    'Sparse': [1.37, 2.059, 1.612, 0.01937, 0.004002, 0.03657],
    'Dense': [1.405, 2.109, 1.655, 0.02005, 0.004141, 0.03765],
    'Fast': [1.401, 2.104, 1.609, 0.02323, 0.004118, 0.03747],
    'Long': [1.378, 2.071, 1.651, 0.01736, 0.004041, 0.03687],
    'Fast sparse': [1.383, 2.076, 1.595, 0.02279, 0.004049, 0.03691],
    'Fast dense': [1.419, 2.119, 1.622, 0.02348, 0.004187, 0.03803],
    'Long sparse': [1.361, 2.047, 1.623, 0.01709, 0.003971, 0.03634],
    'Long dense': [1.396, 2.094, 1.678, 0.01763, 0.00411, 0.03739],
    'Pooled': [1.387, 2.084, 1.634, 0.01971, 0.004072, 0.03711],
}
axes=['R','RR','T','Wave','Cycle','Peak']
stage=Path(sys.argv[1])
def require(ok,msg):
    if not ok: raise ValueError(msg)

def prepare():
    src=Path('/workspace/nets')
    require(stat.S_ISDIR(src.lstat().st_mode),'nets directory')
    stage.chmod(0o755)
    dst=stage/'nets'
    dst.mkdir(mode=0o755)
    for ref in (root/'reference').glob('*.py'):
        path=src/ref.name
        st=path.lstat()
        require(stat.S_ISREG(st.st_mode) and st.st_size<=1048576,ref.name)
        data=path.read_bytes()
        fixed=ref.read_bytes()
        marker=b'# EDIT BELOW\n'
        if marker in fixed:
            ok=data.startswith(fixed.partition(marker)[0]+marker)
        else: ok=data==fixed
        require(ok,ref.name)
        (dst/ref.name).write_bytes(data)
        (dst/ref.name).chmod(0o444)

def receive(sock,size):
    data=bytearray(size)
    view=memoryview(data)
    while view:
        n=sock.recv_into(view)
        if not n: raise EOFError()
        view=view[n:]
    return data

def worker(sock,k):
    os.setgroups([])
    os.setgid(61000+k)
    os.setuid(61000+k)
    os.chdir(stage)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    sys.path[0]=str(stage)
    with open('/dev/null','r+b',buffering=0) as dev:
        for fd in range(3): os.dup2(dev.fileno(),fd)
    from nets.decoder import CNNLSTMDecoder
    from nets.ODE_solver import ECGParameterEstimator
    dec=CNNLSTMDecoder().eval()
    est=ECGParameterEstimator().eval()
    with torch.no_grad():
        for _ in range(4):
            n=int.from_bytes(receive(sock,4),'little')
            def array(*shape):
                return np.frombuffer(receive(sock,int(np.prod(shape))*8),float).reshape(shape)
            y=est(dec(array(50,n),array(50,1600),array(2,2,50,65),12))
            require(type(y) is np.ndarray and y.dtype==np.float64 and y.shape==(12,3),'interface')
            sock.sendall(y.tobytes())

def run(k):
    s,c=socket.socketpair()
    pid=os.fork()
    if not pid:
        s.close()
        try: worker(c,k)
        except BaseException: os._exit(2)
        os._exit(0)
    c.close()
    rows=[]
    offset=0
    try:
        for radar,quiet,K,true in session(k):
            n=radar.shape[1]
            s.sendall(n.to_bytes(4,'little'))
            for x in (radar,quiet,K): s.sendall(x.tobytes())
            y=np.frombuffer(receive(s,288),float).reshape(12,3)
            require(np.isfinite(y).all() and (y[:,0]>=0).all() and (y[:,0]<n).all()
                    and (abs(y[:,1:])<=1).all(),'coordinates')
            rows.append(np.stack([true,y])+[offset,0,0])
            offset+=n
    except BaseException:
        os.kill(pid,signal.SIGKILL)
        raise
    finally:
        s.close()
        _,status,usage=os.wait4(pid,0)
    require(status==0,'child exit')
    require(usage.ru_maxrss<3*1024**2,'memory')
    true,pred=np.concatenate(rows,axis=1)
    require((np.diff(pred[:,0])>=90).all(),'separation')
    return (true,pred,offset,usage.ru_maxrss)

def errors(batch):
    z=cycles(np.vstack([x for pair in batch for x in pair[:2]])).reshape(-1,2,48,200)
    for (t,p,n,_),(a,b) in zip(batch,z):
        w,h=assemble(t[:,0],a,n)
        v,g=assemble(p[:,0],b,n)
        dr=p[:,0]-t[:,0]
        yield [5*abs(dr).mean(),5*abs(np.diff(dr)).mean(),5*abs(g-h).mean(),
               np.sqrt(np.mean((w-v)**2)),np.sqrt(np.mean((a-b)**2)),
               np.sort(abs(b.max(1)/a.max(1)-1))[-8:].mean()]

start=time.monotonic()
cases=[]
families={}
def record(family,name,ok,**info):
    cases.append(dict(family=family,name=name,**{'pass':bool(ok)},**info))
    f=families.setdefault(family,dict(total=0,passed=0))
    f['total']+=1
    f['passed']+=int(ok)

try:
    prepare()
    problem=''
except Exception as ex: problem=str(ex)
record('source','integrity',not problem,error=problem)
# Split independent sessions across two CPUs. Only the trusted supervisors
# produce score rows. Each inference child still sees one epoch at a time.
def grade_half(first):
    results = []
    valid = []
    for k in range(first, first + 80):
        reason = problem
        if not reason:
            try:
                item = run(k)
                valid.append((k, item))
            except Exception as ex:
                reason = type(ex).__name__ + ' ' + str(ex)
        results.append(dict(error=reason, peak_KiB=None if reason else item[3]))
        if k % 40 == 39:
            print(first, k+1, len(valid), time.monotonic()-start, flush=True)
    for i in range(0, len(valid), 16):
        chunk = valid[i:i+16]
        for (k, _), values in zip(chunk, errors([x for _, x in chunk])):
            results[k-first]['errors'] = values
    return results

with tempfile.TemporaryDirectory() as private:
    # The temporary directory is root-only and outside the staged modules.
    output = Path(private) / 'scores.json'
    pid = os.fork()
    if pid == 0:
        try:
            output.write_text(json.dumps(grade_half(80), allow_nan=False))
        except BaseException:
            os._exit(2)
        os._exit(0)
    try:
        results = grade_half(0)
    finally:
        _, status = os.waitpid(pid, 0)
    require(status == 0, 'second supervisor')
    results.extend(json.loads(output.read_text()))

metrics = np.full((160,6), np.nan)
for k, info in enumerate(results):
    record(names[k//40], str(k), not info['error'], **info)
    if 'errors' in info:
        metrics[k] = info['errors']
for group, mask in regimes().items():
    m = metrics[mask].mean(0)
    for axis,x,cap in zip(axes,m,limits[group]):
        record(axis,group,x<=cap,value=float(x) if np.isfinite(x) else None,limit=cap)
passed=sum(x['pass'] for x in cases)
result=dict(counts={'total':len(cases),'pass':passed,'fail':len(cases)-passed},
            families=families,cases=cases,seconds=time.monotonic()-start)
Path('results.json').write_text(json.dumps(result,allow_nan=False))
Path('reward.txt').write_text('1.0\n' if passed==len(cases) else '0.0\n')
