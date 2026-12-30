import hashlib,io,json,os,subprocess,sys
from pathlib import Path

root = Path(sys.argv[1])
source = Path('/workspace')
for line in Path('/tests/fixed.sha256').read_text().splitlines()+['- leapCT.py','- detector.py']:
    digest,name = line.split()
    f = source/name
    if not f.is_file() or f.is_symlink():
        raise ValueError(name)
    data = f.read_bytes()
    if digest!='-' and hashlib.sha256(data).hexdigest()!=digest:
        raise ValueError(name)
    (root/name).write_bytes(data)
    (root/name).chmod(0o444)
sys.path[:0] = ['/tests',str(root)]
import numpy as np
from sampler import Sampler
from scans import exam,linear,replay,REGIMES,FAMILIES

limits = np.array([.000960,.000270,.000670,.001410,.00715])
caps = np.array([.00102,.000295,.00075,.001655,.00880])
axes = ['attenuation','temporal','section','calibration','projection']
prior = Sampler()
p = subprocess.Popen([sys.executable,'-IB','worker.py'],cwd=root,user=65534,group=65534,
                     extra_groups=[],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                     stderr=subprocess.DEVNULL,env=dict(PATH=os.defpath,HOME='/tmp',
                     OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                     CUDA_VISIBLE_DEVICES=''))


def record(name,ok,**details):
    with open(root/'progress','a') as f:
        print(json.dumps(dict(name=name,**{'pass':bool(ok)},**details),allow_nan=False),file=f)


def send(x):
    p.stdin.write(x.astype('<f8',copy=False).tobytes())
    p.stdin.flush()


def get(shape,lo=-np.inf,hi=np.inf):
    x = np.frombuffer(p.stdout.read(8*int(np.prod(shape))),'<f8').reshape(shape)
    if not (np.isfinite(x).all() and x.min()>=lo and x.max()<=hi):
        raise ValueError('invalid numerical output')
    return x


def mse(*xs):
    return np.mean(np.concatenate([x.ravel() for x in xs])**2)


def evaluate(i):
    rng = np.random.default_rng(929778+i)
    errors,drifts,offsets,residuals = [],[],[],[]
    probes = np.zeros(2)
    for a,X,D,C,H in exam(i):
        S = H.shape
        if not a['epoch']:
            ref,flat,memory = np.zeros_like(X),np.zeros_like(C),np.ones((2,len(C)))
        buf = io.BytesIO()
        np.savez(buf,reference=ref,flat=flat,memory=memory,
                 **{k:v for k,v in a.items() if k not in ('mask','rays')})
        p.stdin.write(buf.tell().to_bytes(8,'little')+buf.getvalue())
        x = np.zeros_like(X)
        locked = ~a['valid'].any(-1)
        for stage in range(4):
            send(x)
            z = get(X.shape,0,2.5)
            d = get(D.shape,-.4,.4)
            b = get(C.shape,-1.5,1.5)
            token,scale = get(()).item(),get((),0,1.5).item()
            if token not in (0,1) or z[:,~a['mask']].any() or np.any(d[locked]!=a['encoder'][locked]):
                raise ValueError('stage invariant')
            for j,(shape,target) in enumerate([(X.shape,S),(S,X.shape)]):
                test = rng.standard_normal(shape)
                send(test)
                probes[j] = max(probes[j],np.max(abs(get(target)-linear(a,test,d,j))))
            x = prior.advance(z,a['mask'],stage,int(token),scale)
        ref,flat = x,b
        pred,memory = replay(a,x,d,b,memory)
        errors.append((x-X)[:,a['mask']])
        drifts.append(d-D)
        offsets.append(b-C)
        residuals.append(pred-H)
    e = np.stack(errors)
    values = np.sqrt([mse(e),mse(e[1]-e[0]),mse(e[:,1]-e[:,0]),
                      4*mse(*drifts)+mse(*offsets)+mse(offsets[1]-offsets[0]),mse(*residuals)])
    record(FAMILIES[i],(values<=caps).all() and (probes<=1e-7).all(),
           regime=REGIMES[i//3],errors=dict(zip(axes,values)),probes=probes.tolist())
    return values


values = []
try:
    for i in range(12):
        values.append(evaluate(i))
    p.stdin.close()
    if p.stdout.read(1) or p.wait():
        raise ValueError('worker exit')
    for name,value,limit in zip(axes,np.mean(values,axis=0),limits):
        record(name,value<=limit,value=value,ceiling=limit)
except Exception as exc:
    record('worker',False,reason=str(exc))
finally:
    if p.poll() is None:
        p.kill()
    p.wait()
