import sys
import hashlib
from pathlib import Path
import tempfile
import time
import subprocess
import resource
import numpy as np

base = Path('/opt/slice')
for name,expected in [('mech_hyper.py','0e2f8813990f1faec314ba64f1844e2281f1cd19f78b7879e588ed6a7fb74839'),
                      ('td_mechHyp.py','34b98ac34eecd991d34a28e4573ed507f564367a03595e77f9c2c4c1f2ed32a4')]:
    if hashlib.sha256((base/name).read_bytes()).hexdigest()!=expected:
        raise ValueError('altered system module')
sys.path[:0] = [str(base),'/tests']
import mech_hyper
from cohort import generate,replay,profiles
from transport import advance
mech_hyper.MechCoupledTumorVarf.__call__ = advance

SEED = 20270104
POOL = np.array([.01325,.00214,.0026,.0144,.181])
CAP = np.array([.0171,.003,.00319,.0193,.228])


def score(s,t,path):
    b = len(s['initial'])
    n = b*(33+2*5*64*3)
    with open(path+'.out','rb') as f:
        v = np.fromfile(f,dtype=np.float64,count=n+1)
    if len(v)!=n or not np.isfinite(v).all():
        raise ValueError("bad output length or nonfinite")
    z = v[:b*33].reshape(b,33)
    if (np.max(abs(z[:,:32]))>2.35 or np.min(z[:,32])<0 or np.max(z[:,32])>1):
        raise ValueError('out of range estimate')
    supplied = v[b*33:].reshape(2,b,5,64,3)
    predictions = []
    for m in (0,1):
        path = replay(s,z[:,m*16:(m+1)*16],bool(m))
        obs,f,u,P,theta = path
        terminal = np.concatenate((f[...,None],u),axis=2)
        y = np.concatenate((obs,terminal[:,None]),axis=1)
        if not np.allclose(supplied[m],y,rtol=0,atol=1e-7):
            raise ValueError('inconsistent submitted trajectory')
        predictions.append(path)
    errors = []
    for i in range(1,5):
        w = z[:,32].reshape((-1,)+(1,)*(t[i].ndim-1))
        pred = (1-w)*predictions[0][i]+w*predictions[1][i]
        if i==1:
            m,g = pred>.25,t[i]>.25
            size = m.sum(1)+g.sum(1)
            dice = np.where(size>0,2*(m&g).sum(1)/np.maximum(size,1),1.)
        r = pred-t[i]
        for item in ([r[:,0],r[:,1:]] if i==4 else [r]):
            errors.append(np.sqrt(np.mean(item.reshape(b,-1)**2,axis=1)).mean())
    return errors,float(dice.min())


def main():
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        cases = []
        for k in range(len(profiles)):
            s,t = generate(np.random.default_rng([SEED,k]),k)
            path = tmp+'/'+str(k)
            np.savez(path,**s)
            cases.append((s,t,path))
        subprocess.run([sys.executable,'-IB','/tests/worker.py',*(x[2] for x in cases)],
                       check=True,cwd='/workspace')
        results = [score(*case) for case in cases]
    values = np.array([x[0] for x in results])
    dice = np.array([x[1] for x in results])
    for k, row in enumerate(values):
        print('regime',k,*row,'dice',dice[k],'misses',int((row>CAP).sum()))
    print('pooled',*values.mean(0))
    print('worst',*values.max(0))
    print('seconds',round(time.monotonic()-start,3),'worker_kib',
          resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return bool((values<=CAP).all() and (values.mean(0)<=POOL).all() and dice.min()>=.70)


if __name__=='__main__':
    sys.exit(0 if main() else 1)
