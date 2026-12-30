"""Reference transport and fixed repeated-observation engine."""
import numpy as np
import sys
import subprocess
import io
import os
from pathlib import Path

def core(name):
    ns = {}
    exec(Path(name+'.py').read_text().split('# --- extension ---')[0], ns)
    return ns

def worker(stage, data, shapes, private):
    buf = io.BytesIO()
    np.savez(buf, **data)
    args = dict(user=65534, group=65534, extra_groups=[]) if private else {}
    proc = subprocess.run([sys.executable,'-I','-B',str(Path(__file__).resolve()),stage],
                          input=buf.getvalue(), stdout=subprocess.PIPE, check=True, **args)
    raw = np.frombuffer(proc.stdout, dtype='<f8')
    chunks = np.split(raw, np.cumsum([np.prod(s) for s in shapes])[:-1])
    if not np.isfinite(raw).all():
        raise ValueError("non-finite result")
    return [x.reshape(s) for x,s in zip(chunks,shapes)]

def evaluate(y, dosage, counts, quality, private=False):
    m,p,d = dosage.shape
    h = 2*d
    z,c,k = worker('prepare',dict(y=y,dosage=dosage,counts=counts,quality=quality),
                   [(m,h),(h,20),(h,h)],private)
    if (abs(z).max()>100 or abs(c).max()>100 or abs(k-k.T).max()>1e-9
            or np.linalg.eigvalsh(k)[0]<1e-5 or np.linalg.eigvalsh(k)[-1]>50):
        raise ValueError("invalid mean, covariate or covariance")
    lam,u = core('kinship')['eigen'](k,counts,tol=0)
    a = (u*counts).T
    w = core('heritability')['prod'](np.diag(counts.astype(float)),a,a,lam/(1+lam))
    c = np.column_stack((np.repeat(np.eye(2),d,axis=0),c))
    b,s,_ = np.linalg.svd(c,full_matrices=False)
    b = b[:,s>s[0]*1e-9]
    wc = w@b
    w -= wc@np.linalg.solve(b.T@wc,wc.T)
    w = (w+w.T)*.5
    x = np.zeros((m,2*p,h))
    x[:,:p,:d] = x[:,p:,d:] = dosage
    xw = (x.reshape(-1,h)@w).reshape(x.shape)
    gram = xw@x.transpose(0,2,1)
    cross = (xw@z[...,None])[...,0]
    energy = ((z@w)*z).sum(1)
    beta, = worker('infer',dict(gram=gram,cross=cross,energy=energy,
                           df=np.array(h-b.shape[1])),[(m,2,p)],private)
    if abs(beta).max()>1.5:
        raise ValueError("effect bound")
    return beta

if __name__=='__main__':
    sys.path.insert(0,os.getcwd())
    stage = sys.argv[1]
    if stage=='prepare':
        from kinship import prepare
        with np.load(io.BytesIO(sys.stdin.buffer.read())) as f:
            m,h = len(f['y']),len(f['counts'])
            out = prepare(**f)
        shapes = [(m,h),(h,20),(h,h)]
    else:
        from heritability import infer
        with np.load(io.BytesIO(sys.stdin.buffer.read())) as f:
            m,q = f['cross'].shape
            out = [infer(**f)]
        shapes = [(m,2,q//2)]
    for x,shape in zip(out,shapes,strict=True):
        if not isinstance(x,np.ndarray) or x.shape!=shape or x.dtype!=np.float64:
            raise ValueError(shape)
        sys.stdout.buffer.write(x.tobytes())
