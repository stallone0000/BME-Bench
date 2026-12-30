import sys
import subprocess
import tempfile
from pathlib import Path
import time
import numpy as np
from scipy.ndimage import map_coordinates
from phantom import CASES, make

LIMIT = np.array([.1,.2,.1,.1,.01])
WORST = np.array([.2,.4,.2,.2,.02])
REPS = 2


def det(a,b,c):
    return ((a[...,0]*b[...,1]-a[...,1]*b[...,0])*c[...,2]
           +(a[...,1]*b[...,2]-a[...,2]*b[...,1])*c[...,0]
           +(a[...,2]*b[...,0]-a[...,0]*b[...,2])*c[...,1])


def check_cells(u):
    ext = []
    for flags in np.ndindex(2,2,2):
        cols = []
        for axis in (2,1,0):
            sl = [slice(b,n-1+b) for n,b in zip(u.shape,flags)]
            sl[axis] = slice(None)
            a = np.diff(u[tuple(sl)],axis=axis)
            a[...,2-axis] += 1
            cols.append(a)
        j = det(*cols)
        ext.append((j.min(),j.max()))
    return np.min(ext), np.max(ext)


def tensor(u,s):
    return np.stack(np.gradient(u*s,axis=(2,1,0)),axis=-1)/s + np.eye(3)


def metrics(u,v,ref,s):
    lo,hi = np.array([check_cells(u),check_cells(v)]).T
    mask = tuple(slice(n//8,-(n//8)) for n in u.shape[:3])
    err = np.linalg.norm((u-ref)*s,axis=-1)[mask]
    J,T = [tensor(w,s)[mask] for w in (u,ref)]
    logj = np.log(np.maximum(np.linalg.det(J),1e-10)/np.linalg.det(T))
    strain = (J.swapaxes(-1,-2)@J-T.swapaxes(-1,-2)@T)*.5
    grid = np.indices(u.shape[:3])
    def cycle(a,b):
        pos = grid + np.moveaxis(a[...,::-1],-1,0)
        r = a + np.stack([map_coordinates(c,pos,order=1,mode='nearest')
                          for c in b.transpose(3,0,1,2)],-1)
        return np.mean(np.sum((r*s)**2,-1))
    values = [err.mean(),np.percentile(err,95),np.mean(abs(logj)),
              np.linalg.norm(strain,axis=(-1,-2)).mean(),
              np.sqrt(.5*(cycle(u,v)+cycle(v,u)))]
    return np.array(values),lo.min(),hi.max()


def main(seed=180914):
    start = time.monotonic()
    scores = []
    safe = True
    with tempfile.TemporaryDirectory() as tmp:
        cases = []
        for i in range(len(CASES)):
            for j in range(REPS):
                pair,s,u = make(i,seed+103*i+j)
                path = Path(tmp)/f'in{i:02}_{j}.npz'
                np.savez(path,pair=pair,spacing=s)
                cases.append((path,s,u))
        subprocess.run([sys.executable,'-I','-B','/tests/drive.py',tmp],check=True,timeout=480)
        for path,s,u in cases:
            pred = np.load(path.with_suffix('.npy'),allow_pickle=False)
            assert pred.shape == (2,*u.shape) and pred.dtype == np.float32 and np.isfinite(pred).all()
            m,lo,hi = metrics(*pred.astype(float),u,s)
            safe &= lo>=.05 and hi<=6
            scores.append(m)
            print(path.stem,*[f'{x:.8f}' for x in (*m,lo,hi)])
    a = np.array(scores).reshape(len(CASES),REPS,-1).mean(1)
    print('MEAN',*a.mean(0))
    print('WORST',*a.max(0))
    print('SAFE',bool(safe),'TIME',time.monotonic()-start)
    return safe and np.all(a.mean(0)<=LIMIT) and np.all(a<=WORST)


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
