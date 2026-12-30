import numpy as np
import subprocess
import sys
import time
from suite import REGIMES, batch

NAMES=('location','path','tail','transmission','dosage')
LIMITS=np.ones(5)
CAPS=np.ones(5)*2


def measure(output,truth):
    freq=truth[0][0]
    L,H=freq.shape
    n=len(truth[0][2])
    rows=len(truth)*(n+4)
    if len(output.splitlines())!=rows or any(len(line.split())!=L*H for line in output.splitlines()):
        raise ValueError('shape')
    p=np.fromstring(output.decode('ascii'),sep=' ').reshape(len(truth),n+4,L,H)
    if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('range')
    a=p[:,:n]
    g=p[:,n:]
    if np.max(abs(a.sum((2,3))-1))>1e-6 or np.max(abs(g.sum(3)-1))>1e-6:
        raise ValueError('mass')
    sizes=len(truth)
    freq,copies,src=map(np.array,zip(*truth))
    ii=np.arange(sizes)[:,None]
    jj=np.arange(n)
    loc=a.sum(3)
    loss=(loc**2).sum(2)+1-2*loc[ii,jj,src//H]
    ll=-np.log(np.maximum(1e-6,a.reshape(sizes,n,-1)[ii,jj,src]))
    tail=freq.reshape(sizes,-1)[ii,src] < .08
    delta=g-np.eye(H)[copies]
    trans=(delta[:,[0,2]]**2).sum(-1)
    dose=((delta[:,[0,2,0]]+delta[:,[1,3,2]])**2).sum(-1)
    metrics=(loss,ll,ll[tail],trans,dose)
    return np.array([v.sum() for v in metrics]),np.array([v.size for v in metrics])


def evaluate(exe,seed,count):
    sums=np.zeros(5)
    counts=np.zeros(5)
    failed=0
    start=time.monotonic()
    for i in range(len(REGIMES)):
        raw,truth=batch(seed,i,count)
        out=subprocess.run([exe],input=raw,stdout=subprocess.PIPE,check=True,timeout=150)
        a,b=measure(out.stdout,truth)
        sums+=a
        counts+=b
        failed+=int(np.any(a/b>CAPS))
        print(i,' '.join('%.7f'%x for x in a/b),round(time.monotonic()-start,2),flush=True)
    avg=sums/counts
    print('pool',' '.join('%.9f'%x for x in avg),'failed',failed,flush=True)
    return not failed and np.all(avg<=LIMITS)

if __name__=='__main__':
    sys.exit(0 if evaluate(sys.argv[1],int(sys.argv[2]),int(sys.argv[3])) else 1)
