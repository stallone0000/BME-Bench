from pathlib import Path
import subprocess, sys, tempfile
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phantom import scenario
from score import evaluate

SEED=297912617
POOLED=np.array([1.215,61.8,.073,.45,33.5])
WORST=np.array([1.47,70.5,.0855,.518,38.5])

def verify(seed=SEED):
    trials=[scenario(i,seed+j) for i in range(12) for j in range(3)]
    with tempfile.TemporaryDirectory() as folder:
        source=Path(folder)/'input.npz'
        dest=Path(folder)/'output.bin'
        np.savez(source,reference=[x[0] for x in trials],clouds=[x[2][0] for x in trials],
                 anchor=[x[2][1] for x in trials])
        subprocess.run([sys.executable,'-IB',Path(__file__).with_name('worker.py'),source,dest],
                       cwd='/workspace',check=True)
        expected=sum(len(x[0])*20 for x in trials)
        if dest.stat().st_size!=expected*8:
            raise ValueError('incomplete output')
        data=np.fromfile(dest,dtype='<f8',count=expected).reshape(len(trials),-1)
    if not np.isfinite(data).all():
        raise ValueError('non-finite output')
    values=[]
    for (ref,truth,_),row in zip(trials,data):
        n=len(ref)
        c=row[:6*n].reshape(n,2,3)
        q=row[6*n:].reshape(n,14)
        m,g,v=evaluate(ref,truth,c,q)
        values.append(np.r_[m,g,v])
    records=np.asarray(values).reshape(12,3,-1)
    if not np.isfinite(records).all():
        raise ValueError('non-finite scores')
    metrics=records[:,:,:5].mean(axis=1)
    gaps=records[:,:,5:8].min(axis=1)
    excess=records[:,:,8].max(axis=1)
    np.set_printoptions(precision=8,suppress=True,linewidth=180)
    print('regime  centre  tcp  acceleration  cost  exposure  self  env0  env1  excess')
    for i,row in enumerate(np.column_stack((metrics,gaps,excess))):
        print(i,row,'failed',np.flatnonzero(metrics[i]>WORST))
    print('mean',metrics.mean(0))
    print('max',metrics.max(0))
    print('min gap',gaps.min(0),'max excess',excess.max())
    return (np.all(metrics.mean(0)<=POOLED) and np.all(metrics<=WORST)
            and gaps.min()>=.032-1e-7 and excess.max()<=1e-7)

if __name__=='__main__':
    sys.exit(0 if verify() else 1)
