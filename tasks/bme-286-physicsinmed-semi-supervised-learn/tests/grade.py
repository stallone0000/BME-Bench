import hashlib
import sys
import subprocess
import tempfile
import time
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
ws = Path('/workspace')
sys.path.insert(0, str(here))
from phantom import case, L, U, Q, V, SITES

names = ['bulk', 'small', 'tails', 'repeat','balance']
limits = np.array([7.4,20.7,9.,13.6,10.5])
worst = np.array([10.138,28.359,14.4,18.632,14.385])
site_limit = 1.28


def audit():
    for line in (here/'source.sha256').read_text().splitlines():
        digest,file = line.split()
        modified = hashlib.sha256((ws/file).read_bytes()).hexdigest() != digest
        if modified != (file in ('data_load.py','model_load.py')):
            raise ValueError('unexpected module state ' + file)


def measure(p, y):
    if not np.isfinite(p).all() or (p<=0).any() or (p>200).any():
        raise ValueError('dose bounds')
    e = p/y-1
    rank = np.argsort(y, axis=0, kind='stable')
    ordered = np.take_along_axis(e,rank[None],axis=1)
    return 100*np.array([
        abs(e[:,:,[0,1,2,5]]).mean(),
        abs(e[:,:,[3,4]]).mean(),
        (2*np.maximum(-ordered[:,-Q//4:],0).mean()+
         np.maximum(ordered[:,:Q//4],0).mean())/3,
        (abs(p[0]-p[1])/y).mean(),
        abs(np.log(p[:,:,1]/p[:,:,0])-np.log(y[:,1]/y[:,0])).mean()
    ])


def run(seed):
    start = time.monotonic()
    audit()
    sys.path.append(str(ws))
    import torch
    from training import train
    # Reuse the numerical libraries across cohorts. No labels enter the worker.
    with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
            [sys.executable, '-IB', here/'worker.py', tmp], cwd=ws,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            return score(seed, start, proc, Path(tmp), torch, train)
        finally:
            proc.stdin.close()
            proc.wait()


def score(seed, start, proc, path, torch, train):
    results = []
    for i in range(len(SITES)):
        replicates = []
        for cohort in (seed, seed+625876):
            batch,inv,labels,y = case(cohort,i)
            np.savez(path/'input.npz',**batch)
            del batch
            proc.stdin.write(b'1')
            proc.stdin.flush()
            if proc.stdout.read(1) != b'1':
                raise RuntimeError("feature extraction failed")
            output = path/'out.npy'
            if output.stat().st_size>1000000:
                raise ValueError("oversize")
            z = np.load(output,allow_pickle=False)
            output.unlink()
            n = len(inv)
            probe = np.arange(n)[::17][::-1]
            if z.ndim!=3 or z.shape[:2]!=(n+len(probe),6) or not 1<=z.shape[2]<=16 or not np.isfinite(z).all():
                raise ValueError("encoding")
            if not np.allclose(z[n:],z[probe],rtol=1e-5,atol=1e-6):
                raise ValueError("batch dependence")
            z = torch.tensor(z[inv],dtype=torch.float64)
            weak = list(z[L:L+U*V].split(U))
            pred = train((z[:L],torch.tensor(np.log(labels))),
                         (weak[0],weak,z[L+U*V:-2*Q]),z[-2*Q:])
            row = measure(pred.reshape(2,Q,6),y)
            replicates.append(row)
        row = np.mean(replicates,axis=0)
        results.append(row)
        print('site',i, row.round(5), 'failed', np.array(names)[row>worst].tolist(),flush=True)
    results = np.asarray(results)
    print('pooled',results.mean(0))
    print('max',results.max(0))
    print('elapsed',time.monotonic()-start)
    risk = np.sqrt(np.mean((results/limits)**2,axis=1))
    print('site RMS max',risk.max())
    print('component max', (results/worst).max())
    print('failed regimes', ((results>worst).any(1)|(risk>site_limit)).sum())
    return bool((risk<=site_limit).all() and (results<=worst).all() and (results.mean(0)<=limits).all())


if __name__ == '__main__':
    sys.exit(0 if run(286731) else 1)
