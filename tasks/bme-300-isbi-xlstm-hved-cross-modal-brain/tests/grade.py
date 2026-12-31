import io
import subprocess
import sys
import time
import hashlib
from pathlib import Path
import numpy as np
from phantom import make, PROTOCOLS, N

LIMIT = np.array([.09,.14,.23,.044,.035])
WORST = np.array([.25,.4,.6,.1,.07])
COUNT = 6


def integrity():
    for record in Path(__file__).with_name('frozen').read_text().splitlines():
        digest, name = record.split()
        data = Path('/workspace',name).read_bytes().split(b'    # Extension\n')[0]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('modified operator '+name)


def score(lab, pred, truth, target, present):
    if lab.min()<0 or lab.max()>4 or not np.isfinite(pred).all() or pred.min()<0 or pred.max()>1.5:
        raise ValueError('output range')
    def regions(x):
        return ((x>0)&(x<4), (x==1)|(x==3), x==3)
    errors = []
    for p,t in zip(regions(lab), regions(truth)):
        errors.append((p!=t).sum()/max(1,p.sum()+t.sum()))
    roi = truth!=0
    sel = ~present if not present.all() else present
    residual = pred.astype(float)-target
    errors.append(np.sqrt(np.mean(residual[sel][:,roi]**2)))
    g2 = sum((np.diff(residual, axis=d)**2)[:,np.take(roi,range(N-1),axis=d-1)].sum()
             for d in (1,2,3))
    size = sum(np.take(roi,range(N-1),axis=d).sum() for d in range(3))
    errors.append(np.sqrt(g2/(4*size)))
    fp = np.count_nonzero(regions(lab)[0] & (truth==0))/np.count_nonzero(truth==0)
    return errors,fp


def run(seed):
    integrity()
    start = time.monotonic()
    rows = []
    worst_fp = 0
    with subprocess.Popen([sys.executable,'-I',str(Path(__file__).with_name('worker.py'))],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            for i in range(len(PROTOCOLS)):
                results = []
                for j in range(COUNT):
                    case, truth, target = make(seed,i,j)
                    data = io.BytesIO()
                    np.savez(data,**case)
                    p.stdin.write(data.tell().to_bytes(4,'little') + data.getvalue())
                    p.stdin.flush()
                    shape = (N,)*3
                    lab = np.frombuffer(p.stdout.read(8*N**3),'<i8').reshape(shape)
                    pred = np.frombuffer(p.stdout.read(16*N**3),'<f4').reshape(4,*shape)
                    row, fp = score(lab,pred,truth,target,case['present'])
                    worst_fp = max(fp, worst_fp)
                    results.append(row)
                rows.append(np.mean(results,axis=0))
                print('%02d'%(i+1), rows[-1],flush=True)
        finally:
            p.kill()
    pool = np.mean(rows,axis=0)
    print('pool', pool, 'max', np.max(rows,axis=0), 'fp', worst_fp)
    print('failed regimes', (rows>WORST).any(1).sum(), 'by axis', (rows>WORST).sum(0))
    print('seconds', time.monotonic()-start,'peak',Path('/sys/fs/cgroup/memory.peak').read_text().strip())
    return bool((pool<=LIMIT).all() and (rows<=WORST).all() and worst_fp<=.05)


if __name__=='__main__':
    print('reward',int(run(int(sys.argv[1]) if len(sys.argv)>1 else 911763)))
