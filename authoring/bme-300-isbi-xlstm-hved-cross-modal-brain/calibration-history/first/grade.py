import io
import ast
import subprocess
import sys
import time
import hashlib
from pathlib import Path
import numpy as np
np.set_printoptions(precision=12, linewidth=280)
from phantom import make, PROTOCOLS, N

LIMIT = np.array([.0337,.094,.138,.0342,.0244])
WORST = np.array([.081,.156,.306,.0565,.033])
COUNT = 10


def digest(data):
    return hashlib.sha256(data).hexdigest()


def integrity():
    for record in Path(__file__).with_name('frozen').read_text().splitlines():
        name, fixed, shape, starter = record.split()
        data = Path('/workspace',name).read_bytes()
        if shape != '-':
            tree = ast.parse(data)
            node = tree.body[-1].body[-1]
            if digest(ast.dump(node).encode()) == starter:
                raise ValueError('unchanged extension '+name)
            node.body = []
            if digest(ast.dump(tree).encode()) != shape:
                raise ValueError('edit outside method body '+name)
            prefix, mark, _ = data.partition(b'    # Extension\n')
            data = prefix + mark
        if digest(data) != fixed:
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


def peak_memory():
    try:
        return int(Path('/sys/fs/cgroup/memory.peak').read_text())
    except (OSError, ValueError):
        return None


def run(seed):
    try:
        integrity()
    except (ValueError, OSError, SyntaxError) as exc:
        print('integration failure', exc)
        return False
    start = time.monotonic()
    rows = []
    worst_fp = 0
    misses = 0
    with subprocess.Popen([sys.executable,'-I',str(Path(__file__).with_name('worker.py'))],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            for i in range(len(PROTOCOLS)):
                results = []
                for j in range(24 if i < 4 else COUNT):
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
                    misses += int(max(row[:3]) == 1.)
                    results.append(row)
                rows.append(np.mean(results,axis=0))
                print('%02d'%(i+1), rows[-1],flush=True)
        finally:
            p.kill()
    pool = np.mean(rows,axis=0)
    print('pool', pool, 'max', np.max(rows,axis=0), 'fp', worst_fp)
    print('failed regimes', (rows>WORST).any(1).sum(), 'by axis', (rows>WORST).sum(0))
    print('multiple axes', ((rows>WORST).sum(1)>=2).sum(), 'complete misses', misses)
    print('seconds', time.monotonic()-start,'peak',peak_memory())
    return bool((pool<=LIMIT).all() and (rows<=WORST).all() and worst_fp<=.02 and misses==0)


if __name__=='__main__':
    print('reward',int(run(int(sys.argv[1]) if len(sys.argv)>1 else 911763)))
