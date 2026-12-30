import hashlib
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from camera import CASES, film
WORK = Path('/workspace')
CORE = 'b3b6d7f6e160b764532d605752cce9f8f23790285ae5c21b38f1b81916033c1d'
if hashlib.sha256((WORK/'core.py').read_bytes()).hexdigest() != CORE:
    raise ValueError('firmware has changed')
ns = {}
exec(compile((WORK/'core.py').read_bytes(),'core.py','exec'),ns)
torch.manual_seed(0)
torch.set_num_threads(1)
readout = ns['Readout']().double()
POOL = np.array([.341,.138,.071,1.12,.220])
WORST = np.array([.373,.165,.112,1.40,.294])

def start(stage):
    return subprocess.Popen([sys.executable,'-IB',str(HERE/'worker.py'),stage],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd='/')

def stream(worker, inputs, size):
    worker.stdin.write(b'R')
    rows = np.empty((len(inputs),size))
    for row,x in zip(rows,inputs):
        worker.stdin.write(b'F'+x.astype('<f8',copy=False).tobytes())
        worker.stdin.flush()
        data = worker.stdout.read(8*size)
        if len(data) != 8*size:
            raise ValueError('incomplete model output')
        row[:] = np.frombuffer(data,dtype='<f8')
    if not np.isfinite(rows).all():
        raise ValueError('nonfinite output')
    return rows

def measure(i,j,head,tracker):
    frames, pulse, rate, artifact, gaps = film(i,j)
    logits = stream(head,frames,64).reshape(-1,8,8)
    if np.abs(logits).max()>40:
        raise ValueError('logit range')
    features,weights = readout(torch.from_numpy(frames),torch.from_numpy(logits))
    peak = weights.max().item()
    if peak > .16 + 1e-10:
        raise ValueError('regional weight limit')
    z,b = stream(tracker,features.numpy(),2).T
    if np.any(abs(z)>3) or np.any((b<45)|(b>150)):
        raise ValueError('telemetry range')
    ix = np.arange(120,len(frames)-6)
    live = ix[~gaps[ix]]
    leak = (weights.numpy()[live]*artifact[live]**2).sum((1,2))
    err = z[6:] - pulse[:-6]
    return [leak,err[ix]**2,(err[ix]-err[ix-1])**2,
            abs(b[ix+6]-rate[ix]),err[ix[gaps[ix]]]**2],peak

def aggregate(records):
    return np.array([np.mean(np.concatenate(xs))**p for xs,p in
                     zip(zip(*records),(.5,.5,.5,1,.5))])

def verify():
    t0 = time.monotonic()
    head,tracker = start('spatial'),start('temporal')
    rows,records = [],[]
    peak = 0.
    try:
        for i in range(len(CASES)):
            items = []
            for j in range(2):
                item,w = measure(i,j,head,tracker)
                items.append(item)
                peak=max(peak,w)
            records.extend(items)
            rows.append(aggregate(items))
            print('family',i+1,*['%.9f'%x for x in rows[-1]],flush=True)
    finally:
        for worker in (head,tracker):
            worker.stdin.close()
            worker.wait(timeout=10)
    pool = aggregate(records)
    worst = np.max(rows,axis=0)
    for label,v in [('pool',pool),('worst',worst)]:
        print(label,*['%.9f'%x for x in v])
    print('peak',peak,'elapsed',round(time.monotonic()-t0,3),
          'maxrss_KiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return (head.returncode == tracker.returncode == 0 and
            (pool<=POOL).all() and (worst<=WORST).all())

if __name__=='__main__':
    sys.exit(0 if verify() else 1)
