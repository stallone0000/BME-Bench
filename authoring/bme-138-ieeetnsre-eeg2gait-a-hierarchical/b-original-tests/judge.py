import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import ModuleType
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from phantom import REGIMES, generate

START = time.monotonic()
torch.manual_seed(0)
torch.set_num_threads(1)
POOL = np.array([.400,.0785,.298,5.34,3.57])
WORST = np.array([.507,.100,.370,6.65,4.25])
HASH = dict(graph='671d2841acd7d29c069a70cec5a3219594b0b86bb77dfb48ee7f0e4c6156a606',
            trajectory='ed2c099f462704efac7912d1527dcade9986e02c4779312d71d964e55d0e02b4')
CASES = 4
LENGTH = 1100

def checked(name):
    path = Path('/workspace')/(name+'.py')
    front,tail = path.read_text().split('        # BEGIN EDIT\n')
    body,tail = tail.split('        # END EDIT')
    if hashlib.sha256((front+tail).encode()).hexdigest()!=HASH[name]:
        raise ValueError('changed fixed code in '+name)
    if any(line.strip() and not line.startswith('        ') for line in body.splitlines()):
        raise ValueError('keep edits inside method')
    # Only execute the protected portion in the scoring process.
    trusted = ModuleType(name)
    exec(front+'        pass\n'+tail, trusted.__dict__)
    ast.parse(front+body+tail)
    return trusted,front+body+tail

def stage(name,source,batches,widths):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for k,code in source.items():
            (root/(k+'.py')).write_text(code)
        for i,args in enumerate(batches):
            np.savez(root/f'{i}.npz',*args)
        subprocess.run([sys.executable,'-IB',str(Path(__file__).with_name('worker.py')),name,
                        str(len(batches))],cwd=root,check=True,stdin=subprocess.DEVNULL)
        def get(i,key,width):
            path = root/f'{i}-{key}.npy'
            if path.stat().st_size > LENGTH*width*8+1024:
                raise ValueError('bad output size')
            a = np.load(path,allow_pickle=False)
            if a.shape!=(LENGTH,width) or a.dtype!=np.float64 or not np.isfinite(a).all():
                raise ValueError('invalid result')
            return a
        return [tuple(get(i,k,w) for k,w in widths.items()) for i in range(len(batches))]

def evaluate(seed):
    graph,code1 = checked('graph')
    trajectory,code2 = checked('trajectory')
    seeds = np.random.SeedSequence(seed).spawn(len(REGIMES)*CASES)
    trials = [generate(r,seeds[3*r+j if j<3 else 3*len(REGIMES)+r],LENGTH)
              for r in range(len(REGIMES)) for j in range(CASES)]
    front = stage('restore',dict(graph=code1,trajectory=code2),
                  [args[:-1] for args,_ in trials],dict(z=12,d=2))
    inputs = []
    for ((_,xyz,lead,*_,atlas),_), (z,d) in zip(trials,front):
        if max(abs(z).max(),abs(d).max())>1e4:
            raise ValueError('nonphysical input')
        tokens = graph.SensorGraph(xyz,lead).encode(z@lead.T)
        inputs.append((tokens,xyz,lead,atlas))
    output = stage('decode',dict(graph=code1,trajectory=code2),inputs,dict(a=6))
    loss = trajectory.Trajectory()
    values,peaks = [],[]
    for ((args,(p,clean,y)),(z,d),(a,)) in zip(trials,front,output):
        v = np.diff(a,axis=0)*100
        peaks.append([abs(z).max(),abs(d).max(),abs(a).max(),abs(v).max()])
        pred,target = [torch.tensor(x.T,dtype=torch.float32) for x in (a,y)]
        metrics = [np.mean((d-p)**2)**.5, np.mean((z@args[2].T-clean)**2)**.5,
                   abs(a-y).mean(), np.mean((v-100*np.diff(y,axis=0))**2)**.5,
                   (loss(pred,target)-loss(target,target)).item()]
        values.append(metrics)
    regimes = np.array(values).reshape(len(REGIMES),CASES,5).mean(axis=1)
    pooled = regimes.mean(axis=0)
    maxima = np.max(peaks,axis=0)
    valid = bool(np.all(maxima<=[1.6,5.,95.,700.]))
    ok = bool(valid and np.all(pooled<=POOL) and np.all(regimes<=WORST))
    print(json.dumps(dict(regimes=regimes.tolist(),pooled=pooled.tolist(),
                          maxima=maxima.tolist(),physical=valid,passed=ok)),flush=True)
    return ok

if __name__=='__main__':
    result = evaluate(int(sys.argv[1]) if len(sys.argv)>1 else 8127403)
    print('Time',round(time.monotonic()-START,3),flush=True)
    sys.exit(0 if result else 1)
