"""Offline admission replay. No target data is passed to the worker."""
import os
import sys
import time
import traceback
import subprocess
import resource
import numpy as np
from scipy.signal import resample
sys.path.insert(0,os.path.dirname(__file__))
from phantom import admission, REGIMES, fragments
from pathlib import Path
from hashlib import sha256
import types
for name, expected in {'audit.py': '9d4a3ee2ac35bac603e472b57cb6744f0100cfbf9cb3864500f828591da65194', 'replay.py': '610593dcb409054c2ed86c37c29ce08e239fd10ceddf55ccbdbabf0257fee6be'}.items():
    path = Path('/workspace') / name
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"fixed archive source changed: {name}")
    if name == "audit.py":
        audit = types.ModuleType("audit")
        exec(compile(content,str(path),"exec"),audit.__dict__)
Archive, strata = audit.Archive, audit.strata

POOL = np.array([.0815, .1125, .177, .00875, .132])
LIMIT = np.array([.0995, .142, .225, .011, .160])
SEED = 310271
CASES = 9
ROI = slice(150,2850)

def norm(x):
    return (x-x[ROI].mean()) / x[ROI].std()


def distance(a,b):
    return np.minimum(10,np.min(abs(a[:,None]-b),axis=1)).mean()


def rms(x):
    return np.sqrt(np.mean(x*x))


def scores(answer,target,groups):
    rows = []
    work, ref = Archive(answer), Archive(target)
    for group in groups:
        chosen, n = work.medoid_window(group)
        assert n == len(group)
        _, beat, rate = work.middle_beat(chosen)
        for k in group:
            _, best, bpm = ref.middle_beat(k)
            panel = rms(resample(beat,80)-resample(best,80))+abs(rate/bpm-1)
            x,p = answer[k]
            y,q = target[k]
            a, b = norm(x)[ROI], norm(y)[ROI]
            rows.append([rms(a-b),rms(np.diff(a-b))/rms(np.diff(b)),
                         .5*(distance(p,q)+distance(q,p)),
                         rms(work.window_median_beat(k)-ref.window_median_beat(k)),panel])
    return np.mean(rows,axis=0)


def read(pipe,shape):
    size = int(np.prod(shape))*8
    raw = pipe.read(size)
    if len(raw)!=size:
        raise ValueError('worker output incomplete')
    return np.frombuffer(raw,dtype=np.float64).reshape(shape)


def run(seed):
    start = time.monotonic()
    table = []
    proc = subprocess.Popen([sys.executable,'-I','-B','/workspace/replay.py'],
                            stdout=subprocess.PIPE,stdin=subprocess.PIPE,cwd='/workspace')
    try:
        for i in range(len(REGIMES)):
            values = []
            for j in range(CASES):
                log, inputs, target = admission(seed,i,j)
                groups = strata(log)
                # Input ledger and reference-free waveform blocks.
                proc.stdin.write(fragments(log,seed,i,j).to_json(orient="split",date_format='iso').encode()+b'\n')
                proc.stdin.flush()
                ids = read(proc.stdout,(4,6))
                if not np.array_equal(ids,groups):
                    raise ValueError("incorrect clinical linkage")
                result = {}
                for k in ids.astype(int).ravel():
                    proc.stdin.write(inputs[k].tobytes())
                    proc.stdin.flush()
                    out = read(proc.stdout,(3101,))
                    if not np.isfinite(out).all() or not (4<=out[3000]<=100):
                        raise ValueError("invalid output")
                    x = out[:3000]
                    p = out[3001:3001+int(out[3000])]
                    if not (np.max(abs(x))<=1e5 and x[ROI].std()>1e-8
                            and np.array_equal(p,p.astype(int)) and 150<=p[0] and p[-1]<2850
                            and np.all(np.diff(p)>=30) and np.all(np.diff(p)<=200)
                            and all(np.ptp(x[a:b])>1e-9 for a,b in zip(p.astype(int),p.astype(int)[1:]))):
                        raise ValueError("unusable cycle or invalid clock")
                    result[k] = x,p.astype(int)
                values.append(scores(result,target,groups))
            row = np.mean(values,axis=0)
            table.append(row)
            print(i,*['%.7f'%a for a in row],flush=True)
        proc.stdin.close()
        if proc.wait()!=0:
            raise RuntimeError("worker failed")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    table = np.array(table)
    avg = table.mean(axis=0)
    print('pool',*['%.8f'%a for a in avg])
    failed = (table>LIMIT).sum(axis=1)
    print("failed by regime",failed.tolist(),"pooled", (avg>POOL).tolist())
    print("seconds %.2f"%(time.monotonic()-start),"peak KiB parent, worker",
          *[resource.getrusage(i).ru_maxrss for i in [0,-1]])
    return np.isfinite(table).all() and not failed.any() and np.all(avg<=POOL)


if __name__=='__main__':
    try:
        ok = run(SEED)
    except Exception:
        traceback.print_exc()
        ok = False
    print("reward",float(ok))
    sys.exit(0 if ok else 1)
