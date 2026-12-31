import hashlib
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from phantom import subject, REGIMES

SEED = 1003361550
REPS = 4
POOL = np.array([0.0665, 0.064, 0.115, 0.091, 0.026])
CAP = np.array([0.0796, 0.071, 0.133, 0.104, 0.0299])


def check_sources():
    root = Path('/workspace')
    for item in (here/'sources').read_text().splitlines():
        expected, path = item.split()
        raw = (root/path).read_bytes()
        if path in ('recipes/features.py','outputs/filters.py'):
            raw, marker, extension = raw.partition(b'# Extension point\n')
            if not marker:
                raise ValueError(path)
        if hashlib.sha256(raw).hexdigest()!=expected:
            raise ValueError(path)


def sums(y, out):
    u, pose = out.transpose(1,0,2)
    if not np.isfinite(out).all():
        raise ValueError("non-finite")
    if (u.min() < -1e-9 or u.max() > 1+1e-9 or u.sum(1).max()>2.6+1e-9
            or abs(np.diff(u,axis=0,prepend=0)).max()>.20+1e-9):
        raise ValueError("drive safety")
    w = np.exp(-np.arange(2,-1,-1,dtype=float)**2/2)
    ref = sum(w[2-k]*np.pad(u,((k,0),(0,0)))[:len(u)] for k in range(3))
    ref /= np.cumsum(w[::-1])[np.minimum(np.arange(len(u)),2),None]
    if abs(ref-pose).max()>1e-9:
        raise ValueError("servo mismatch")
    d = abs(np.diff(y,axis=0,prepend=0))>1e-9
    age = np.arange(len(y))[:,None]
    stable = age-np.maximum.accumulate(np.where(d,age,-5),axis=0)>=4
    active = stable & (y>0)
    err = (pose-y)**2
    speed = np.diff(pose,axis=0,prepend=0)**2
    dy = np.diff(y,axis=0,prepend=0)
    # Weight small flexions to keep long stretches of zero from
    # drowning out errors near the opening/closing boundary.
    low_weight = (y==0).astype(float) + 8*((y>0)&(y<=.25))
    return np.array([[err[active].sum(),active.sum()],
                     [(err*low_weight).sum(),low_weight.sum()],
                     [err[dy>1e-9].sum(),(dy>1e-9).sum()],
                     [err[dy< -1e-9].sum(),(dy< -1e-9).sum()],
                     [speed[active].sum(),active.sum()]])


def evaluate(p,seed):
    groups = []
    digest = hashlib.sha256()
    start = time.monotonic()
    for g in range(len(REGIMES)):
        total = np.zeros((5,2))
        for j in range(REPS):
            mains,cal,guide,live,y = subject(seed,g,j)
            p.stdin.write(f"{mains} {len(cal)} {len(y)}\n".encode())
            p.stdin.write(guide.astype('<f8').tobytes())
            p.stdin.write(cal.tobytes())
            out = np.empty((len(y),2,4))
            for i,frame in enumerate(live):
                p.stdin.write(frame.tobytes())
                p.stdin.flush()
                out[i] = np.frombuffer(p.stdout.read(64),'<f8').reshape(2,4)
            total += sums(y,out)
            digest.update(out.tobytes())
        groups.append(total)
        print('group',g,metrics(total),round(time.monotonic()-start,2),flush=True)
    result = metrics(np.sum(groups,axis=0))
    worst = np.max([metrics(x) for x in groups],axis=0)
    print('trajectory',digest.hexdigest(),flush=True)
    print('pooled',result,'worst',worst,flush=True)
    steady = sum(metrics(x)[4] <= .02785 for x in groups)
    return bool((result<=POOL).all() and (worst<=CAP).all() and steady >= 11)


def metrics(total):
    return np.sqrt(total[:,0]/total[:,1])


if __name__ == '__main__':
    check_sources()
    with subprocess.Popen([sys.executable,'-I','-B',str(here/'worker.py')],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            passed = evaluate(proc,SEED)
        finally:
            proc.stdin.close()
            proc.wait(timeout=10)
    reward = float(passed and proc.returncode==0)
    print("reward",reward)
    Path('/logs/verifier/reward.txt').write_text(str(reward)+'\n')
