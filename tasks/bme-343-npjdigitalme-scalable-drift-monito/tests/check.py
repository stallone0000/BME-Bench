import sys
import time
import hashlib
import resource
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path('/workspace')
TESTS = Path(__file__).parent
sys.path[:0] = [str(TESTS), str(ROOT)]
POOL = np.array([.0535, .0775, .67, .01445, .0367])
LIMIT = np.array([.064, .159, .96, .145, .0615])
BUSY = np.array([.055, .145, .79, .145, .0615])
SEED = 733109


def integrity():
    for line in (TESTS/'manifest').read_text().splitlines():
        digest, path = line.split()
        f = ROOT/path
        if f.is_symlink() or not f.is_file():
            raise ValueError(path)
        data = f.read_bytes()
        if path in ('drift/tabular.py', 'drift/unify.py'):
            data, marker, tail = data.partition(b'# --- extension ---')
            if not marker:
                raise ValueError('missing extension marker')
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('changed framework: '+path)


def evaluate(process, seed, site):
    import audit
    from phantom import network
    x, y, p, batches = network(seed, site)
    d, b, k = p.shape
    stats = audit.calibrate(x[0])
    send = process.stdin.write
    send(f'{b} {len(x[0])} {d}\n'.encode())
    for a in (x, y, stats.values):
        send(a.astype('<f8').tobytes())
    records = []
    for batch in batches:
        send(f'{batch.shape[1]}\n'.encode())
        send(batch.astype('<f8').tobytes())
        process.stdin.flush()
        o = np.frombuffer(process.stdout.read(b*9*8), dtype='<f8').reshape(b,9)
        if (not np.isfinite(o).all() or (o < 0).any() or (o > 1).any() or
                (abs(o[:, :7].sum(1)-1) > 1e-7).any() or (o[:, 7] > o[:, 8]).any()):
            raise ValueError("invalid monitor record")
        records.append(o)
    q = np.array(records)
    est = q[:, :, :7] / q[:, :, :7].sum(2, keepdims=True)
    joint = np.concatenate([p, est]).reshape(-1, k)
    truth, pred = np.split(audit.performance(joint, audit.ranks(x, y)), 2)
    shift, fit = np.split(audit.drift(joint, x[:, :128], stats), 2)
    lo, hi = q[:, :, 7:].reshape(-1, 2).T
    if ((lo > pred.mean(1)+1e-10) | (hi < pred.mean(1)-1e-10)).any():
        raise ValueError("incoherent audit interval")
    v = truth.mean(1)
    interval = hi-lo + 10*(np.maximum(lo-v, 0)+np.maximum(v-hi, 0))
    jump = np.abs(np.diff(p, axis=0, prepend=np.eye(k)[0][None,None,:].repeat(b,1))).sum(2) >= .50
    onset = jump.copy()
    onset[1:] |= jump[:-1]
    onset[2:] |= jump[:-2]
    losses = [(est-p)**2, (est[onset]-p[onset])**2, (shift-fit)**2, (truth-pred)**2, interval]
    return np.array([(a.sum(), a.size) for a in losses]), sum(z.shape[1] for z in batches)


def metrics(sums):
    values = sums[...,0] / sums[...,1]
    values[..., :4] = np.sqrt(values[..., :4])
    return values


def main(seed=SEED):
    start = time.monotonic()
    integrity()
    results, local = [], []
    with subprocess.Popen([sys.executable, '-I', '-c',
                           "import sys;sys.path.insert(0,'/workspace');from service import run;run()"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            for site in range(12):
                result, volume = evaluate(child, seed, site)
                raw = metrics(result)
                print(site, *raw, volume, flush=True)
                costs = raw.copy()
                costs[1] += raw[0]
                costs[3] += 2*raw[4]
                local.append(costs / (BUSY if volume >= 1800 else LIMIT))
                results.append(result)
        finally:
            child.stdin.close()
            if child.wait(timeout=10):
                raise RuntimeError('monitor failed')
    vals = metrics(np.array(results))
    pool = metrics(np.sum(results, axis=0))
    print('pool', *pool)
    print('max', *vals.max(0))
    print('worst_fraction', *np.max(local, axis=0))
    print('seconds', round(time.monotonic()-start, 3), 'peak RSS KiB parent + child',
          *(resource.getrusage(i).ru_maxrss for i in (0,-1)))
    return bool((np.array(local) <= 1).all() and (pool <= POOL).all())


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
