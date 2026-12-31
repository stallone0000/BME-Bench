import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path('/workspace')
TESTS = Path(__file__).resolve().parent
SEED = 1729
N = 6
POOLED = np.array([.229, .0265, .044, .083, .0375])
WORST = np.array([.279, .0307, .049, .090, .0435])


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def load(root, i, n):
    path = root / f'{i}-{n}.bin'
    check(path.is_file() and not path.is_symlink(), 'missing features')
    stride = 2*n*n*4
    check(path.stat().st_size in range(2*stride,9*stride,stride), 'invalid size')
    f = np.fromfile(path, np.float32, count=16*n*n).reshape(2,-1,n,n)
    check(np.isfinite(f).all() and np.abs(f).max() <= 128, 'invalid features')
    return torch.from_numpy(f)


def evaluate(seed):
    data = [case(seed,i,j) for i in range(len(PROTOCOLS)) for j in range(N)]
    rows = []
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for i, (scan, _) in enumerate(data):
            np.savez(root / f'{i}.npz', **scan)
        subprocess.run([sys.executable, '-IB', str(TESTS/'encode.py'), temp, str(len(data))],
                       check=True, timeout=480)
        for i, (scan, truth) in enumerate(data):
            f = [load(root, i, n) for n in (48,96)]
            out = register(f, scan['marks']).astype(np.float64)
            check(np.isfinite(out).all(), 'invalid warp')
            rows.append(metrics(scan,truth,out))
    rows = np.array(rows)
    check(np.isfinite(rows).all(), 'invalid metrics')
    groups = rows[:,:5].reshape(len(PROTOCOLS),N,5).mean(axis=1)
    pooled = groups.mean(0)
    print('regimes',groups.tolist())
    print('pooled',pooled.tolist())
    print('worst',groups.max(0).tolist())
    print('range',rows[:,5].min(),rows[:,6].max())
    return (np.all(pooled <= POOLED) and np.all(groups <= WORST)
            and rows[:,5].min() >= .39 and rows[:,6].max() <= 17.)


if __name__ == '__main__':
    for line in (TESTS/'manifest').read_text().splitlines():
        digest, name = line.split()
        path = ROOT/name
        check(path.is_file() and not path.is_symlink(), 'missing module')
        changed = hashlib.sha256(path.read_bytes()).hexdigest() != digest
        check(changed == (name == 'models/lku2d.py'), 'edit FeatureBank and preserve backend')
    sys.path[:0] = [str(TESTS), str(ROOT)]
    import torch
    from solver.diffeo import register
    from phantom import case, metrics, PROTOCOLS
    torch.set_num_threads(1)
    torch.manual_seed(0)
    sys.exit(0 if evaluate(SEED) else 1)
