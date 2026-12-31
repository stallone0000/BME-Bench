import io
import sys
import subprocess
import time
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from phantom import panel, SETTINGS

BASE = Path('/workspace/lib')
PREFIX = (BASE/'model.py').read_bytes().split(b'# Editable encoder below\n')[0]
KERNEL = (BASE/'mmd.py').read_bytes()
assert hashlib.sha256(PREFIX + KERNEL).hexdigest() == '2dff58d8b10a24b434ab53deaf5a4b8d1305c8ddf01a8b0da23a6ab45f81c2c4'
exec(PREFIX)
exec(KERNEL)
engine = Dynamics()
loss = MMDLoss()
N = 32
LIMIT = np.array([.0254, .00313, .01755, .001215, .00117])
CAP = np.array([.02905, .00354, .0217, .001405, .00135])
SEED = 769402173

# Only input arrays go to the isolated encoder process.
WORKER = """
import sys, numpy as np, torch, io
sys.path.insert(0, '/workspace')
from lib.model import Encoder
torch.set_num_threads(2)
np.random.seed(0)
torch.manual_seed(0)
stream = sys.stdout.buffer
sys.stdout = sys.stderr
while True:
    if not sys.stdin.buffer.read(1):
        break
    args = []
    for _ in range(5):
        size = int.from_bytes(sys.stdin.buffer.read(8), "little")
        args.append(np.load(io.BytesIO(sys.stdin.buffer.read(size)), allow_pickle=False))
    A = Encoder().encode(*args)
    if type(A) is not np.ndarray or A.dtype != np.float64 or A.shape != (len(args[-1]),5,5):
        raise ValueError('encoder output')
    stream.write(A.tobytes())
    stream.flush()
"""


def scores(A, truth):
    x, W, mid, target = truth
    q, k, d = x.shape
    if not (np.isfinite(A).all() and (A[:, 0] == 0).all()
            and np.max(np.linalg.norm(A, axis=(1, 2))) <= 2.):
        raise ValueError('generator invariant')
    ops = torch.from_numpy(np.concatenate([A, target]))
    z = torch.from_numpy(np.tile(x, (2, 1, 1)))
    # Use the same operator for every cell of a given maturity.
    B = ops.repeat_interleave(k, dim=0)
    states = z.reshape(-1, 1, d)
    t0 = torch.zeros((len(B), 1, 1), dtype=torch.float64)
    ts = t0 + torch.tensor([.62, 1.18, 1.76], dtype=torch.float64)[None, :, None]
    out = engine.decode_trajectory(B[:, None], states, t0, ts)
    out = out.view(2, q, k, 3, d, 2)
    est, ref = out[..., 0]
    w1 = []
    for p, y in zip(est[:, :, 0], ref[:, :, 0]):
        cost = cdist(p, y)
        w1.append(cost[linear_sum_assignment(cost)].mean())
    mmd = loss(est[:, :, 2], ref[:, :, 2]).item()
    v = out[:, mid, :, 1, :, 1]
    velocity = (v[0]-v[1]).square().mean().sqrt().item()
    C, _ = engine.contributions(states, B, torch.from_numpy(W))
    C = C.view(2, q*k, 14, 14)[:, :, ~torch.eye(14, dtype=torch.bool)]
    signed = torch.stack([C, -C]).clamp_min(0)
    diff = signed[:, 0] - signed[:, 1]
    excess = diff.clamp_min(0).square().mean().sqrt().item()
    miss = (-diff).clamp_min(0).square().mean().sqrt().item()
    return np.array([np.mean(w1), mmd, velocity, excess, miss])


def run():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    tic = time.monotonic()
    rows = []
    with subprocess.Popen([sys.executable, '-I', '-B', '-c', WORKER],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            for i, setting in enumerate(SETTINGS):
                errors = []
                for j in range(N):
                    data, truth = panel(np.random.default_rng([SEED, i, j]), setting)
                    proc.stdin.write(b'X')
                    for a in data:
                        block = io.BytesIO()
                        np.save(block, a, allow_pickle=False)
                        proc.stdin.write(block.tell().to_bytes(8, "little"))
                        proc.stdin.write(block.getbuffer())
                    proc.stdin.flush()
                    n = len(data[-1])
                    raw = proc.stdout.read(n*25*8)
                    errors.append(scores(np.frombuffer(raw, np.float64).reshape(n, 5, 5), truth))
                rows.append(np.mean(errors, axis=0))
                print('row', i, *rows[-1], flush=True)
            proc.stdin.close()
            if proc.wait(timeout=15):
                raise ValueError('worker failed')
        finally:
            if proc.poll() is None:
                proc.kill()
    pooled = np.mean(rows, axis=0)
    print('pooled', *pooled)
    print('elapsed', time.monotonic()-tic)
    print('failed', np.sum(rows > CAP, axis=0))
    return np.all(rows <= CAP) and np.all(pooled <= LIMIT)


if __name__ == '__main__':
    sys.exit(0 if run() else 1)
