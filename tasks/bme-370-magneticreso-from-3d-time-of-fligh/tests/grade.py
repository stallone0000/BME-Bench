import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from structural import _ssim_loss, torch

torch.set_num_threads(1)
from phantom import sample, encode, PROTOCOLS

LIMIT = np.array([0.098, 0.305, 0.00412, 0.169, 0.071, 0.206])
MAX = np.array([0.119, 0.370, 0.00500, 0.220, 0.089, 0.291])
ROOT = Path(__file__).parent


def score(scan, truth, out):
    if (
        out.shape != truth.shape
        or out.dtype != np.complex64
        or not np.isfinite(out).all()
        or abs(out).max() > 2
    ):
        raise ValueError("invalid reconstruction")
    if abs(out[:, [0, -1]]).max() > 1e-6:
        raise ValueError("signal outside readout support")
    a, b = abs(truth.astype("complex128")), abs(out.astype("complex128"))
    peak = a.max(0)
    v = peak >= 0.12
    weak = (peak >= 0.045) & ~v
    bg = peak < 0.045

    def rel(x, y):
        return np.linalg.norm(x - y) / np.linalg.norm(x)

    proj = v.any(-1)
    mip = rel(a.max(-1)[:, proj], b.max(-1)[:, proj])
    distal = rel(a[:, weak], b[:, weak])
    leakage = np.sqrt(np.mean((b[:, bg] - a[:, bg]) ** 2))
    temporal = rel(np.diff(a[:, v], axis=0), np.diff(b[:, v], axis=0))
    m = scan["mask"][:, None, None]

    def physical(x):
        return encode(x.astype("complex128"), scan["maps"]) * m

    dc = rel(physical(truth), physical(out))
    pred, ref = [torch.from_numpy(v.max(-1)[:, None]) for v in (b, a)]
    structural = float(_ssim_loss(pred, ref, ref.max()).clamp_min(0).sqrt())
    return np.array([mip, distal, leakage, temporal, dc, structural])


def run(seed, n):
    np.set_printoptions(linewidth=160, precision=8, floatmode="fixed")
    physics = Path("/workspace/physics.py")
    if (
        hashlib.sha256(physics.read_bytes()).hexdigest()
        != "64450ed5458b5907b27905cf6fa29d6bf96802930bfb7426458b42c2844fa06f"
    ):
        raise ValueError("modified physics")
    start = time.monotonic()
    digest = hashlib.sha256()
    scores = []
    with (
        tempfile.TemporaryDirectory() as d,
        subprocess.Popen(
            [sys.executable, "-I", str(ROOT / "worker.py")],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc,
    ):
        for i in range(len(PROTOCOLS)):
            cases = []
            for rep in range(n):
                scan, ref = sample(i, seed + 100 * i + rep)
                np.savez(d + "/input.npz", **scan)
                print(d, file=proc.stdin, flush=True)
                if proc.stdout.readline().strip() != "done":
                    raise ValueError("worker")
                file = Path(d) / "out.npy"
                if file.stat().st_size > ref.nbytes + 4096:
                    raise ValueError("output size")
                out = np.load(file, allow_pickle=False)
                file.unlink()
                cases.append(score(scan, ref, out))
                digest.update(out.tobytes())
            row = np.mean(cases, 0)
            print("%02d" % i, row, "fail", np.flatnonzero(row > MAX), flush=True)
            scores.append(row)
        proc.stdin.close()
        if proc.wait():
            raise ValueError("worker exit")
    avg = np.mean(scores, 0)
    print("reconstruction digest", digest.hexdigest())
    print(
        "avg",
        avg,
        "worst",
        np.max(scores, 0),
        "seconds",
        round(time.monotonic() - start, 2),
    )
    return bool(np.all(avg <= LIMIT) and np.all(scores <= MAX))


if __name__ == "__main__":
    sys.exit(0 if run(31000, 8) else 1)
