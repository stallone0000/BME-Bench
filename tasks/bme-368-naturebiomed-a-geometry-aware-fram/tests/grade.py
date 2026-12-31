import io
import hashlib, struct, sys, subprocess, time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from phantom import epoch, REGIMES
from metrics import losses, norm
from threadpoolctl import threadpool_limits

threadpool_limits(limits=1)

base = Path("/workspace/utils")


def digest(name):
    return hashlib.sha256((base / name).read_bytes()).hexdigest()


if (
    digest("simulation.py")
    == "45db5613151df755ad3687adc8e84fcd8d63b720b93b67d82c8aa4694807f7c8"
):
    sys.exit("Required preparation module unchanged")
source = (base / "inverse.py").read_bytes()
if (
    hashlib.sha256(source).hexdigest()
    != "9f414bd30b5d6a080d0e2110fc76383a0022e88cf5a0908532aefd48c71bf9c8"
):
    sys.exit("Fixed reconstruction engine changed")
exec(compile(source, "inverse.py", "exec"))
POOL = np.array([0.350, 0.449, 0.172, 0.212, 0.103])
LIMIT = np.array([0.433, 0.526, 0.192, 0.255, 0.128])


def trial(proc, sample):
    y, K, pos, lam, U = sample
    c, t = y.shape
    proc.stdin.write(b"*")
    for a in sample:
        buf = io.BytesIO()
        np.save(buf, a, allow_pickle=False)
        proc.stdin.write(struct.pack("<I", buf.tell()) + buf.getvalue())
    proc.stdin.flush()
    (r,) = struct.unpack("<I", proc.stdout.read(4))
    if not 1 <= r <= lam.size:
        raise ValueError("rank")

    def receive(n, m):
        a = np.frombuffer(proc.stdout.read(n * m * 8), dtype="<f8").reshape(n, m)
        if not np.isfinite(a).all() or np.max(np.abs(a)) > 1e5:
            raise ValueError("range")
        return a

    clean, w, f = receive(c, t // 2), receive(c, c), receive(lam.size, r)
    x, _ = process_evoked_sim(
        SimpleNamespace(nave=1, data=clean),
        w,
        f,
        *lam,
        *U,
        [dict(vertno=np.arange(U.shape[1]))] * 2,
        K,
    )
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 60:
        raise ValueError("current")
    if norm(K @ x) > 1.8 * norm(y[:, t // 2 :]):
        raise ValueError("excess gain")
    return x


def main(seed=31824, n=112):
    start = time.monotonic()
    scores = []
    proc = subprocess.Popen(
        [sys.executable, "-I", "-B", "-u", str(Path(__file__).with_name("worker.py"))],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd="/workspace",
    )
    try:
        for i in range(len(REGIMES)):
            row = []
            for j in range(n):
                sd = np.random.SeedSequence([seed, i, j])
                np.random.seed(sd.generate_state(1)[0])
                sample, x = epoch(np.random.default_rng(sd.spawn(1)[0]), i)
                row.append(losses(sample, x, trial(proc, sample)))
            scores.append(np.mean(row, axis=0))
            print("%02d" % i, *["%.7f" % v for v in scores[-1]], flush=True)
        proc.stdin.close()
        if proc.wait(timeout=8):
            raise ValueError("worker")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    pooled = np.mean(scores, axis=0)
    print("pool", *["%.7f" % v for v in pooled])
    print("worst", *["%.7f" % v for v in np.max(scores, axis=0)])
    print("elapsed", round(time.monotonic() - start, 3))
    return np.all(pooled <= POOL) and np.all(scores <= LIMIT)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
