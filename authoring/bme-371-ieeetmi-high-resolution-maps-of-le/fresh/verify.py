from pathlib import Path
import hashlib
import sys
import io
import subprocess
import json

import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
from phantom import generate, PROFILES
from score import score

POOL = np.array([0.067, 0.0263, 0.00987, 0.0072, 0.167])
WORST = np.array([0.077, 0.0300, 0.0113, 0.009, 0.192])


def evaluate(proc, c):
    data = io.BytesIO()
    np.savez(data, **c)
    proc.stdin.write(data.tell().to_bytes(4, "little"))
    proc.stdin.write(data.getbuffer())
    proc.stdin.flush()
    n, m = len(c["points"]), len(c["faces"])
    out = {}
    for key, shape in dict(
        x=(20, n, 3), strain=(20, m, 3, 3), distance=(20, m)
    ).items():
        buf = proc.stdout.read(8 * int(np.prod(shape)))
        out[key] = np.frombuffer(buf, dtype="<f8").reshape(shape)
    return out


def run(seed):
    for line in (root / "fixed.sha256").read_text().splitlines():
        digest, name = line.split()
        if (
            hashlib.sha256((Path("/workspace") / name).read_bytes()).hexdigest()
            != digest
        ):
            raise ValueError(f"Changed fixed module {name}")
    results = []
    with subprocess.Popen(
        [sys.executable, "-I", "-B", str(root / "worker.py")],
        cwd="/workspace",
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:
        for j in range(len(PROFILES)):
            cases = []
            for i in range(20):
                c, t = generate(seed, j, i)
                cases.append(score(c, t, evaluate(proc, c)))
            results.append(np.mean(cases, axis=0))
            print(j, results[-1], flush=True)
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait() != 0:
            raise RuntimeError("worker")
    pool = np.mean(results, axis=0)
    worst = np.max(results, axis=0)
    ok = bool(np.all(pool <= POOL) and np.all(worst <= WORST))
    print(
        json.dumps(
            dict(
                regimes=np.asarray(results).tolist(),
                pool=pool.tolist(),
                worst=worst.tolist(),
                ok=ok,
            )
        )
    )
    return ok


if __name__ == "__main__":
    sys.exit(0 if run(3305100845) else 1)
