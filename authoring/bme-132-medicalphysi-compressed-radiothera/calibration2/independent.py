import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from anatomy import REGIMES, phantom

SEED = 64123797
POOL = np.array([0.0328, 0.0101, 0.00324, 0.000505, 0.0466, 0.402])
MAXIMUM = np.array([0.0406, 0.01295, 0.0041, 0.000700, 0.0635, 0.438])
NAMES = ["kernel", "fields", "sensitivity", "plan", "target", "burden"]
# Immutable, public portions of both modules are also the trusted reference operators.
DIGESTS = {
    "optimization": "9e38ee5506f6730cf557e0958adf383518ef20f3495e04060f994097f932f1a7",
    "factors": "474f6111857028541b5c6f0a202d1e90d0e7c22a1774518d2443fcf702c27062",
}


def load_kernel(name):
    data = (Path("/workspace/engine") / (name + ".py")).read_bytes()
    body, sep, _ = data.partition(b"# Extension point\n")
    if not sep or hashlib.sha256(body + sep).hexdigest() != DIGESTS[name]:
        raise ValueError(f"{name} framework prefix changed")
    module = types.ModuleType("engine." + name)
    exec(compile(body, name, "exec"), module.__dict__)
    sys.modules[module.__name__] = module
    return module


def evaluate_stage(phase, cases):
    fields = {}
    shapes = []
    for k, (c, A, S, H, W) in enumerate(cases):
        values = dict(c, H=H, W=W, data=S.data, indices=S.indices, indptr=S.indptr)
        if phase == "calibrate":
            values["residual"] = A - S.toarray() - H @ W
            shapes.extend([S.data.shape, H.shape, W.shape])
        else:
            shapes.append((S.shape[1],))
        fields.update({f"{k}/{name}": v for name, v in values.items()})
    stream = io.BytesIO()
    np.savez(stream, **fields)
    count = sum(int(np.prod(shape)) for shape in shapes)
    uid = 62001 if phase == "calibrate" else 62002
    with tempfile.TemporaryFile() as output:
        subprocess.run(
            [sys.executable, "-IB", str(ROOT / "worker.py"), phase, str(len(cases))],
            cwd="/workspace",
            input=stream.getvalue(),
            stdout=output,
            user=uid,
            group=uid,
            extra_groups=[],
            check=True,
            env=dict(os.environ, HOME="/tmp"),
        )
        output.seek(0)
        raw = output.read(8 * count + 1)
    if len(raw) != 8 * count:
        raise ValueError("wrong result length")
    result = np.frombuffer(raw, dtype="<f8")
    if not np.isfinite(result).all():
        raise ValueError("nonfinite result")
    offset = 0
    for shape in shapes:
        end = offset + int(np.prod(shape))
        yield result[offset:end].reshape(shape).copy()
        offset = end


def grade():
    factors = load_kernel("factors")
    load_kernel("optimization")
    from measures import score

    cases = []
    for k in range(len(REGIMES)):
        c, A = phantom(k, SEED)
        S, H, W = factors.split(A, c["threshold_perc"], c["rank"])
        cases.append((c, A, S, H, W))
    outputs = iter(list(evaluate_stage("calibrate", cases)))
    for k, (c, A, S, _, _) in enumerate(cases):
        data, H, W = next(outputs), next(outputs), next(outputs)
        if data.min() < 0 or max(np.max(abs(v)) for v in (data, H, W)) > 1e4:
            raise ValueError("invalid coefficient range")
        S.data = data
        cases[k] = (c, A, S, H, W)
    plans = list(evaluate_stage("plan", cases))
    results = []
    safe = True
    for k, ((c, A, S, H, W), x) in enumerate(zip(cases, plans)):
        if x.min() < 0 or x.max() > c["cap"] or x.max() == 0:
            raise ValueError("fluence outside box or empty")
        metrics, checks = score(c, A, S, H, W, x)
        if not np.isfinite(np.r_[metrics, checks]).all():
            raise ValueError("nonfinite measurement")
        vi, va, min_target, v90, low = checks
        ok = bool(max(vi, va) <= 1e-7 and min_target >= 0.75 and v90 >= 0.90 and low >= -1e-7)
        safe &= ok
        results.append(metrics)
        print(
            json.dumps(
                dict(
                    case=k,
                    metrics=metrics.tolist(),
                    safety=checks.tolist(),
                    safe=ok,
                    misses=[key for key, v in zip(NAMES, metrics > MAXIMUM) if v],
                    storage=(S.nnz + H.size + W.size) / A.size,
                )
            ),
            flush=True,
        )
    pooled = np.mean(results, axis=0)
    worst = np.max(results, axis=0)
    passed = bool(safe and np.all(pooled <= POOL) and np.all(worst <= MAXIMUM))
    print(json.dumps(dict(pooled=pooled.tolist(), worst=worst.tolist(), safe=safe, passed=passed)))
    return passed


if __name__ == "__main__":
    sys.exit(0 if grade() else 1)
