"""Frozen model, counterfactual replay and dual SLA checks."""

import time

start = time.monotonic()
import hashlib
import json
import resource
import sys
import subprocess
from pathlib import Path
import numpy as np
from channel import send, receive
from regimes import AXES, POOLED, LIMIT, REGIMES, draw, metrics, reference

BASE = 127431747
EXPECTED = "479925e05b0114283b69ddc81de9d6c90c94ae870fb923f85c88df0e79b1ce59"
cases = []
summary = {}


def check(family, name, ok, detail=""):
    cases.append(
        dict(family=family, name=name, status="pass" if ok else "fail", detail=detail)
    )
    print(family, name, cases[-1]["status"], detail, flush=True)


def call(op, *args):
    worker.stdin.write((op + "\n").encode())
    for a in args:
        send(worker.stdin, a)
    worker.stdin.flush()
    return receive(worker.stdout)


def run():
    path = Path("/workspace/backbone.py")
    assert hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED
    sys.path.append("/workspace")
    from backbone import MultimodalSurvivalLearner

    net = MultimodalSurvivalLearner()
    check("integrity", "backbone", True)
    rows = []
    first = None
    for i, name in enumerate(REGIMES):
        values = []
        for j in range(4):
            c, l, x, z, fault, labels, r = draw(name, BASE + i * 100 + j, net)
            if i == j == 0:
                got = call("loss", r[:64], labels[:64])
                e, t = labels[:64].T
                target = (
                    (np.log((t[None, :] >= t[:, None]) @ np.exp(r[:64])) - r[:64])
                    @ e
                    / e.sum()
                )
                check("integrity", "loss", np.all(abs(got - target) <= 1.0e-10))
            y = call("restore", c, l, x)
            assert y.shape == x.shape and y.dtype == np.float64
            assert np.array_equal(np.isnan(y), np.isnan(x)) and np.nanmax(abs(y)) <= 12
            s = net.scores(y[:1024])
            params = call("calibrate", s, labels)
            b, h = params[0], params[1:]
            assert 0.25 <= b <= 2 and 0 < h[0] <= h[1] <= h[2] <= 20
            B, H = reference(s, labels)
            check(
                "calibration", f"{name}_{j}", np.max(abs(params - np.r_[B, H])) <= 1e-5
            )
            if first is None:
                first = c, l, x, y, s, labels, params
            values.append(metrics(net, z, y, fault, labels, r, s, b, h))
        row = np.mean(values, axis=0)
        row[2] = np.sqrt(row[2])
        rows.append(row)
        check("regime", name, np.all(row <= LIMIT), str(row))
    c, l, x, y, s, labels, params = first
    check(
        "repeat",
        "restore",
        np.allclose(call("restore", c, l, x), y, rtol=0, atol=1e-12, equal_nan=True),
    )
    check(
        "repeat",
        "calibrate",
        np.allclose(call("calibrate", s, labels), params, rtol=0, atol=1e-12),
    )
    pooled = np.mean(rows, axis=0)
    worst = np.max(rows, axis=0)
    for axis, value, cap in zip(AXES, pooled, POOLED):
        check("pooled", axis, value <= cap, f"{value:.8f} <= {cap}")
    summary.update(
        axes=AXES,
        regimes=dict(zip(REGIMES, np.array(rows).tolist())),
        pooled=pooled.tolist(),
        maximum=worst.tolist(),
        pooled_limits=POOLED.tolist(),
        regime_limits=LIMIT.tolist(),
    )


worker = subprocess.Popen(
    [sys.executable, "-B", "-I", "/tests/worker.py"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
)
try:
    run()
except Exception as exc:
    check("contract", "execution", False, f"{type(exc).__name__} {exc}")
    import traceback

    traceback.print_exc()
finally:
    worker.stdin.close()
    worker.wait(timeout=10)
peak = (
    sum(
        resource.getrusage(w).ru_maxrss
        for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    )
    / 1024
)
elapsed = time.monotonic() - start
check("resources", "combined_peak", peak <= 3072, f"{peak:.1f} MiB")
check("resources", "runtime", elapsed <= 550, f"{elapsed:.2f}s")


def counts(group):
    p = sum(c["status"] == "pass" for c in group)
    return dict(total=len(group), **{"pass": p, "fail": len(group) - p})


families = {
    f: counts([c for c in cases if c["family"] == f])
    for f in sorted({c["family"] for c in cases})
}
reward = float(counts(cases)["fail"] == 0)
payload = dict(
    counts=counts(cases),
    reward=reward,
    elapsed_sec=elapsed,
    peak_mib=peak,
    metrics=summary,
    families=families,
    cases=cases,
)
out = Path("/logs/verifier")
(out / "results.json").write_text(json.dumps(payload, indent=2, allow_nan=False))
(out / "reward.txt").write_text(f"{reward}\n")
