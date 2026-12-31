"""Recompute the synthesis certificate from original calibration data."""

import hashlib
import sys
import subprocess
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from phantom import episode, REGIMES, unit
from locks import LOCKS

POOLED = np.array([0.01875, 2.51, 0.00615, 1.67, 2.19, 1.42])
WORST = np.array([0.0212, 2.97, 0.00698, 1.96, 2.56, 1.67])
PATIENTS = 48


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def check_pipeline():
    for name, (expected, old) in LOCKS.items():
        content = (Path("/workspace") / name).read_text()
        if old:
            start, rest = content.split("    # BEGIN EDIT\n")
            body, end = rest.split("    # END EDIT\n")
            if digest(body) == old:
                raise ValueError(f"{name}: starter module unchanged")
            content = start + end
        if digest(content) != expected:
            raise ValueError(f"{name}: fixed runtime changed")


def predict(process, record):
    for name in ("observed", "bank", "cal", "rr", "cal_rr"):
        process.stdin.write(record[name].astype("<f8").tobytes())
    process.stdin.flush()
    buf = process.stdout.read(8 * 80 * 354)
    pred = np.frombuffer(buf, "<f8")
    if pred.size != 80 * 354 or not np.isfinite(pred).all():
        raise ValueError("invalid result")
    w, p, e, a = [
        v.reshape(80, -1) for v in np.split(pred, 80 * np.array([160, 162, 258]))
    ]
    if (np.abs(w).sum(1) > 3.5 + 1e-8).any() or (np.abs(w.sum(1) - 1) > 1e-8).any():
        raise ValueError("coefficient bounds")
    s, d = p.T
    if not (
        (s >= 60) & (s <= 215) & (d >= 30) & (d <= 125) & (s - d >= 10) & (s - d <= 100)
    ).all():
        raise ValueError("pressure bounds")
    bank = record["bank"]
    centered = bank - bank.mean(2, keepdims=True)
    atoms = centered / np.sqrt(bank.var(2, keepdims=True) + 1e-5)
    ecg = w @ atoms[:, 0]
    abp = w @ atoms[:, 1]
    if min(np.ptp(ecg, axis=1).min(), np.ptp(abp, axis=1).min()) < 1e-6:
        raise ValueError("degenerate output")
    e0 = unit(ecg)
    a0 = d[:, None] + (s - d)[:, None] * unit(abp)
    if np.max(np.abs(e0 - e)) > 1e-7 or np.max(np.abs(a0 - a)) > 1e-7:
        raise ValueError("inconsistent synthesis")
    return e, a


def score(pred, truth):
    e, a = pred
    g, b = truth
    sb = a.max(1) - b.max(1)
    db = a.min(1) - b.min(1)
    metrics = np.array(
        [
            abs(e - g).mean(),
            8 * abs(e.argmax(1) - g.argmax(1)).mean(),
            abs(unit(a) - unit(b)).mean(),
            abs(a - b).mean(),
            abs(sb).mean(),
            abs(db).mean(),
        ]
    )
    return metrics, np.vstack([sb, db, (sb + 2 * db) / 3])


def evaluate(worker, seed):
    results = []
    safety = []
    for r in range(len(REGIMES)):
        rows, errors = [], []
        for patient in range(PATIENTS):
            x, y = episode(seed, r, patient)
            row, diff = score(predict(worker, x), y)
            rows.append(row)
            errors.append(diff)
        err = np.hstack(errors)
        bias = abs(err.mean(1)).max()
        sd = err.std(1).max()
        results.append(np.mean(rows, axis=0))
        safety.append(bias <= 5 and sd <= 8)
        print(
            "group",
            r + 1,
            results[-1],
            "bias/sd",
            round(bias, 5),
            round(sd, 5),
            flush=True,
        )
    pooled = np.mean(results, axis=0)
    worst = np.max(results, axis=0)
    print("pooled", pooled, "worst", worst)
    print("margin", 100 * (1 - pooled / POOLED), 100 * (1 - worst / WORST))
    print("violations", np.sum(np.array(results) > WORST, axis=1))
    return all(safety) and (pooled <= POOLED).all() and (worst <= WORST).all()


def main(seed):
    check_pipeline()
    started = time.monotonic()
    with subprocess.Popen(
        [sys.executable, "-I", "-B", str(ROOT / "worker.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        cwd="/workspace",
    ) as worker:
        try:
            passed = evaluate(worker, seed)
            worker.stdin.close()
            if worker.stdout.read(1) or worker.wait() != 0:
                return False
        finally:
            if worker.poll() is None:
                worker.kill()
            print("elapsed", round(time.monotonic() - started, 3))
    return passed


if __name__ == "__main__":
    sys.exit(0 if main(7493) else 1)
