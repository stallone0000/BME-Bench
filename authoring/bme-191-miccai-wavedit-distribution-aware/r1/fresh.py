"""Sequential, closed-loop evaluation of progressive synthesis."""

import hashlib
import json
import math
from pathlib import Path
import resource
import struct
import subprocess
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = Path("/workspace")
LOG = Path("/logs/verifier")
sys.path.append(str(ROOT))
from service import PROTOCOLS, Study, encode, fold
from reference import truth

SEEDS = (941913156, 2639599577)
AXES = ["intensity", "detail", "monitor", "memory"]
LIMITS = {
    "standard": [2.30e-6, 5.91e-5, 1.79e-5, 1.51e-6],
    "cortical": [1.86e-6, 9.64e-5, 1.41e-5, 5.59e-6],
    "focal": [2.99e-6, 4.50e-5, 1.97e-5, 1.57e-6],
    "thick": [2.65e-6, 4.05e-5, 2.19e-5, 9.04e-7],
    "noisy": [8.27e-6, 3.63e-5, 4.51e-5, 1.21e-6],
    "multiscale": [4.59e-6, 5.18e-5, 2.75e-5, 1.78e-6],
    "pooled": [3.28e-6, 4.90e-5, 2.05e-5, 1.31e-6],
}
PROTECTED = {
    "flow.py": "97df58301fe3d0d3f91b37377cfed5a2d42e627e7149db494730a29fad63e910",
    "haar.py": "4ca3d23be94ce8d3454472bd0c950481f8299b5171384776b789543eb4399139",
}
STARTER = {
    "objective.py": "944945efcd970e01fce2b9aa1cafba8bf073206ba076f60683b14947bd33b128",
    "sampling.py": "948ba9f6471264c31f4b8eeb1f6e66476b43e39fe85f9f76a555cbcdecf64d54",
}


def check_files():
    for name, digest in {**PROTECTED, **STARTER}.items():
        p = ROOT / name
        if p.is_symlink() or not p.is_file():
            raise ValueError("Missing regular file " + name)
        same = hashlib.sha256(p.read_bytes()).hexdigest() == digest
        if same != (name in PROTECTED):
            raise ValueError("Expected edits only to both starter modules. Check " + name)


def receive(stream, shape):
    n = math.prod(shape) * 8
    buf = stream.read(n)
    if len(buf) != n:
        raise ValueError("Incomplete worker result")
    x = torch.frombuffer(bytearray(buf), dtype=torch.float64).view(shape)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite tensor")
    return x


def request(p, s, atlas, f):
    shape = s.noise.shape
    p.stdin.write(struct.pack("<3i", *shape[2:]))

    def send(*xs):
        for x in xs:
            p.stdin.write(x.contiguous().numpy().tobytes())
        p.stdin.flush()

    send(s.noise, atlas, s.scale, f.acquired.double(), f.observed)
    count = 0
    while True:
        flag = p.stdout.read(1)
        if flag == b"R" and count:
            (rss,) = struct.unpack("<Q", p.stdout.read(8))
            return tuple(receive(p.stdout, q) for q in (shape, atlas.shape, shape)), count, rss
        if flag != b"Q" or count >= 32:
            raise ValueError("Worker stopped, no queries or over budget")
        (t,) = struct.unpack("<d", p.stdout.read(8))
        x, h = receive(p.stdout, shape), receive(p.stdout, shape)
        if not 0 <= t <= 1 or x.abs().max() > 32 or h.abs().max() > 4:
            raise ValueError("Invalid query domain")
        send(*f(t, x, h))
        count += 1


def bounds(f, out):
    mid, image, h = out
    measured = f.acquired
    pin = shift = 0.0
    for t, x in [(0.9, mid), (1.0, encode(image))]:
        a = fold(x)
        pin = max(pin, (a - f.z - t * f.line)[measured].abs().max().item())
        diff = (a - t * f.b) / ((1 - t) ** 2 + (t * f.sig).square()).sqrt() - f.z
        shift = max(shift, diff[~measured].abs().max().item())
    lo, hi = h.amin().item(), h.amax().item()
    return pin <= 1e-9 and shift <= 2.15 and 0 <= lo <= hi <= 1, dict(
        parity_residual=pin, free_displacement=shift, memory_range=[lo, hi]
    )


def errors(s, out, ref, active):
    m, j, h = out
    M, I, H = ref
    d = fold(encode(j - I)) / s.scale
    mid = fold(m - M) / (0.01 + 0.81 * s.scale.square()).sqrt()
    weight = 1 + (s.atlas > 0.12).double()
    return [
        ((j - I).abs() * weight).sum().item() / weight.sum().item(),
        d[:, 1:][active[:, 1:]].abs().mean().item(),
        mid[active].abs().mean().item(),
        (h - H).abs().mean().item(),
    ]


def simulate(p, cases):
    all_rows = []
    worker_peak = 0
    replay = None
    for k, name in enumerate(PROTOCOLS):
        limits = LIMITS[name]
        rows = []
        for subject, seed in enumerate(SEEDS):
            study = Study(name, seed + k)
            atlas = reference_atlas = study.atlas
            for stage in range(3):
                f = study.field(stage, atlas)
                out, count, rss = request(p, study, atlas, f)
                worker_peak = max(worker_peak, rss)
                if replay is None:
                    replay = study, f, out
                valid, detail = bounds(f, out)
                detail.update(calls=count)
                if valid:
                    ref = truth(study.field(stage, reference_atlas))
                    row = errors(study, out, ref, ~f.acquired)
                    rows.append(row)
                    detail["errors"] = dict(zip(AXES, row))
                    # Commit independently. No target information enters the worker.
                    atlas = study.next_atlas(*out[1:])
                    reference_atlas = study.next_atlas(*ref[1:])
                cases.append(record(name, f"subject_{subject}_preview_{stage+1}", valid, detail))
                if not valid:
                    break
        complete = len(rows) == 3 * len(SEEDS)
        peak = [max(x) for x in zip(*rows)] if complete else []
        cases.append(lock(name, "worst_preview", peak, limits))
        all_rows.extend(rows)
    n = len(PROTOCOLS) * 3 * len(SEEDS)
    means = [math.fsum(v) / n for v in zip(*all_rows)] if len(all_rows) == n else []
    cases.append(lock("pooled", "mean", means, LIMITS["pooled"]))
    study, f, out = replay
    again, _, rss = request(p, study, study.atlas, f)
    diff = max((v - w).abs().max().item() for v, w in zip(out, again))
    cases.append(record("runtime", "interleaved_replay", diff <= 1e-14, dict(max_error=diff)))
    return max(worker_peak, rss)


def record(family, name, ok, detail):
    return dict(name=name, family=family, passed=bool(ok), detail=detail)


def lock(name, kind, values, limits):
    passed = len(values) == 4 and all(v <= c for v, c in zip(values, limits))
    return record(
        name,
        kind,
        passed,
        dict(
            errors=dict(zip(AXES, values)),
            ceilings=dict(zip(AXES, limits)),
            headroom_pct={a: 100 * (1 - v / c) for a, v, c in zip(AXES, values, limits)},
        ),
    )


def main():
    start = time.monotonic()
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    cases = []
    try:
        check_files()
        cases.append(record("integrity", "sources", True, {}))
        with subprocess.Popen(
            [sys.executable, "-I", "-B", str(HERE / "worker.py")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            cwd=ROOT,
        ) as p:
            try:
                rss = simulate(p, cases)
                p.stdin.close()
                if p.wait(timeout=10) != 0:
                    raise ValueError("worker failed")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait()
        peak = (
            resource.getrusage(0).ru_maxrss + max(rss, resource.getrusage(-1).ru_maxrss)
        ) / 1024
        cases.append(record("runtime", "peak_rss", peak <= 3072, dict(combined_mib=peak)))
    except Exception as exc:
        cases.append(
            record(
                "runtime" if cases else "integrity",
                "evaluation",
                False,
                dict(reason=f"{type(exc).__name__}: {exc}"),
            )
        )
    families = {}
    for case in cases:
        summary = families.setdefault(
            case["family"], dict(total=0, passed=True, fail=0, **{"pass": 0})
        )
        summary["total"] += 1
        summary["passed"] &= case["passed"]
        summary["pass" if case["passed"] else "fail"] += 1
    failed = sum(not c["passed"] for c in cases)
    reward = float(failed == 0)
    results = dict(
        reward=reward,
        elapsed_sec=round(time.monotonic() - start, 3),
        counts={"total": len(cases), "pass": len(cases) - failed, "fail": failed},
        families=families,
        cases=cases,
    )
    (LOG / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (LOG / "reward.txt").write_text(f"{reward:.1f}\n")


if __name__ == "__main__":
    main()
