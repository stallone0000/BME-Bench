"""Run Role B independent wrong controls end-to-end through frozen /tests/test.sh.

Controls tested (all must score 0.0):
  1. nop: untouched starter workspace
  2. standalone_bypass: bypasses upstream steering.py prefix & returns dummy constants
  3. decoupled_static: contract-compliant block-0-only static fit (no pi, no h*z, no monitor)
  4. r0_winning_strategy: archived Round 0 winning strategy (joint robust GN on mix/gain/rho/tau/a
     with multi-start bank pose search, WITHOUT within-pool pi, rank-1 h*z, or differential monitor)
  5. strong_competent_2stage: competent 2-stage solver with all 5 mechanisms (block-0 field cal,
     Hungarian within-pool pi, differential monitor, rank-1 h*z, shared Huber rho/tau)
  6. strong_oracle_arch_huber: ultra-strong full 504x504 joint GN solver with all 5 mechanisms
     using standard non-redescending Huber M-estimation instead of redescending inlier rejection
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-257-journalofneu-golgi-an-open-source")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-257-journalofneu-golgi-an-open-source/b-controls")
IMAGE = "bmebench-b-bme-257-journalofneu-golgi-an-open-source:verify"

STEERING_PREFIX = (ENV_DIR / "steering.py").read_bytes().split(b"def calibrate(")[0].decode("utf-8")
SELECTIVITY_PREFIX = (ENV_DIR / "selectivity.py").read_bytes().split(b"def excitability(")[0].decode("utf-8")
ORACLE_INV = (TASK_DIR / "solution" / "inverse.py").read_text()
ORACLE_FIB = (TASK_DIR / "solution" / "fiber.py").read_text()


def _make_huber_oracle():
    old_inl = (
        "def _inliers(err, sigma):\n"
        "    # Near least squares in the central cloud, negligible influence\n"
        "    # for large directional errors.\n"
        "    scaled = (err / (3.5 * sigma))**2\n"
        "    cube = scaled * scaled * scaled\n"
        "    return 1 / (1 + cube * cube)"
    )
    new_inl = (
        "def _inliers(err, sigma):\n"
        "    # Standard non-redescending Huber M-estimator weights.\n"
        "    a = np.abs(err)\n"
        "    c = max(1.345 * sigma, 1e-12)\n"
        "    return np.where(a <= c, 1.0, c / np.maximum(a, 1e-12))"
    )
    assert old_inl in ORACLE_INV
    inv = ORACLE_INV.replace(old_inl, new_inl)
    inv = inv.replace(
        "w = 1 / (1 + (err / scale) ** 2)",
        "w = np.where(np.abs(err) <= scale, 1.0, scale / np.maximum(np.abs(err), 1e-12))",
    )
    return inv, ORACLE_FIB


def _make_r0_winning():
    # Exact Round 0 winning strategy from HARBOR-SOL62M-R0.json:
    # full joint robust GN on (mix, gain, rho, tau, a) + multi-start bank pose search,
    # without block permutation unshuffling (_associate), rank-1 h*z (_mode), or monitor.
    inv = ORACLE_INV
    inv = inv.replace("if step in (2, 4, 7, 10, 14, 18):", "if False:")
    inv = inv.replace("if step >= 7:", "if False:")
    inv = inv.replace("if step >= 10:", "if False:")
    return inv, ORACLE_FIB


def _make_decoupled_static():
    # Fits mix, gain, rho, tau, a on verified block 0 only (ignores blocks 1-3, pi, h*z, monitor).
    code = r'''
def calibrate(bank, offsets, study):
    from scipy.linalg import solve
    from scipy.sparse import csr_matrix
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        y_full, p_full, w_full = study["measured"], study["pattern"], study["width"]
        E, F, M_full = y_full.shape
        M = min(24, M_full)
        y = y_full[:, :, :M]
        pulses = p_full[:, :M, :]
        widths = w_full[:, :M]
        size = np.diff(offsets)
        pos = offsets[:-1, None] + np.minimum(np.arange(size.max()), size[:, None] - 1)
        traces = bank[pos]
        raw = np.log(y)
        mix = np.full((E, 4), 0.25)
        gain = np.ones((E, 20))
        bias = np.zeros((E, M))
        t = np.full(F, np.log(np.median(widths)))
        dose = np.log(y) + np.log(drives(bank, offsets, mix, gain, pulses)) - np.log1p(np.exp(t[0]) / widths[:, None, :])
        r = np.ma.median(np.ma.masked_invalid(dose), axis=(0, 2)).filled(np.log(np.sqrt(0.5 * 180)))
        block = 24 + M
        n = E * block + 2 * F
        fi = E * block + np.arange(F)

        def inc(idx, length):
            return csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(length, len(idx)))

        for step in range(12):
            normal = np.eye(n) * 1e-4
            rhs = np.zeros(n)
            for e in range(E):
                a = e * block
                cols = slice(a, a + 24)
                p = pulses[e]
                af = np.einsum("flbc,b->flc", traces, mix[e])
                cur = p * gain[e]
                drv = (af.reshape(-1, 20) @ cur.T).reshape(F, -1, M)
                nodes = np.abs(drv).argmax(1)
                field = drv[np.arange(F)[:, None], nodes, np.arange(M)]
                base = r[:, None] + np.log1p(np.exp(t[:, None]) / widths[e]) - np.log(np.maximum(np.abs(field), 1e-6)) + bias[e]
                f, j = np.where(np.isfinite(raw[e]))
                k = nodes[f, j]
                peak = field[f, j]
                tau = np.exp(t[f])
                u = tau / (tau + widths[e, j])
                err = (raw[e] - base)[f, j]
                mad = np.median(np.abs(err - np.median(err))) if err.size else 1.0
                sig = max(1.4826 * mad, 1e-6)
                c = max(1.345 * sig, 0.08)
                w = np.where(np.abs(err) <= c, 1.0, c / np.maximum(np.abs(err), 1e-12))
                panel = traces[f, k]
                J = -np.column_stack((np.einsum("ibc,ic->ib", panel, cur[j]), af[f, k] * cur[j]))
                act = np.abs(peak) > 1e-6
                J[~act] = 0.0
                J[act] /= peak[act, None]
                jw = J * w[:, None]
                normal[cols, cols] += J.T @ jw
                rhs[cols] += jw.T @ err
                ix = fi[f]
                frows, brows = inc(f, F), inc(j, M)
                for idxs, val in ((fi, w), (fi + F, w * u)):
                    normal[idxs, fi] += np.bincount(f, val, minlength=F)
                    normal[idxs, fi + F] += np.bincount(f, val * u, minlength=F)
                    normal[idxs, cols] += frows @ (J * val[:, None])
                    rhs[idxs] += np.bincount(f, val * err, minlength=F)
                b_idx = a + 24 + j
                normal[b_idx, ix] = w
                normal[b_idx, ix + F] = w * u
                B = slice(a + 24, a + block)
                normal[B, cols] += brows @ jw
                normal[B, B] += 50.0 + np.diag(np.bincount(j, w, minlength=M) + 1.0)
                rhs[B] += np.bincount(j, w * err, minlength=M)
                normal[a : a + 4, a : a + 4] += 1e3
                G = slice(a + 4, a + 24)
                normal[G, G] += 10.0 * np.outer(gain[e], gain[e])
                normal[cols, cols] += np.eye(24) * 0.5
            normal[E * block :, : E * block] += normal[: E * block, E * block :].T
            for e in range(E):
                a = e * block
                normal[a : a + 24, a + 24 : a + block] = normal[a + 24 : a + block, a : a + 24].T
            normal[: E * block, E * block :] = normal[E * block :, : E * block].T
            delta = solve(normal, rhs, assume_a="pos", check_finite=False)
            r = np.clip(r + 0.85 * delta[fi], np.log(0.5), np.log(180))
            t = np.clip(t + 0.85 * np.clip(delta[fi + F], -1, 1), np.log(15), np.log(1200))
            for e in range(E):
                v = 0.85 * delta[e * block : (e + 1) * block]
                m = mix[e] + v[:4]
                ord_m = np.sort(m)[::-1]
                mix[e] = np.maximum(0.0, m - np.max((ord_m.cumsum() - 1.0) / np.arange(1, 5)))
                gain[e] *= np.exp(np.clip(v[4:24], -0.45, 0.45))
                gain[e] /= gain[e].mean()
                if gain[e].min() < 0.2 or gain[e].max() > 3.5:
                    lo, hi = -gain[e].max(), 3.5
                    for _ in range(40):
                        sh = 0.5 * (lo + hi)
                        if np.clip(gain[e] + sh, 0.2, 3.5).mean() < 1.0:
                            lo = sh
                        else:
                            hi = sh
                    gain[e] = np.clip(gain[e] + sh, 0.2, 3.5)
                bias[e] += v[24:]
                bias[e] -= bias[e].mean()
        return mix, gain, (np.clip(np.exp(r), 0.5, 180), np.clip(np.exp(t), 15, 1200))
'''
    fib = r'''
def excitability(peak, study, state):
    rho, tau = state
    return np.asarray(rho, dtype=np.float64).copy(), np.asarray(tau, dtype=np.float64).copy()
'''
    return code, fib


def _make_strong_2stage():
    # Competent 2-stage solver implementing ALL 5 mechanisms cleanly:
    # Stage 1: fit mix/gain on block 0 (with multi-start pose search)
    # Stage 2: freeze mix/gain, run full Hungarian _associate + rank-1 _mode + monitor + Huber (a, rho, tau) on all M=96 sweeps.
    inv = ORACLE_INV
    # Freeze mix and gain updates after step 8 (classic 2-stage decoupling: calibrate fields early, then track/unshuffle/refit)
    old_upd = (
        "            m = mix[e] + v[:4]\n"
        "            ordered = np.sort(m)[::-1]\n"
        "            mix[e] = np.maximum(0, m - np.max((ordered.cumsum() - 1) / np.arange(1, 5)))\n"
        "            gain[e] *= np.exp(np.clip(v[4:24], -0.48, 0.48))\n"
        "            gain[e] /= gain[e].mean()\n"
        "            if gain[e].min() < 0.2 or gain[e].max() > 3.5:\n"
        "                # Project onto the bounded mean-one hyperplane.\n"
        "                lo, hi = -gain[e].max(), 3.5\n"
        "                for _ in range(40):\n"
        "                    shift = (lo + hi) / 2\n"
        "                    if np.clip(gain[e] + shift, 0.2, 3.5).mean() < 1:\n"
        "                        lo = shift\n"
        "                    else:\n"
        "                        hi = shift\n"
        "                gain[e] = np.clip(gain[e] + shift, 0.2, 3.5)"
    )
    new_upd = (
        "            if step < 7:\n"
        "                m = mix[e] + v[:4]\n"
        "                ordered = np.sort(m)[::-1]\n"
        "                mix[e] = np.maximum(0, m - np.max((ordered.cumsum() - 1) / np.arange(1, 5)))\n"
        "                gain[e] *= np.exp(np.clip(v[4:24], -0.48, 0.48))\n"
        "                gain[e] /= gain[e].mean()\n"
        "                if gain[e].min() < 0.2 or gain[e].max() > 3.5:\n"
        "                    lo, hi = -gain[e].max(), 3.5\n"
        "                    for _ in range(40):\n"
        "                        shift = (lo + hi) / 2\n"
        "                        if np.clip(gain[e] + shift, 0.2, 3.5).mean() < 1:\n"
        "                            lo = shift\n"
        "                        else:\n"
        "                            hi = shift\n"
        "                    gain[e] = np.clip(gain[e] + shift, 0.2, 3.5)"
    )
    assert old_upd in inv
    inv = inv.replace(old_upd, new_upd)
    inv = inv.replace("if step in (6, 12):", "if step == 6:")
    return inv, ORACLE_FIB


def _run_one_control(name: str):
    ws = Path(tempfile.mkdtemp(prefix=f"ctrl_{name}_"))
    log_dir = Path(tempfile.mkdtemp(prefix=f"ctrllog_{name}_"))
    try:
        for fn in ("pipeline.py", "smoke.py", "steering.py", "selectivity.py", "CONTRACT.md", "LICENSE"):
            shutil.copy2(ENV_DIR / fn, ws / fn)

        if name == "nop":
            pass
        elif name == "standalone_bypass":
            (ws / "steering.py").write_text(
                "# Bypassed upstream activating function\nimport numpy as np\n"
                "def load_af(a, b, c): return np.ones((len(b), 4, 20)), np.arange(len(b)+1)\n"
                "def drives(b, o, m, g, p): return np.ones((len(m), len(o)-1, p.shape[1]))\n"
                "def calibrate(bank, offsets, study):\n"
                "    E = study['measured'].shape[0]\n"
                "    return np.full((E, 4), 0.25), np.ones((E, 20)), None\n"
            )
            (ws / "selectivity.py").write_text(
                SELECTIVITY_PREFIX +
                "def excitability(peak, study, state):\n"
                "    F = study['measured'].shape[1]\n"
                "    return np.full(F, 20.0), np.full(F, 150.0)\n"
            )
        elif name == "decoupled_static":
            inv, fib = _make_decoupled_static()
            (ws / "steering.py").write_text(STEERING_PREFIX + inv.lstrip("\n"))
            (ws / "selectivity.py").write_text(SELECTIVITY_PREFIX + fib.lstrip("\n"))
        elif name == "r0_winning_strategy":
            inv, fib = _make_r0_winning()
            (ws / "steering.py").write_text(STEERING_PREFIX + inv)
            (ws / "selectivity.py").write_text(SELECTIVITY_PREFIX + fib)
        elif name == "strong_competent_2stage":
            inv, fib = _make_strong_2stage()
            (ws / "steering.py").write_text(STEERING_PREFIX + inv)
            (ws / "selectivity.py").write_text(SELECTIVITY_PREFIX + fib)
        elif name == "strong_oracle_arch_huber":
            inv, fib = _make_huber_oracle()
            (ws / "steering.py").write_text(STEERING_PREFIX + inv)
            (ws / "selectivity.py").write_text(SELECTIVITY_PREFIX + fib)
        else:
            raise ValueError(f"Unknown control {name}")

        cname = f"sql-bme257-ctrl-{name.replace('_', '-')}"
        cmd = [
            "docker", "run", "--rm", "--name", cname, "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
            IMAGE, "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=660)
        reward = (log_dir / "reward.txt").read_text().strip() if (log_dir / "reward.txt").is_file() else "MISSING"
        rjson = json.loads((log_dir / "results.json").read_text()) if (log_dir / "results.json").is_file() else {}
        (OUT_DIR / f"result_{name}.json").write_text(json.dumps(rjson, indent=2) + "\n")
        print(f"\n=== CONTROL {name}: reward={reward} rc={res.returncode} ===")
        print(res.stdout.strip())
        if res.stderr.strip():
            print("STDERR:", res.stderr.strip()[-400:])
    finally:
        shutil.rmtree(ws, ignore_errors=True)
        shutil.rmtree(log_dir, ignore_errors=True)


if __name__ == "__main__":
    targets = sys.argv[1:] or [
        "nop",
        "standalone_bypass",
        "decoupled_static",
        "r0_winning_strategy",
        "strong_competent_2stage",
        "strong_oracle_arch_huber",
    ]
    for t in targets:
        _run_one_control(t)
