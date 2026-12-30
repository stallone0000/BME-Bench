"""Role B Round 1 independent wrong-control & reference-convergence verification harness."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-191-miccai-wavedit-distribution-aware"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
ACONTROLS_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-191-miccai-wavedit-distribution-aware/a-controls"
BCONTROLS_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-191-miccai-wavedit-distribution-aware/b-controls"
IMAGE_TAG = "bmebench-b-bme-191-miccai-wavedit-distribution-aware:verify"

CORRECT_OBJECTIVE = '''"""Pointwise Gaussian velocity scores."""
import torch


def weighted_velocity_loss(v_pred, v_target, log_vars_map):
    log_vars_map = torch.clamp(log_vars_map, min=-10.0, max=10.0)
    precision = torch.exp(-log_vars_map)
    return 0.5 * (precision * (v_pred - v_target) ** 2 + log_vars_map)
'''

STANDALONE_BYPASS_SAMPLING = '''"""Standalone bypass ignoring probe dynamics."""
import math
import torch

INV_SQRT2 = math.sqrt(0.5)


def _q(x):
    d2 = x.shape[2] // 2
    a, b = x[:, :, :d2], x[:, :, d2:]
    y = torch.cat(((a + b) * INV_SQRT2, (a - b) * INV_SQRT2), dim=2)
    h2 = y.shape[3] // 2
    a, b = y[:, :, :, :h2], y[:, :, :, h2:]
    return torch.cat(((a + b) * INV_SQRT2, (a - b) * INV_SQRT2), dim=3)


def integrate_ode(probe, z0, mu, sigma, budget):
    Z = _q(z0)
    b = _q(mu)
    B = probe.observed
    acq = probe.acquired
    r_mid = torch.sqrt(0.01 + 0.81 * sigma.square())
    mid = _q(torch.where(acq, 0.1 * Z + 0.9 * B, 0.9 * b + r_mid * Z))
    fin = _q(torch.where(acq, B, b + sigma * Z))
    return mid, fin, torch.zeros_like(z0)
'''

DECOUPLED_STATIC_SAMPLING = '''"""Decoupled high-order solver that passes static zero history to the probe."""
import math
from functools import lru_cache
import numpy as np
import torch


def parity(x):
    for axis in (2, 3):
        a, b = x.chunk(2, dim=axis)
        x = torch.cat((a + b, a - b), dim=axis)
    return 0.5 * x


@lru_cache(None)
def rule(left, right, nodes):
    grid, weights = np.polynomial.legendre.leggauss(10)
    pos = left + (grid + 1) * (right - left) / 2
    w = weights * (right - left) / 2
    basis = np.ones((len(nodes), len(pos)))
    for j, a in enumerate(nodes):
        for b in nodes:
            if a != b:
                basis[j] *= (pos - b) / (a - b)
    return pos, w, basis


def integrate_ode(probe, z0, mu, sigma, budget):
    mask = probe.acquired
    start, center = parity(z0), parity(mu)
    line = probe.observed - start
    variance = sigma.square()
    end = math.log(1.006 / 0.006)
    monitor = math.log(1.006 / 0.106)
    sizes = np.ones(budget - 1)
    sizes[:3] = [0.24, 0.53, 0.82]
    sizes[-9:] = np.linspace(0.96, 0.34, 9)
    mesh = np.r_[0.0, sizes.cumsum()] * (end / sizes.sum())
    samples = []
    shifts = []
    zero_h = torch.zeros_like(mu)

    def advance_y(y, left, right, width):
        n = min(width, len(shifts))
        nodes = tuple(mesh[len(shifts) - n : len(shifts)])
        pos, w, basis = rule(left, right, nodes)
        dy = torch.zeros_like(y)
        for u, weight, factors in zip(pos, w, basis.T):
            dt = 1.006 * math.exp(-u)
            t = 1.006 - dt
            q = (1 - t) ** 2 + t * t * variance
            delta = torch.zeros_like(y)
            for value, coeff in zip(shifts[-n:], factors):
                delta.add_(value, alpha=float(coeff))
            dy.addcdiv_(delta, q * q.sqrt(), value=float(weight * (1 - t) * dt))
        return y + sigma * dy

    y_anchor = start
    anchor = 0
    for i, u in enumerate(mesh):
        y = y_anchor if not i else advance_y(y_anchor, mesh[anchor], u, 4 if i <= 6 else 5)
        t = min(1 - 1e-9, 1.006 * (1 - math.exp(-u)))
        r = ((1 - t) ** 2 + t * t * variance).sqrt()
        x = torch.where(mask, start + t * line, t * center + r * y)
        # Decoupled bug: always passes zero history (ignoring H -> Delta/s coupling!)
        v, logs, _ = probe(t, parity(x), zero_h)
        shift = (
            (parity(v) - center - (t * variance - (1 - t)) / r * y)
            * r.square()
            / ((1 - t) * sigma)
        )
        shifts.append(shift.masked_fill(mask, 0))
        samples.append((y, logs[:, :, None, None, None]))
        if i >= 2:
            right = mesh[anchor + 1]
            if mesh[anchor] < monitor <= right:
                m = advance_y(y_anchor, mesh[anchor], monitor, 6)
                mid = 0.9 * center + (0.01 + 0.81 * variance).sqrt() * m
                middle = parity(torch.where(mask, start + 0.9 * line, mid))
            y_anchor = advance_y(y_anchor, mesh[anchor], right, 6)
            anchor += 1
    y = advance_y(y_anchor, mesh[anchor], end, 6)
    h = torch.zeros_like(mu)
    for i in range(len(mesh) - 1):
        if end - mesh[i + 1] > 3.5:
            continue
        j = min(max(0, i - 2), len(mesh) - 6)
        pos, w, basis = rule(mesh[i], mesh[i + 1], tuple(mesh[j : j + 6]))
        for u, wt, factors in zip(pos, w, basis.T):
            t = 1.006 * (1 - math.exp(-u))
            q = (1 - t) ** 2 + t * t * variance
            d, z = torch.zeros_like(mu), torch.zeros_like(mu)
            s = torch.zeros_like(samples[0][1])
            for k, coeff in enumerate(factors, start=j):
                d.add_(shifts[k], alpha=float(coeff))
                z.add_(samples[k][0], alpha=float(coeff))
                s.add_(samples[k][1], alpha=float(coeff))
            v = center + (t * variance - (1 - t)) / q.sqrt() * z + (1 - t) * sigma / q * d
            e = (parity(torch.where(mask, line, v)) - mu).square() * (-s).exp()
            h.add_(e / (1 + e), alpha=float(8 * wt * math.exp(8 * (u - end))))
    final = torch.where(mask, probe.observed, center + sigma * y)
    return middle, parity(final), h.clamp(0, 1)
'''

WARPED_ETD_RK4_SAMPLING = '''"""Strong classical baseline: 8-step coupled ETD-RK4 in warped log-time (32 evals)."""
import math
import numpy as np
import torch


def _q(x):
    for ax in (2, 3):
        a, b = x.chunk(2, dim=ax)
        x = torch.cat((a + b, a - b), dim=ax)
    return 0.5 * x


def _t_to_q(t):
    return -math.log((1.006 - t) / 1.006)


def integrate_ode(probe, z0, mu, sigma, budget):
    Z = _q(z0)
    b = _q(mu)
    B = probe.observed
    acq = probe.acquired
    eps = 0.004

    def t_to_s(t):
        return -math.log((eps + 1.0 - t) / (eps + 1.0))

    def s_to_t(s):
        return 1.0 + eps - (1.0 + eps) * math.exp(-s)

    def eval_rhs(t, u_val, H_val):
        r = torch.sqrt((1.0 - t) ** 2 + (t * sigma) ** 2)
        a = torch.where(acq, (1.0 - t) * Z + t * B, t * b + r * u_val)
        v, logs, density = probe(t, _q(a), H_val.clamp(0.0, 1.0))
        qv = _q(v)
        r2 = r * r
        du_dt = (qv - b) / r - u_val * (t * sigma * sigma - (1.0 - t)) / r2
        du_ds = torch.where(acq, torch.zeros_like(du_dt), (eps + 1.0 - t) * du_dt)
        e = 2.0 * density - logs[:, :, None, None, None]
        F_val = e / (1.0 + e)
        return du_ds, F_val

    def step_seg(s0, s1, n_steps, u_cur, H_cur):
        hs = (s1 - s0) / n_steps
        s = s0
        for _ in range(n_steps):
            sa, sm, sb = s, s + 0.5 * hs, s + hs
            ta, tm, tb = min(1.0, max(0.0, s_to_t(sa))), min(1.0, max(0.0, s_to_t(sm))), min(1.0, max(0.0, s_to_t(sb)))
            qa, qm, qb = _t_to_q(ta), _t_to_q(tm), _t_to_q(tb)
            hq = qb - qa
            E = math.exp(-8.0 * hq)
            E_am = math.exp(-8.0 * (qm - qa))
            E_mb = math.exp(-8.0 * (qb - qm))
            xm = (qb - qm) / hq
            a_val = 8.0 * hq
            e_neg = math.exp(-a_val)
            M0 = 1.0 - e_neg
            M1 = -e_neg + (1.0 / a_val) * M0
            M2 = -e_neg + (2.0 / a_val) * M1
            V = np.array([[1.0, 1.0, 1.0], [1.0, xm, xm * xm], [1.0, 0.0, 0.0]], dtype=np.float64)
            wa, wm, wb = np.linalg.solve(V.T, np.array([M0, M1, M2], dtype=np.float64)).tolist()

            k1, F1 = eval_rhs(ta, u_cur, H_cur)
            u2 = u_cur + 0.5 * hs * k1
            H2 = E_am * H_cur + (1.0 - E_am) * F1

            k2, F2 = eval_rhs(tm, u2, H2)
            u3 = u_cur + 0.5 * hs * k2
            H3 = E_am * H_cur + (1.0 - E_am) * F2

            k3, F3 = eval_rhs(tm, u3, H3)
            u4 = u_cur + hs * k3
            H4 = E_mb * H2 + (1.0 - E_mb) * (2.0 * F3 - F1)

            k4, F4 = eval_rhs(tb, u4, H4)
            u_cur = u_cur + (hs / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            H_cur = E * H_cur + wa * F1 + 0.5 * wm * (F2 + F3) + wb * F4
            s = sb
        return u_cur, H_cur

    sm_s, se_s = t_to_s(0.9), t_to_s(1.0)
    n1 = max(1, (budget // 4) // 2)
    n2 = max(1, (budget // 4) - n1)
    u_mid, H_mid = step_seg(0.0, sm_s, n1, Z.clone(), torch.zeros_like(z0))
    u_end, H_end = step_seg(sm_s, se_s, n2, u_mid, H_mid)

    r_mid = torch.sqrt(0.01 + 0.81 * sigma.square())
    mid = _q(torch.where(acq, 0.1 * Z + 0.9 * B, 0.9 * b + r_mid * u_mid))
    fin = _q(torch.where(acq, B, b + sigma * u_end))
    return mid, fin, H_end.clamp(0.0, 1.0)
'''


def run_control(name: str, setup_fn):
    t0 = time.time()
    work_tmp = tempfile.mkdtemp(prefix=f"ctrl_{name}_")
    logs_tmp = tempfile.mkdtemp(prefix=f"logs_{name}_")
    try:
        for fn in os.listdir(ENV_DIR):
            src = os.path.join(ENV_DIR, fn)
            if os.path.isfile(src) and fn != "Dockerfile":
                shutil.copy2(src, os.path.join(work_tmp, fn))
        setup_fn(work_tmp)
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{work_tmp}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs_tmp}:/logs/verifier",
            IMAGE_TAG,
            "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        reward = open(os.path.join(logs_tmp, "reward.txt")).read().strip()
        results = json.load(open(os.path.join(logs_tmp, "results.json")))
        out_path = os.path.join(BCONTROLS_DIR, f"{name}.results.json")
        with open(out_path, "w") as f:
            json.dump({"reward": float(reward), "rc": res.returncode, "results": results}, f, indent=2)
        fams_failed = [k for k, v in results["families"].items() if not v["passed"]]
        return {
            "name": name,
            "reward": float(reward),
            "counts": results["counts"],
            "elapsed_sec": round(time.time() - t0, 2),
            "failed_families": fams_failed,
        }
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)
        shutil.rmtree(logs_tmp, ignore_errors=True)


def main():
    os.makedirs(BCONTROLS_DIR, exist_ok=True)
    # Build verification image strictly tagged as IMAGE_TAG
    subprocess.run(["docker", "build", "-t", IMAGE_TAG, ENV_DIR], check=True)

    def setup_nop(w):
        pass

    def setup_bypass(w):
        open(os.path.join(w, "objective.py"), "w").write(CORRECT_OBJECTIVE)
        open(os.path.join(w, "sampling.py"), "w").write(STANDALONE_BYPASS_SAMPLING)

    def setup_decoupled(w):
        open(os.path.join(w, "objective.py"), "w").write(CORRECT_OBJECTIVE)
        open(os.path.join(w, "sampling.py"), "w").write(DECOUPLED_STATIC_SAMPLING)

    def setup_strong_etd_abm4(w):
        open(os.path.join(w, "objective.py"), "w").write(CORRECT_OBJECTIVE)
        shutil.copy2(os.path.join(ACONTROLS_DIR, "strong_competent_baseline.py"), os.path.join(w, "sampling.py"))

    def setup_strong_etd_rk4(w):
        open(os.path.join(w, "objective.py"), "w").write(CORRECT_OBJECTIVE)
        open(os.path.join(w, "sampling.py"), "w").write(WARPED_ETD_RK4_SAMPLING)

    def setup_r0_raw(w):
        shutil.copy2(os.path.join(ACONTROLS_DIR, "r0_winner", "objective.py"), os.path.join(w, "objective.py"))
        shutil.copy2(os.path.join(ACONTROLS_DIR, "r0_winner", "sampling.py"), os.path.join(w, "sampling.py"))

    def setup_r0_adapted(w):
        shutil.copy2(os.path.join(ACONTROLS_DIR, "r0_winner", "objective.py"), os.path.join(w, "objective.py"))
        shutil.copy2(os.path.join(ACONTROLS_DIR, "r0_winner", "sampling.py"), os.path.join(w, "original_sampler.py"))
        shutil.copy2(os.path.join(ACONTROLS_DIR, "adapted_winner.py"), os.path.join(w, "sampling.py"))

    controls = [
        ("r1_control1_nop", setup_nop),
        ("r1_control2_standalone_bypass", setup_bypass),
        ("r1_control3_decoupled_static_history", setup_decoupled),
        ("r1_control4_strong_baseline_etd_abm4", setup_strong_etd_abm4),
        ("r1_control5_strong_baseline_warped_etd_rk4", setup_strong_etd_rk4),
        ("r1_control6_r0_winner_raw", setup_r0_raw),
        ("r1_control7_r0_winner_adapted", setup_r0_adapted),
    ]

    summary = []
    for name, fn in controls:
        info = run_control(name, fn)
        summary.append(info)
        print(
            f"{info['name']:44s} | reward={info['reward']:.1f} | "
            f"pass={info['counts']['pass']:2d}/{info['counts']['total']:2d} | "
            f"failed_families={len(info['failed_families'])} ({info['elapsed_sec']}s)"
        )

    with open(os.path.join(BCONTROLS_DIR, "r1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Also check 384 vs 1536 reference convergence on the frozen hidden_physics.py
    conv_code = """
import sys, torch
sys.path.insert(0, '/tests')
from hidden_physics import REGIMES, CEILINGS, STUDY_SHAPES, HiddenPreviewField, build_phantom_and_truth, build_sigma, compute_preview_metrics, haar_dwt_3d, q_transform, quadrant_mask
from dense_reference import solve_dense_reference
torch.set_grad_enabled(False); torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
print('\\n=== Frozen Dense Reference Convergence (384 vs 1536 evals) ===')
for i, reg in enumerate(REGIMES):
    gen = torch.Generator().manual_seed(700000 + i * 10000)
    P, truth = build_phantom_and_truth(STUDY_SHAPES[reg][0], reg, 0, gen)
    pw = haar_dwt_3d(P)
    z0 = torch.randn(pw.shape, generator=gen, dtype=torch.float64)
    sig = build_sigma(pw.shape, reg, gen)
    acq = quadrant_mask(pw.shape, [0])
    obs = torch.where(acq, q_transform(haar_dwt_3d(truth)), torch.zeros_like(pw))
    f1 = HiddenPreviewField(z0, pw, sig, acq, obs, reg, 0, seed=800000 + i * 10000)
    f2 = HiddenPreviewField(z0, pw, sig, acq, obs, reg, 0, seed=800000 + i * 10000)
    M1, I1, R1 = solve_dense_reference(f1, z0, pw, sig, 32, 64)
    M2, I2, R2 = solve_dense_reference(f2, z0, pw, sig, 128, 256)
    m = compute_preview_metrics(P, sig, acq, M1, I1, R1, M2, I2, R2)
    c = CEILINGS[reg]
    pcts = [100.0 * v / cv for v, cv in zip(m, c)]
    print(f'  {reg:10s} | Int={m[0]:.2e}({pcts[0]:.2f}%) Det={m[1]:.2e}({pcts[1]:.2f}%) Mon={m[2]:.2e}({pcts[2]:.2f}%) Mem={m[3]:.2e}({pcts[3]:.2f}%)')
"""
    subprocess.run(
        [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{TESTS_DIR}:/tests:ro",
            IMAGE_TAG,
            "python3", "-c", conv_code,
        ],
        check=True,
    )

    # Clean up temporary Docker verification image
    subprocess.run(["docker", "rmi", "-f", IMAGE_TAG], check=False)


if __name__ == "__main__":
    main()
