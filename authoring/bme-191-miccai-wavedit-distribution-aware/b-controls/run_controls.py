"""Independent wrong controls for Role B discrimination testing."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-191-miccai-wavedit-distribution-aware")
TESTS_DIR = TASK_DIR / "tests"
IMAGE = "bmebench-b-bme-191-miccai-wavedit-distribution-aware:verify"

CORRECT_OBJECTIVE = '''"""Spatial Gaussian negative log velocity score."""
import torch


def weighted_velocity_loss(v_pred, v_target, log_vars_map):
    s = torch.clamp(log_vars_map, min=-10.0, max=10.0)
    return 0.5 * (torch.exp(-s) * (v_pred - v_target) ** 2 + s)
'''

# Control 2: standalone_bypass (modifies both files, tries to bypass velocity field dynamics with nominal closed form)
BYPASS_SAMPLING = '''"""Nominal closed-form bypass ignoring partial-volume field evolution."""
import torch


def integrate_ode(probe, z0, mu, sigma, budget):
    _, _, d0 = probe(0.0, z0)
    s_mid = torch.sqrt(torch.tensor(0.01, dtype=z0.dtype) + (0.9 * sigma) ** 2)
    mid = 0.9 * mu + s_mid * z0
    final = mu + sigma * z0
    cost = torch.clamp(d0, min=-5.0)
    return mid, final, cost
'''

# Control 3: decoupled_or_static (uniform 16-step Heun + trapezoidal risk, ignores stiffness & u-space)
UNIFORM_HEUN_SAMPLING = '''"""Uniform Heun integrator with trapezoidal risk quadrature."""
import torch


def integrate_ode(probe, z0, mu, sigma, budget):
    # 15 Heun steps: 10 on [0, 0.9] and 5 on [0.9, 1.0] -> 16 nodes, 31 calls (PECE)
    g1 = torch.linspace(0.0, 0.9, 11).tolist()
    g2 = torch.linspace(0.9, 1.0, 6).tolist()
    ts = g1[:-1] + g2
    x = z0.clone()
    cost = torch.zeros_like(z0)
    mid = None
    v_cur, _, d_cur = probe(ts[0], x)
    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        h = t1 - t0
        x_pred = torch.clamp(x + h * v_cur, min=-31.5, max=31.5)
        v_pred, _, d_pred = probe(t1, x_pred)
        x = x + 0.5 * h * (v_cur + v_pred)
        cost = cost + 0.5 * h * (d_cur + d_pred)
        if abs(t1 - 0.9) < 1e-12:
            mid = x.clone()
        if i < len(ts) - 2:
            v_cur, _, d_cur = probe(t1, torch.clamp(x, min=-31.5, max=31.5))
    return mid, x, torch.clamp(cost, min=-5.0)
'''

# Control 4: strong_competent_baseline (log-stretched 8-step RK4 in exact u(t) coordinates + RK4 Simpson risk = 32 calls)
STRONG_BASELINE_U_RK4 = '''"""Strong competent baseline: RK4 in normalized u(t) coordinates on log-stretched grid."""
import math
import torch


def _make_log_grid(n1, n2, eps=0.004):
    s0 = math.log(1.0 + eps)
    sm = math.log(0.1 + eps)
    s1 = math.log(eps)
    g1 = [1.0 + eps - math.exp(s0 + (sm - s0) * i / n1) for i in range(n1 + 1)]
    g1[0] = 0.0
    g1[-1] = 0.9
    g2 = [1.0 + eps - math.exp(sm + (s1 - sm) * i / n2) for i in range(n2 + 1)]
    g2[0] = 0.9
    g2[-1] = 1.0
    return g1[:-1] + g2


def _eval_u(probe, mu, sigma, t, u):
    s2 = (1.0 - t) ** 2 + (t * sigma) ** 2
    s = torch.sqrt(s2)
    x = t * mu + s * u
    v, _, d = probe(t, x)
    v_nom = mu + ((t * sigma ** 2 - (1.0 - t)) / s) * u
    du = (v - v_nom) / s
    return du, d


def integrate_ode(probe, z0, mu, sigma, budget):
    ts = _make_log_grid(3, 5, eps=0.004)  # 8 RK4 steps = 32 calls
    u = z0.clone()
    cost = torch.zeros_like(z0)
    mid = None
    for i in range(len(ts) - 1):
        t0, t1 = ts[i], ts[i + 1]
        h = t1 - t0
        tm = 0.5 * (t0 + t1)
        k1, d1 = _eval_u(probe, mu, sigma, t0, u)
        k2, d2 = _eval_u(probe, mu, sigma, tm, u + 0.5 * h * k1)
        k3, d3 = _eval_u(probe, mu, sigma, tm, u + 0.5 * h * k2)
        k4, d4 = _eval_u(probe, mu, sigma, t1, u + h * k3)
        u = u + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        cost = cost + (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
        if abs(t1 - 0.9) < 1e-12:
            u_mid = z0 + torch.clamp(u - z0, min=-3.0, max=3.0)
            s_mid = torch.sqrt(torch.tensor(0.01, dtype=z0.dtype) + (0.9 * sigma) ** 2)
            mid = 0.9 * mu + s_mid * u_mid
    u_fin = z0 + torch.clamp(u - z0, min=-3.0, max=3.0)
    final = mu + sigma * u_fin
    return mid, final, torch.clamp(cost, min=-5.0)
'''

# Control 5: strong_competent_baseline_abm4_u (32-call ABM4 in u(t) without exact d_eta exponential weight!)
STRONG_BASELINE_U_ABM4 = '''"""Strong competent baseline B: 32-call 4th-order ABM4 in u(t) on log-stretched tau coordinate."""
import math
import torch


def _poly_weights(nodes, a, b):
    gl_x = [-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526]
    gl_w = [0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538]
    m = len(nodes)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    ws = [0.0 for _ in range(m)]
    for gx, gw in zip(gl_x, gl_w):
        z = mid + half * gx
        for j in range(m):
            num = 1.0
            den = 1.0
            for k in range(m):
                if k != j:
                    num *= z - nodes[k]
                    den *= nodes[j] - nodes[k]
            ws[j] += (half * gw) * (num / den)
    return ws


def _eval_u(probe, mu, sigma, t, u):
    s2 = (1.0 - t) ** 2 + (t * sigma) ** 2
    s = torch.sqrt(s2)
    x = t * mu + s * u
    v, _, d = probe(t, x)
    v_nom = mu + ((t * sigma ** 2 - (1.0 - t)) / s) * u
    return (v - v_nom) / s, d


def integrate_ode(probe, z0, mu, sigma, budget):
    eps = 0.004
    s0, sm, s1 = math.log(1.0 + eps), math.log(0.1 + eps), math.log(eps)
    n1, n2 = 12, 19
    u = z0.clone()
    t_all, d_all = [], []
    mid = None
    last_du = None

    for seg, (sa, sb, n) in enumerate([(s0, sm, n1), (sm, s1, n2)]):
        taus = [i / n for i in range(n + 1)]
        ts = [1.0 + eps - math.exp(sa + (sb - sa) * tau) for tau in taus]
        dtdt = [-(sb - sa) * math.exp(sa + (sb - sa) * tau) for tau in taus]
        if seg == 0:
            ts[0], ts[-1] = 0.0, 0.9
            du0, d0 = _eval_u(probe, mu, sigma, ts[0], u)
            t_all.append(ts[0])
            d_all.append(d0)
            tau_h = [0.0]
            f_h = [du0 * dtdt[0]]
        else:
            ts[0], ts[-1] = 0.9, 1.0
            tau_h = [0.0]
            f_h = [last_du * dtdt[0]]

        for i in range(n):
            ta, tb = taus[i], taus[i + 1]
            m = min(4, len(tau_h))
            wp = _poly_weights(tau_h[-m:], ta, tb)
            u_p = u + sum(w * f for w, f in zip(wp, f_h[-m:]))
            du_n, d_n = _eval_u(probe, mu, sigma, ts[i + 1], u_p)
            f_n = du_n * dtdt[i + 1]
            mc = min(4, len(tau_h) + 1)
            wc = _poly_weights((tau_h[-(mc - 1):] if mc > 1 else []) + [tb], ta, tb)
            u = u + sum(w * f for w, f in zip(wc, (f_h[-(mc - 1):] if mc > 1 else []) + [f_n]))
            tau_h.append(tb)
            f_h.append(f_n)
            t_all.append(ts[i + 1])
            d_all.append(d_n)
            last_du = du_n

        if seg == 0:
            u_m = z0 + torch.clamp(u - z0, min=-3.0, max=3.0)
            mid = 0.9 * mu + torch.sqrt(torch.tensor(0.01, dtype=z0.dtype) + (0.9 * sigma) ** 2) * u_m

    u_f = z0 + torch.clamp(u - z0, min=-3.0, max=3.0)
    final = mu + sigma * u_f
    # Cubic quadrature for cost
    cost = torch.zeros_like(z0)
    nn = len(t_all)
    for i in range(nn - 1):
        if i == 0:
            idx = [0, 1, 2, 3]
        elif i >= nn - 2:
            idx = [nn - 4, nn - 3, nn - 2, nn - 1]
        else:
            idx = [i - 1, i, i + 1, i + 2]
        w = _poly_weights([t_all[k] for k in idx], t_all[i], t_all[i + 1])
        for wk, k in zip(w, idx):
            cost = cost + wk * d_all[k]
    return mid, final, torch.clamp(cost, min=-5.0)
'''

# Sanity positive check (blind independent optimal solver derived strictly from CONTRACT.md)
BLIND_OPTIMAL_SAMPLING = '''"""Blind independent ETD-ABM4 integrator in exact d_eta measure with cubic risk quadrature."""
import math
import torch


def _make_log_grid(n1, n2, eps=0.0035):
    s0 = math.log(1.0 + eps)
    sm = math.log(0.1 + eps)
    s1 = math.log(eps)
    g1 = [1.0 + eps - math.exp(s0 + (sm - s0) * i / n1) for i in range(n1 + 1)]
    g1[0] = 0.0
    g1[-1] = 0.9
    g2 = [1.0 + eps - math.exp(sm + (s1 - sm) * i / n2) for i in range(n2 + 1)]
    g2[0] = 0.9
    g2[-1] = 1.0
    return g1[:-1] + g2


def _eta(t, sigma):
    return (t * sigma) / torch.sqrt((1.0 - t) ** 2 + (t * sigma) ** 2)


def _poly_weights(nodes, a, b):
    gl_x = [-0.8611363115940526, -0.3399810435848563, 0.3399810435848563, 0.8611363115940526]
    gl_w = [0.3478548451374538, 0.6521451548625461, 0.6521451548625461, 0.3478548451374538]
    m = len(nodes)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    ws = [torch.zeros_like(a) if isinstance(a, torch.Tensor) else 0.0 for _ in range(m)]
    for gx, gw in zip(gl_x, gl_w):
        z = mid + half * gx
        for j in range(m):
            num = 1.0
            den = 1.0
            for k in range(m):
                if k != j:
                    num = num * (z - nodes[k])
                    den = den * (nodes[j] - nodes[k])
            ws[j] = ws[j] + (half * gw) * (num / den)
    return ws


def _eval_delta(probe, mu, sigma, t, u):
    s2 = (1.0 - t) ** 2 + (t * sigma) ** 2
    s = torch.sqrt(s2)
    x = t * mu + s * u
    v, _, d = probe(t, x)
    v_nom = mu + ((t * sigma ** 2 - (1.0 - t)) / s) * u
    delta = (s2 / ((1.0 - t) * sigma)) * (v - v_nom)
    return delta, d


def integrate_ode(probe, z0, mu, sigma, budget):
    ts = _make_log_grid(12, 19, eps=0.0035)
    u = z0.clone()
    mid = None
    t_h, e_h, f_h, d_h = [], [], [], []
    f0, d0 = _eval_delta(probe, mu, sigma, ts[0], u)
    t_h.append(ts[0])
    e_h.append(_eta(ts[0], sigma))
    f_h.append(f0)
    d_h.append(d0)

    for i in range(len(ts) - 1):
        ta, tb = ts[i], ts[i + 1]
        tb_q = tb if tb < 1.0 else 1.0 - 1e-8
        ea = e_h[-1]
        eb = _eta(tb_q, sigma)
        eb_exact = _eta(tb, sigma)
        m = min(4, len(e_h))
        wp = _poly_weights(e_h[-m:], ea, eb_exact)
        u_p = u + sum(w * f for w, f in zip(wp, f_h[-m:]))
        f_n, d_n = _eval_delta(probe, mu, sigma, tb_q, u_p)
        mc = min(4, len(e_h) + 1)
        ec = (e_h[-(mc - 1):] if mc > 1 else []) + [eb]
        fc = (f_h[-(mc - 1):] if mc > 1 else []) + [f_n]
        wc = _poly_weights(ec, ea, eb_exact)
        u = u + sum(w * f for w, f in zip(wc, fc))
        t_h.append(tb_q)
        e_h.append(eb)
        f_h.append(f_n)
        d_h.append(d_n)
        if abs(tb - 0.9) < 1e-12:
            u_m = z0 + torch.clamp(u - z0, min=-3.0, max=3.0)
            mid = 0.9 * mu + torch.sqrt(torch.tensor(0.01, dtype=z0.dtype) + (0.9 * sigma) ** 2) * u_m

    u_f = z0 + torch.clamp(u - z0, min=-3.0, max=3.0)
    final = mu + sigma * u_f
    t_quad = t_h[:-1] + [1.0]
    cost = torch.zeros_like(z0)
    nn = len(t_quad)
    for i in range(nn - 1):
        if i == 0:
            idx = [0, 1, 2, 3]
        elif i >= nn - 2:
            idx = [nn - 4, nn - 3, nn - 2, nn - 1]
        else:
            idx = [i - 1, i, i + 1, i + 2]
        w = _poly_weights([t_quad[k] for k in idx], t_quad[i], t_quad[i + 1])
        for wk, k in zip(w, idx):
            cost = cost + wk * d_h[k]
    return mid, final, torch.clamp(cost, min=-5.0)
'''

CONTROLS = [
    ("control1_nop", None, None, 0.0),
    ("control2_standalone_bypass", CORRECT_OBJECTIVE, BYPASS_SAMPLING, 0.0),
    ("control3_decoupled_uniform_heun", CORRECT_OBJECTIVE, UNIFORM_HEUN_SAMPLING, 0.0),
    ("control4_strong_baseline_u_rk4", CORRECT_OBJECTIVE, STRONG_BASELINE_U_RK4, 0.0),
    ("control5_strong_baseline_u_abm4", CORRECT_OBJECTIVE, STRONG_BASELINE_U_ABM4, 0.0),
    ("blind_positive_etd_abm4", CORRECT_OBJECTIVE, BLIND_OPTIMAL_SAMPLING, 1.0),
]


def run_control(name: str, obj_src: str | None, samp_src: str | None):
    with tempfile.TemporaryDirectory(prefix=f"bme191-{name}-") as td:
        td_path = Path(td)
        logs_dir = td_path / "logs"
        logs_dir.mkdir()
        mounts = [
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs_dir}:/logs/verifier",
        ]
        if obj_src is not None:
            p = td_path / "objective.py"
            p.write_text(obj_src, encoding="utf-8")
            mounts += ["-v", f"{p}:/workspace/objective.py:ro"]
        if samp_src is not None:
            p = td_path / "sampling.py"
            p.write_text(samp_src, encoding="utf-8")
            mounts += ["-v", f"{p}:/workspace/sampling.py:ro"]

        cmd = [
            "docker", "run", "--rm", "--cpus=2", "--network=none",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            *mounts,
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        reward = float((logs_dir / "reward.txt").read_text().strip())
        results = json.loads((logs_dir / "results.json").read_text())
        return reward, results, res.returncode


def main():
    out_dir = Path("/data/shared/benchmarks/bme-bench/authoring/bme-191-miccai-wavedit-distribution-aware/b-controls")
    summary = {}
    all_match = True
    for name, obj_src, samp_src, expected in CONTROLS:
        reward, results, rc = run_control(name, obj_src, samp_src)
        (out_dir / f"{name}.results.json").write_text(json.dumps(results, indent=2) + "\n")
        cnt = results["counts"]
        fams_failed = [k for k, v in results["families"].items() if not v["passed"]]
        ok = abs(reward - expected) < 1e-9
        if not ok:
            all_match = False
        summary[name] = {
            "reward": reward,
            "expected": expected,
            "matched": ok,
            "counts": cnt,
            "elapsed_sec": results.get("elapsed_sec"),
            "failed_families": fams_failed,
        }
        print(
            f"{name:34s} | reward={reward:.1f} (exp {expected:.1f}) | "
            f"pass={cnt['pass']}/{cnt['total']} | fail={cnt['fail']} | "
            f"sec={results.get('elapsed_sec')} | failed_fams={fams_failed}"
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    sys.exit(0 if all_match else 1)


if __name__ == "__main__":
    main()
