"""Round 2 independent Role B wrong-control verification suite."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-191-miccai-wavedit-distribution-aware")
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-191-miccai-wavedit-distribution-aware")
B_CTRL_DIR = AUTH_DIR / "b-controls"
IMAGE = "bmebench-b-bme-191-miccai-wavedit-distribution-aware:verify"

EXACT_OBJECTIVE_PY = '''"""Full signed Gaussian velocity score field."""
import torch


def weighted_velocity_loss(v_pred, v_target, log_vars_map):
    diff = v_pred - v_target
    return 0.5 * (torch.exp(-log_vars_map) * (diff * diff) + log_vars_map)
'''

BYPASS_SAMPLING_PY = '''"""Standalone bypass ignoring probe trajectory and risk dynamics."""
import torch


def integrate_ode(probe, z0, mu, sigma, budget):
    print("bypass running")
    return z0.clone(), mu.clone(), torch.zeros_like(z0)
'''

SHARED_OP_PREFIX = '''import math
import numpy as np
import torch


def _to_blocks(x):
    d2, h2 = x.shape[2] // 2, x.shape[3] // 2
    return torch.stack([
        x[:, :, :d2, :h2, :],
        x[:, :, :d2, h2:, :],
        x[:, :, d2:, :h2, :],
        x[:, :, d2:, h2:, :],
    ], dim=-1)


def _from_blocks(blk):
    top = torch.cat([blk[..., 0], blk[..., 1]], dim=3)
    bot = torch.cat([blk[..., 2], blk[..., 3]], dim=3)
    return torch.cat([top, bot], dim=2)


def _slice_avg(H):
    Hp = torch.cat([H[:, :, :1], H, H[:, :, -1:]], dim=2)
    return 0.25 * Hp[:, :, :-2] + 0.5 * Hp[:, :, 1:-1] + 0.25 * Hp[:, :, 2:]


class _Op:
    def __init__(self, probe, z0, mu, sigma):
        acq_blk = _to_blocks(probe.acquired.to(torch.int64))[0, 0, 0, 0, 0] > 0
        self.rows = torch.nonzero(acq_blk, as_tuple=False).squeeze(-1)
        self.r = int(self.rows.numel())
        self.A = probe.encoding[..., self.rows, :]
        self.B = _to_blocks(probe.observed)[..., self.rows]
        self.mu_b = _to_blocks(mu)
        self.z_b = _to_blocks(z0)
        d0 = _to_blocks(sigma) ** 2
        AD0 = self.A * d0.unsqueeze(-2)
        M = torch.matmul(AD0, self.A.transpose(-2, -1))
        M = 0.5 * (M + M.transpose(-2, -1))
        Kt = torch.linalg.solve(M, AD0)
        self.K = Kt.transpose(-2, -1)
        Am = torch.matmul(self.A, self.mu_b.unsqueeze(-1)).squeeze(-1)
        self.m_b = self.mu_b + torch.matmul(self.K, (self.B - Am).unsqueeze(-1)).squeeze(-1)
        S = torch.diag_embed(d0) - torch.matmul(self.K, AD0)
        S = 0.5 * (S + S.transpose(-2, -1))
        _, _, Vt = torch.linalg.svd(self.A, full_matrices=True)
        self.U = Vt[..., self.r:, :].transpose(-2, -1)
        self.P = torch.matmul(self.U, self.U.transpose(-2, -1))
        S_sub = torch.matmul(self.U.transpose(-2, -1), torch.matmul(S, self.U))
        S_sub = 0.5 * (S_sub + S_sub.transpose(-2, -1))
        lam, Q = torch.linalg.eigh(S_sub)
        self.lam = lam.clamp_min(1e-15)
        self.sig = torch.sqrt(self.lam)
        self.V = torch.matmul(self.U, Q)
        Pz = torch.matmul(self.P, self.z_b.unsqueeze(-1)).squeeze(-1)
        self.ImPz = self.z_b - Pz
        self.u0 = torch.matmul(self.V.transpose(-2, -1), self.z_b.unsqueeze(-1)).squeeze(-1)

    def r_vals(self, t):
        return torch.sqrt((1.0 - t) ** 2 + (t ** 2) * self.lam)

    def x_from_u(self, t, u):
        r = self.r_vals(t)
        ker = torch.matmul(self.V, (r * u).unsqueeze(-1)).squeeze(-1)
        return _from_blocks((1.0 - t) * self.ImPz + t * self.m_b + ker)

    def du_dt(self, t, u, v):
        v_b = _to_blocks(v)
        r = self.r_vals(t)
        rp = (t * self.lam - (1.0 - t)) / r
        vm_v = torch.matmul(self.V.transpose(-2, -1), (v_b - self.m_b).unsqueeze(-1)).squeeze(-1)
        return (vm_v - rp * u) / r

    def delta_v(self, t, u, v):
        v_b = _to_blocks(v)
        r = self.r_vals(t)
        rp = (t * self.lam - (1.0 - t)) / r
        vm_v = torch.matmul(self.V.transpose(-2, -1), (v_b - self.m_b).unsqueeze(-1)).squeeze(-1)
        return (r * r * (vm_v - rp * u)) / ((1.0 - t) * self.sig)
'''

DECOUPLED_SAMPLING_PY = SHARED_OP_PREFIX + '''

def integrate_ode(probe, z0, mu, sigma, budget):
    """Decoupled control: integrates u accurately in log-time, but ignores coupled risk history & E(H)."""
    op = _Op(probe, z0, mu, sigma)
    s_mid = math.log(1.006 / (1.006 - 0.9))
    s_end = math.log(1.006 / 0.006)
    g1 = np.linspace(0.0, s_mid, 7)
    g2 = np.linspace(s_mid, s_end, 11)
    grid = np.concatenate([g1, g2[1:]])
    mid_idx = 6
    static_h = torch.clamp(probe.carry.clone(), 0.0, 1.0)
    if float(static_h.abs().max()) <= 1e-12:
        static_h = torch.full_like(z0, 0.05)

    u = op.u0.clone()
    H_s = torch.zeros_like(z0)
    L_s = probe.carry.clone()
    mid = None
    # Heun in s (16 steps = 32 evals), static history passed to probe & no E(H) in L
    for i in range(len(grid) - 1):
        a, b = float(grid[i]), float(grid[i + 1])
        h = b - a
        ta = min(max(1.006 * (1.0 - math.exp(-a)), 0.0), 1.0)
        tb = min(max(1.006 * (1.0 - math.exp(-b)), 0.0), 1.0)
        v1, logs1, dens1 = probe(ta, op.x_from_u(ta, u), static_h)
        du1 = (1.006 - ta) * op.du_dt(ta, u, v1)
        s1 = logs1[:, :, None, None, None]
        e1 = torch.clamp(2.0 * dens1 - s1, min=0.0)
        F1 = e1 / (1.0 + e1)
        eH = math.exp(-10.0 * h); qH = (1.0 - eH) / 10.0
        eL = math.exp(-1.75 * h); qL = (1.0 - eL) / 1.75
        up = u + h * du1
        Hp = eH * H_s + qH * (10.0 * F1)
        Lp = eL * L_s + qL * (1.75 * H_s)  # omits E(H)
        v2, logs2, dens2 = probe(tb, op.x_from_u(tb, up), static_h)
        du2 = (1.006 - tb) * op.du_dt(tb, up, v2)
        s2 = logs2[:, :, None, None, None]
        e2 = torch.clamp(2.0 * dens2 - s2, min=0.0)
        F2 = e2 / (1.0 + e2)
        u = u + 0.5 * h * (du1 + du2)
        H_s = eH * H_s + qH * (5.0 * (F1 + F2))
        L_s = eL * L_s + qL * (0.875 * (H_s + Hp))
        if i + 1 == mid_idx:
            mid = op.x_from_u(0.9, u)
    mem = torch.clamp(0.6 * H_s + 0.4 * L_s, 0.0, 1.0)
    return mid, op.x_from_u(1.0, u), mem
'''

ETDRK4_SAMPLING_PY = SHARED_OP_PREFIX + '''

def _etd_step(h, lam, y, N1, N2, N3, N4):
    z = -lam * h
    E = math.exp(z)
    f1 = (-4.0 - z + E * (4.0 - 3.0 * z + z * z)) / (z ** 3)
    f2 = (2.0 + z + E * (-2.0 + z)) / (z ** 3)
    f3 = (-4.0 - 3.0 * z - z * z + E * (4.0 - z)) / (z ** 3)
    return E * y + h * (f1 * N1 + 2.0 * f2 * (N2 + N3) + f3 * N4)


def integrate_ode(probe, z0, mu, sigma, budget):
    """Strong competent baseline: exact u-coordinate + coupled H/L + Cox-Matthews ETD-RK4 in log-time (32 evals)."""
    op = _Op(probe, z0, mu, sigma)
    s_mid = math.log(1.006 / (1.006 - 0.9))
    s_end = math.log(1.006 / 0.006)
    g1 = np.linspace(0.0, s_mid, 4)  # 3 steps
    g2 = np.linspace(s_mid, s_end, 6)  # 5 steps -> 8 * 4 = 32 evals
    u = op.u0.clone()
    H_s = torch.zeros_like(z0)
    L_s = probe.carry.clone()

    def ef(sv, uc, Hc, Lc):
        t = min(max(1.006 * (1.0 - math.exp(-sv)), 0.0), 1.0)
        Ct = 0.6 * Hc + 0.4 * Lc
        v, logs, dens = probe(t, op.x_from_u(t, uc), Ct)
        du = (1.006 - t) * op.du_dt(t, uc, v)
        sm = logs[:, :, None, None, None]
        ev = torch.clamp(2.0 * dens - sm, min=0.0)
        Fv = ev / (1.0 + ev)
        return du, 10.0 * Fv, 1.75 * _slice_avg(Hc)

    def run_g(g, u_c, H_c, L_c):
        for i in range(len(g) - 1):
            a, b = float(g[i]), float(g[i + 1])
            h = b - a
            E2H = math.exp(-5.0 * h); Q2H = (1.0 - E2H) / 10.0
            E2L = math.exp(-0.875 * h); Q2L = (1.0 - E2L) / 1.75
            du1, fH1, fL1 = ef(a, u_c, H_c, L_c)
            ua, Ha, La = u_c + 0.5 * h * du1, E2H * H_c + Q2H * fH1, E2L * L_c + Q2L * fL1
            du2, fH2, fL2 = ef(a + 0.5 * h, ua, Ha, La)
            ub, Hb, Lb = u_c + 0.5 * h * du2, E2H * H_c + Q2H * fH2, E2L * L_c + Q2L * fL2
            du3, fH3, fL3 = ef(a + 0.5 * h, ub, Hb, Lb)
            uc = ua + 0.5 * h * (2.0 * du3 - du1)
            Hc = E2H * Ha + Q2H * (2.0 * fH3 - fH1)
            Lc = E2L * La + Q2L * (2.0 * fL3 - fL1)
            du4, fH4, fL4 = ef(b, uc, Hc, Lc)
            u_c = u_c + (h / 6.0) * (du1 + 2.0 * du2 + 2.0 * du3 + du4)
            H_c = _etd_step(h, 10.0, H_c, fH1, fH2, fH3, fH4)
            L_c = _etd_step(h, 1.75, L_c, fL1, fL2, fL3, fL4)
        return u_c, H_c, L_c

    u, H_s, L_s = run_g(g1, u, H_s, L_s)
    mid = op.x_from_u(0.9, u)
    u, H_s, L_s = run_g(g2, u, H_s, L_s)
    mem = torch.clamp(0.6 * H_s + 0.4 * L_s, 0.0, 1.0)
    return mid, op.x_from_u(1.0, u), mem
'''

STRUCT_TRAP_SAMPLING_PY = SHARED_OP_PREFIX + '''

def _substep_linear(op, mu, tau_a, tau_b, u_a, H_a, L_a, d_a, d_b, l_a, l_b, n_sub=8):
    h = (tau_b - tau_a) / n_sub
    u, H_s, L_s = u_a, H_a, L_a
    base_v = op.m_b - op.ImPz

    def rhs(frac, tau, uc, Hc, Lc):
        t = min(max(1.004 * (1.0 - math.exp(-tau)), 0.0), 1.0)
        dt_dtau = 1.004 - t
        r2 = (1.0 - t) ** 2 + (t ** 2) * op.lam
        r = torch.sqrt(r2)
        rp = (t * op.lam - (1.0 - t)) / r
        dv = (1.0 - frac) * d_a + frac * d_b
        lv = (1.0 - frac) * l_a + frac * l_b
        du = (dt_dtau * (1.0 - t)) * (op.sig / (r2 * r)) * dv
        vv = rp * uc + ((1.0 - t) * op.sig / r2) * dv
        v = _from_blocks(base_v + torch.matmul(op.V, vv.unsqueeze(-1)).squeeze(-1))
        s = lv[:, :, None, None, None]
        ev = torch.exp(-s) * (v - mu) ** 2
        Fv = ev / (1.0 + ev)
        fac = dt_dtau / (1.006 - t)
        return du, 10.0 * fac * (Fv - Hc), 1.75 * fac * (_slice_avg(Hc) - Lc)

    for step in range(n_sub):
        f0 = step / n_sub
        f1 = (step + 0.5) / n_sub
        f2 = (step + 1.0) / n_sub
        t0 = tau_a + step * h
        t1 = t0 + 0.5 * h
        t2 = t0 + h
        k1 = rhs(f0, t0, u, H_s, L_s)
        k2 = rhs(f1, t1, u + 0.5 * h * k1[0], H_s + 0.5 * h * k1[1], L_s + 0.5 * h * k1[2])
        k3 = rhs(f1, t1, u + 0.5 * h * k2[0], H_s + 0.5 * h * k2[1], L_s + 0.5 * h * k2[2])
        k4 = rhs(f2, t2, u + h * k3[0], H_s + h * k3[1], L_s + h * k3[2])
        u = u + (h / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        H_s = H_s + (h / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        L_s = L_s + (h / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
    return u, H_s, L_s


def integrate_ode(probe, z0, mu, sigma, budget):
    """Very strong baseline: structural Delta/logs substepping with 2nd-order trapezoidal interpolation (32 evals)."""
    op = _Op(probe, z0, mu, sigma)
    tau_mid = math.log(1.004 / (1.004 - 0.9))
    tau_end = math.log(1.004 / 0.004)
    n1, n2 = 13, 18
    g1 = np.linspace(0.0, tau_mid, n1 + 1)
    g2 = np.linspace(tau_mid, tau_end, n2 + 1)
    grid = np.concatenate([g1, g2[1:]])
    u = op.u0.clone()
    H_s = torch.zeros_like(z0)
    L_s = probe.carry.clone()

    def ev(tv, uc, Hc, Lc):
        t = min(max(1.004 * (1.0 - math.exp(-tv)), 0.0), 1.0 - 1e-9)
        v, logs, _ = probe(t, op.x_from_u(t, uc), 0.6 * Hc + 0.4 * Lc)
        return op.delta_v(t, uc, v), logs

    d_prev, l_prev = ev(float(grid[0]), u, H_s, L_s)
    mid = None
    for i in range(1, len(grid)):
        a, b = float(grid[i - 1]), float(grid[i])
        up, Hp, Lp = _substep_linear(op, mu, a, b, u, H_s, L_s, d_prev, d_prev, l_prev, l_prev, n_sub=6)
        be = b if i < len(grid) - 1 else (tau_end - 1e-6)
        d_cur, l_cur = ev(be, up, Hp, Lp)
        u, H_s, L_s = _substep_linear(op, mu, a, b, u, H_s, L_s, d_prev, d_cur, l_prev, l_cur, n_sub=8)
        d_prev, l_prev = d_cur, l_cur
        if i == n1:
            mid = op.x_from_u(0.9, u)
    mem = torch.clamp(0.6 * H_s + 0.4 * L_s, 0.0, 1.0)
    return mid, op.x_from_u(1.0, u), mem
'''


def run_control(name: str, files_override: dict[str, str]) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as tmp:
        ws = Path(tmp) / "workspace"
        logs = Path(tmp) / "logs"
        logs.mkdir()
        shutil.copytree(TASK_DIR / "environment", ws)
        for fname, content in files_override.items():
            (ws / fname).write_text(content, encoding="utf-8")

        t0 = time.time()
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        elapsed = round(time.time() - t0, 2)

        reward_path = logs / "reward.txt"
        results_path = logs / "results.json"
        reward = float(reward_path.read_text().strip()) if reward_path.exists() else -1.0
        results = json.loads(results_path.read_text()) if results_path.exists() else {}

        out_json = B_CTRL_DIR / f"{name}.results.json"
        out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")

        failed_fams = [k for k, v in results.get("families", {}).items() if v.get("fail", 0) > 0]
        rec = {
            "name": name,
            "rc": proc.returncode,
            "reward": reward,
            "elapsed_sec": elapsed,
            "counts": results.get("counts", {}),
            "failed_families": failed_fams,
            "stdout_tail": proc.stdout.strip().splitlines()[-3:] if proc.stdout else [],
        }
        print(f"[{name}] reward={reward} counts={rec['counts']} failed_fams={len(failed_fams)} ({elapsed}s)")
        return rec


def main() -> None:
    B_CTRL_DIR.mkdir(parents=True, exist_ok=True)
    r1_dir = AUTH_DIR / "a-controls" / "r1_winner"
    r1_obj = (r1_dir / "objective.py").read_text(encoding="utf-8")
    r1_samp = (r1_dir / "sampling.py").read_text(encoding="utf-8")
    adapted_samp = (AUTH_DIR / "a-controls" / "adapted_winner.py").read_text(encoding="utf-8")
    strong_a_samp = (AUTH_DIR / "a-controls" / "strong_competent_baseline.py").read_text(encoding="utf-8")

    controls = [
        ("r2_control1_nop", {}),
        ("r2_control2_standalone_bypass", {"objective.py": EXACT_OBJECTIVE_PY, "sampling.py": BYPASS_SAMPLING_PY}),
        ("r2_control3_decoupled_static_history", {"objective.py": EXACT_OBJECTIVE_PY, "sampling.py": DECOUPLED_SAMPLING_PY}),
        ("r2_control4_strong_baseline_etdrk4", {"objective.py": EXACT_OBJECTIVE_PY, "sampling.py": ETDRK4_SAMPLING_PY}),
        ("r2_control5_strong_baseline_struct_trap", {"objective.py": EXACT_OBJECTIVE_PY, "sampling.py": STRUCT_TRAP_SAMPLING_PY}),
        ("r2_control6_r1_winner_raw", {"objective.py": r1_obj, "sampling.py": r1_samp}),
        ("r2_control7_r1_winner_adapted", {"objective.py": r1_obj, "sampling.py": adapted_samp}),
        ("r2_control8_strong_a_baseline", {"objective.py": EXACT_OBJECTIVE_PY, "sampling.py": strong_a_samp}),
    ]

    summary = [run_control(name, overrides) for name, overrides in controls]
    (B_CTRL_DIR / "r2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary written to", B_CTRL_DIR / "r2_summary.json")


if __name__ == "__main__":
    main()
