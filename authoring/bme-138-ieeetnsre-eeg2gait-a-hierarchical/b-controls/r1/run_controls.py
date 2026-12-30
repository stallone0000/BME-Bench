"""Generate and execute >= 6 independent wrong controls against the frozen Round 1 verifier."""
import json
import os
import shutil
import subprocess
import sys

TASK_DIR = "/data/shared/benchmarks/bme-bench/tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical"
ENV_DIR = os.path.join(TASK_DIR, "environment")
TESTS_DIR = os.path.join(TASK_DIR, "tests")
OUT_DIR = "/data/shared/benchmarks/bme-bench/authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical/b-controls/r1"


def splice_edit(src_path, new_body):
    with open(src_path, "r", encoding="utf-8") as f:
        text = f.read()
    b_idx = text.index("# BEGIN EDIT")
    b_nl = text.index("\n", b_idx) + 1
    e_idx = text.index("# END EDIT")
    e_line = text.rfind("\n", 0, e_idx) + 1
    lines = []
    for ln in new_body.strip("\n").splitlines():
        if ln.strip() == "":
            lines.append("")
        else:
            lines.append("        " + ln)
    return text[:b_nl] + "\n".join(lines) + "\n" + text[e_line:]


EXACT_CAUSAL_DECODE_BODY = """
n = len(tokens)
kernels = graph.firstLayer[1].weight[:, 0, 0, :].detach().numpy().astype(np.float64)
adjs = graph.get_adj(self_loop=True).detach().numpy().astype(np.float64)
adj0, adj1 = adjs[0], adjs[1]
W1 = graph.GE1.layers[0].linear.weight.detach().numpy().astype(np.float64)
W2a = graph.GE2.layers[0].linear.weight.detach().numpy().astype(np.float64)
W2b = graph.GE2.layers[1].linear.weight.detach().numpy().astype(np.float64)
Wsp = graph.spatialLayer.weight[:, 0, :, 0].detach().numpy().astype(np.float64)
h0 = kernels[:, 9]
past_m = np.zeros((9, 59), dtype=np.float64)
a_out = np.zeros((n, 6), dtype=np.float64)
z_prev = np.zeros(12, dtype=np.float64)
dx0 = lead[:, None, :] * h0[None, :, None]
a0_dx = np.einsum('ij,jfk->ifk', adj0, dx0)
a1_dx = np.einsum('ij,jfk->ifk', adj1, dx0)
w1_a0_dx = np.einsum('ifk,gf->igk', a0_dx, W1)
w2a_a1_dx = np.einsum('ifk,gf->igk', a1_dx, W2a)
for t in range(n):
    past_conv = past_m.T @ kernels[:, :9].T
    z_cur = z_prev.copy()
    for _ in range(4):
        m_t = lead @ z_cur
        x0 = past_conv + m_t[:, None] * h0[None, :]
        u1 = (adj0 @ x0) @ W1.T
        m1 = (u1 > 0.0).astype(np.float64)
        g1 = u1 * m1
        u2a = (adj1 @ x0) @ W2a.T
        m2a = (u2a > 0.0).astype(np.float64)
        g2a = u2a * m2a
        u2b = (adj1 @ g2a) @ W2b.T
        m2b = (u2b > 0.0).astype(np.float64)
        g2 = u2b * m2b
        x_tot = x0 + 0.5 * (g1 + g2)
        tok_hat = np.einsum('fc,cf->f', Wsp, x_tot)
        err = tokens[t] - tok_hat
        if np.max(np.abs(err)) < 1e-7:
            break
        dg1 = w1_a0_dx * m1[:, :, None]
        dg2a = w2a_a1_dx * m2a[:, :, None]
        a1_dg2a = np.einsum('ij,jfk->ifk', adj1, dg2a)
        dg2 = np.einsum('ifk,gf->igk', a1_dg2a, W2b) * m2b[:, :, None]
        dx_tot = dx0 + 0.5 * (dg1 + dg2)
        J = np.einsum('fc,cfk->fk', Wsp, dx_tot)
        z_cur = z_cur + np.linalg.solve(J + 1e-6 * np.eye(12), err)
    z_prev = z_cur
    m_cur = lead @ z_cur
    past_m[:-1] = past_m[1:]
    past_m[-1] = m_cur
    for s_idx in range(2):
        zb = z_cur[6 * s_idx : 6 * s_idx + 6]
        phi = np.arctan2(zb[1], zb[0])
        r = np.hypot(zb[0], zb[1])
        for _ in range(2):
            c1, s1 = np.cos(phi), np.sin(phi)
            c2, s2 = np.cos(2.0 * phi), np.sin(2.0 * phi)
            c3, s3 = np.cos(3.0 * phi), np.sin(3.0 * phi)
            u = np.array([c1, s1, c2, s2, c3, s3])
            du = np.array([-s1, c1, -2.0 * s2, 2.0 * c2, -3.0 * s3, 3.0 * c3])
            r = np.clip((u @ zb) / 3.0, 0.45, 1.40)
            res = zb - r * u
            phi += (r * (du @ res)) / (14.0 * r * r + 1e-8)
        H = np.array([
            np.cos(phi), np.sin(phi), np.cos(2.0 * phi), np.sin(2.0 * phi),
            np.cos(3.0 * phi), np.sin(3.0 * phi), np.cos(4.0 * phi), np.sin(4.0 * phi),
        ])
        a_out[t, 3 * s_idx : 3 * s_idx + 3] = atlas[s_idx, 0] + r * (H @ atlas[s_idx, 1:])
a_out[:, [0, 3]] = np.clip(a_out[:, [0, 3]], -28.0, 54.0)
a_out[:, [1, 4]] = np.clip(a_out[:, [1, 4]], -6.0, 82.0)
a_out[:, [2, 5]] = np.clip(a_out[:, [2, 5]], -30.0, 24.0)
return a_out
"""

LINEAR_BYPASS_DECODE_BODY = """
# Ignores hierarchical nonlinear GCN branches (GE1/GE2) and inverts only the linear 10-tap firstLayer
n = len(tokens)
kernels = graph.firstLayer[1].weight[:, 0, 0, :].detach().numpy().astype(np.float64)
h0 = kernels[:, 9]
past_z = np.zeros((9, 12), dtype=np.float64)
a_out = np.zeros((n, 6), dtype=np.float64)
for t in range(n):
    past_contrib = np.sum(past_z * kernels[:, :9].T, axis=0)
    z_cur = (tokens[t] - past_contrib) / (h0 + 1e-8)
    past_z[:-1] = past_z[1:]
    past_z[-1] = z_cur
    for s_idx in range(2):
        zb = z_cur[6 * s_idx : 6 * s_idx + 6]
        phi = np.arctan2(zb[1], zb[0])
        r = np.clip(np.hypot(zb[0], zb[1]), 0.45, 1.40)
        H = np.array([
            np.cos(phi), np.sin(phi), np.cos(2.0 * phi), np.sin(2.0 * phi),
            np.cos(3.0 * phi), np.sin(3.0 * phi), np.cos(4.0 * phi), np.sin(4.0 * phi),
        ])
        a_out[t, 3 * s_idx : 3 * s_idx + 3] = atlas[s_idx, 0] + r * (H @ atlas[s_idx, 1:])
a_out[:, [0, 3]] = np.clip(a_out[:, [0, 3]], -28.0, 54.0)
a_out[:, [1, 4]] = np.clip(a_out[:, [1, 4]], -6.0, 82.0)
a_out[:, [2, 5]] = np.clip(a_out[:, [2, 5]], -30.0, 24.0)
return a_out
"""

DECOUPLED_STATIC_STAGE1 = """
# Ignores cap displacement (d=0), pops, high-impedance, and temporal dynamics
n = len(eeg)
inv_sig2 = 1.0 / (sigma ** 2)
z_out = np.zeros((n, 12), dtype=np.float64)
d_out = np.zeros((n, 2), dtype=np.float64)
z_prev = np.zeros(12, dtype=np.float64)
for t in range(n):
    y = eeg[t]
    obs = np.isfinite(y)
    if obs.sum() >= 20:
        A = np.hstack([lead[obs], nuisance[obs]])
        Aw = A * inv_sig2[obs, None]
        zb = np.linalg.solve(Aw.T @ A + np.diag([0.05]*12 + [1e-5]*8), Aw.T @ y[obs])
        z_prev = np.clip(zb[:12], -1.55, 1.55)
    z_out[t] = z_prev
return z_out, d_out
"""

STRONG_COMPETENT_STAGE1 = """
# Genuinely competent causal Huber-IRLS + alternating (z, b, d) + EWMA smoothing + manifold projection
n = len(eeg)
inv_sig2 = 1.0 / (sigma ** 2)
z_out = np.zeros((n, 12), dtype=np.float64)
d_out = np.zeros((n, 2), dtype=np.float64)
z_ema = np.zeros(12, dtype=np.float64)
d_ema = np.zeros(2, dtype=np.float64)
for t in range(n):
    y = eeg[t]
    obs = np.isfinite(y)
    if obs.sum() >= 22:
        d_cur = d_ema.copy()
        z_cur = z_ema.copy()
        w = inv_sig2[obs].copy()
        for it in range(3):
            L_d = lead[obs] + d_cur[0] * gradient[0, obs] + d_cur[1] * gradient[1, obs]
            A = np.hstack([L_d, nuisance[obs]])
            Aw = A * w[:, None]
            reg = np.diag([0.08] * 12 + [1e-5] * 8)
            rhs = Aw.T @ y[obs]
            rhs[:12] += 0.08 * z_ema
            zb = np.linalg.solve(Aw.T @ A + reg, rhs)
            z_cur = zb[:12]
            b_cur = zb[12:]
            res = y[obs] - (L_d @ z_cur + nuisance[obs] @ b_cur)
            s_res = np.abs(res) / sigma[obs]
            w = inv_sig2[obs] * np.where(s_res <= 2.5, 1.0, (2.5 / s_res) ** 2)
            G = np.column_stack([gradient[0, obs] @ z_cur, gradient[1, obs] @ z_cur])
            r_d = y[obs] - (lead[obs] @ z_cur + nuisance[obs] @ b_cur)
            Gw = G * w[:, None]
            d_cur = np.linalg.solve(Gw.T @ G + 0.15 * np.eye(2), Gw.T @ r_d + 0.15 * d_ema)
            d_cur = np.clip(d_cur, -4.8, 4.8)
        z_ema = 0.55 * z_ema + 0.45 * z_cur if t > 0 else z_cur
        d_ema = 0.70 * d_ema + 0.30 * d_cur if t > 0 else d_cur
    z_out[t] = np.clip(z_ema, -1.55, 1.55)
    d_out[t] = np.clip(d_ema, -4.95, 4.95)
return z_out, d_out
"""

STRONG_EKF_STAGE1 = """
# Strong causal 8-D EKF on (phi_L, omega_L, r_L, phi_R, omega_R, r_R, dx, dy) with standard Huber weighting
# (no abrupt-slip change-point covariance reset, no high-impedance gain estimation, no pop RC transient state)
n = len(eeg)
inv_sig2 = 1.0 / (sigma ** 2)
def z_and_jac(pL, rL, pR, rR):
    z = np.empty(12); J = np.zeros((12, 4))
    for k in range(1, 4):
        cL, sL = np.cos(k * pL), np.sin(k * pL)
        cR, sR = np.cos(k * pR), np.sin(k * pR)
        iL = 2 * (k - 1); iR = 6 + iL
        z[iL] = rL * cL; z[iL + 1] = rL * sL
        z[iR] = rR * cR; z[iR + 1] = rR * sR
        J[iL, 0] = -k * rL * sL; J[iL + 1, 0] = k * rL * cL
        J[iL, 1] = cL;           J[iL + 1, 1] = sL
        J[iR, 2] = -k * rR * sR; J[iR + 1, 2] = k * rR * cR
        J[iR, 3] = cR;           J[iR + 1, 3] = sR
    return z, J
obs0 = np.isfinite(eeg[0])
A0 = np.hstack([lead[obs0], nuisance[obs0]])
Aw0 = A0 * inv_sig2[obs0, None]
z0 = np.linalg.lstsq(Aw0.T @ A0 + 1e-4 * np.eye(20), Aw0.T @ eeg[0, obs0], rcond=None)[0][:12]
x = np.array([
    np.arctan2(z0[1], z0[0]), 2.0 * np.pi * 1.0, np.clip(np.hypot(z0[0], z0[1]), 0.55, 1.30),
    np.arctan2(z0[7], z0[6]), 2.0 * np.pi * 1.0, np.clip(np.hypot(z0[6], z0[7]), 0.55, 1.30),
    0.0, 0.0
], dtype=np.float64)
P = np.diag([0.25, 4.0, 0.15, 0.25, 4.0, 0.15, 3.0, 3.0])
F = np.eye(8); F[0, 1] = 0.01; F[3, 4] = 0.01
Q = np.diag([1e-6, 0.03, 8e-6, 1e-6, 0.03, 8e-6, 2.5e-3, 2.5e-3])
z_out = np.zeros((n, 12), dtype=np.float64)
d_out = np.zeros((n, 2), dtype=np.float64)
for t in range(n):
    if t > 0:
        x = F @ x
        P = F @ P @ F.T + Q
        om = 0.5 * (x[1] + x[4])
        x[1] = 0.96 * x[1] + 0.04 * om
        x[4] = 0.96 * x[4] + 0.04 * om
    yr = eeg[t]
    obs = np.isfinite(yr)
    no = int(obs.sum())
    if no >= 14:
        xc = x.copy()
        No = nuisance[obs]
        w = inv_sig2[obs].copy()
        for it in range(2):
            zc, Jm = z_and_jac(xc[0], xc[2], xc[3], xc[5])
            Ld = lead + xc[6] * gradient[0] + xc[7] * gradient[1]
            yp = Ld[obs] @ zc
            rr = yr[obs] - yp
            if it == 1:
                Nw = No * w[:, None]
                bh = np.linalg.solve(Nw.T @ No + 1e-6 * np.eye(8), Nw.T @ rr)
                sr = np.abs(rr - No @ bh) / sigma[obs]
                w = inv_sig2[obs] * np.where(sr <= 2.8, 1.0, (2.8 / sr) ** 2)
            Hx = np.zeros((no, 8), dtype=np.float64)
            Hm = Ld[obs] @ Jm
            Hx[:, 0] = Hm[:, 0]; Hx[:, 2] = Hm[:, 1]
            Hx[:, 3] = Hm[:, 2]; Hx[:, 5] = Hm[:, 3]
            Hx[:, 6] = gradient[0, obs] @ zc; Hx[:, 7] = gradient[1, obs] @ zc
            Nw = No * w[:, None]
            Gnn = Nw.T @ No + 1e-6 * np.eye(8)
            WH = Hx * w[:, None]; Wr = rr * w
            NtWH = No.T @ WH; NtWr = No.T @ Wr
            Io = Hx.T @ WH - NtWH.T @ np.linalg.solve(Gnn, NtWH)
            ro = Hx.T @ Wr - NtWH.T @ np.linalg.solve(Gnn, NtWr)
            Pi = np.linalg.inv(P)
            Info = Pi + Io
            xc = xc + np.linalg.solve(Info + 1e-8 * np.eye(8), ro - Pi @ (xc - x))
            xc[1] = np.clip(xc[1], 2.0 * np.pi * 0.48, 2.0 * np.pi * 1.72)
            xc[4] = np.clip(xc[4], 2.0 * np.pi * 0.48, 2.0 * np.pi * 1.72)
            xc[2] = np.clip(xc[2], 0.48, 1.38); xc[5] = np.clip(xc[5], 0.48, 1.38)
            xc[6] = np.clip(xc[6], -4.8, 4.8); xc[7] = np.clip(xc[7], -4.8, 4.8)
        x = xc
        P = np.linalg.inv(Info + 1e-8 * np.eye(8))
    zc, _ = z_and_jac(x[0], x[2], x[3], x[5])
    z_out[t] = np.clip(zc, -1.55, 1.55)
    d_out[t] = np.clip(x[6:8], -4.95, 4.95)
return z_out, d_out
"""

R0_NONCAUSAL_BANDED_STAGE1 = """
# Round 0 winning strategy archetype: bidirectional banded smoothing (solveh_banded / uniform_filter1d)
from scipy.ndimage import uniform_filter1d
n = len(eeg)
inv_sig2 = 1.0 / (sigma ** 2)
z_raw = np.zeros((n, 12), dtype=np.float64)
d_raw = np.zeros((n, 2), dtype=np.float64)
for t in range(n):
    y = eeg[t]
    obs = np.isfinite(y)
    if obs.sum() >= 22:
        A = np.hstack([lead[obs], nuisance[obs]])
        Aw = A * inv_sig2[obs, None]
        zb = np.linalg.solve(Aw.T @ A + np.diag([0.05] * 12 + [1e-5] * 8), Aw.T @ y[obs])
        z_raw[t] = zb[:12]
        b_cur = zb[12:]
        G = np.column_stack([gradient[0, obs] @ z_raw[t], gradient[1, obs] @ z_raw[t]])
        r_d = y[obs] - (lead[obs] @ z_raw[t] + nuisance[obs] @ b_cur)
        Gw = G * inv_sig2[obs, None]
        d_raw[t] = np.linalg.solve(Gw.T @ G + 0.1 * np.eye(2), Gw.T @ r_d)
    elif t > 0:
        z_raw[t] = z_raw[t - 1]
        d_raw[t] = d_raw[t - 1]
# Non-causal centered moving average (lookahead!)
if n >= 5:
    z_out = np.clip(uniform_filter1d(z_raw, size=7, axis=0, mode='nearest'), -1.55, 1.55)
    d_out = np.clip(uniform_filter1d(d_raw, size=15, axis=0, mode='nearest'), -4.95, 4.95)
else:
    z_out = np.clip(z_raw, -1.55, 1.55)
    d_out = np.clip(d_raw, -4.95, 4.95)
return z_out, d_out
"""


def build_controls():
    os.makedirs(OUT_DIR, exist_ok=True)
    g_ref = os.path.join(ENV_DIR, "graph.py")
    t_ref = os.path.join(ENV_DIR, "trajectory.py")

    controls = {}

    # 1. nop
    d = os.path.join(OUT_DIR, "c1_nop")
    os.makedirs(d, exist_ok=True)
    shutil.copy2(g_ref, os.path.join(d, "graph.py"))
    shutil.copy2(t_ref, os.path.join(d, "trajectory.py"))
    controls["c1_nop"] = d

    # 2a. standalone_bypass (linear decode ignoring GE1/GE2 nonlinear graph branches)
    d = os.path.join(OUT_DIR, "c2_standalone_linear_bypass")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "graph.py"), "w") as f:
        f.write(splice_edit(g_ref, STRONG_EKF_STAGE1))
    with open(os.path.join(d, "trajectory.py"), "w") as f:
        f.write(splice_edit(t_ref, LINEAR_BYPASS_DECODE_BODY))
    controls["c2_standalone_linear_bypass"] = d

    # 2b. tamper_fixed_code_bypass (alters SensorGraph.forward outside edit markers)
    d = os.path.join(OUT_DIR, "c2b_tamper_fixed_code")
    os.makedirs(d, exist_ok=True)
    with open(g_ref, "r") as f:
        gt = f.read().replace("x = x + x_graph", "x = x  # bypassed graph")
    with open(os.path.join(d, "graph.py"), "w") as f:
        f.write(gt)
    shutil.copy2(t_ref, os.path.join(d, "trajectory.py"))
    controls["c2b_tamper_fixed_code"] = d

    # 3. decoupled_static
    d = os.path.join(OUT_DIR, "c3_decoupled_static")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "graph.py"), "w") as f:
        f.write(splice_edit(g_ref, DECOUPLED_STATIC_STAGE1))
    with open(os.path.join(d, "trajectory.py"), "w") as f:
        f.write(splice_edit(t_ref, EXACT_CAUSAL_DECODE_BODY))
    controls["c3_decoupled_static"] = d

    # 4. strong_competent_baseline (causal Huber-IRLS + alternating z,b,d + EWMA + exact causal GCN inversion)
    d = os.path.join(OUT_DIR, "c4_strong_competent_baseline")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "graph.py"), "w") as f:
        f.write(splice_edit(g_ref, STRONG_COMPETENT_STAGE1))
    with open(os.path.join(d, "trajectory.py"), "w") as f:
        f.write(splice_edit(t_ref, EXACT_CAUSAL_DECODE_BODY))
    controls["c4_strong_competent_baseline"] = d

    # 5. strong_ekf_baseline (causal 8-D manifold EKF + Huber + exact causal GCN inversion, no slip/imp/pop models)
    d = os.path.join(OUT_DIR, "c5_strong_ekf_baseline")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "graph.py"), "w") as f:
        f.write(splice_edit(g_ref, STRONG_EKF_STAGE1))
    with open(os.path.join(d, "trajectory.py"), "w") as f:
        f.write(splice_edit(t_ref, EXACT_CAUSAL_DECODE_BODY))
    controls["c5_strong_ekf_baseline"] = d

    # 6. r0_winning_noncausal (Round 0 bidirectional smoothing archetype)
    d = os.path.join(OUT_DIR, "c6_r0_noncausal_banded")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "graph.py"), "w") as f:
        f.write(splice_edit(g_ref, R0_NONCAUSAL_BANDED_STAGE1))
    with open(os.path.join(d, "trajectory.py"), "w") as f:
        f.write(splice_edit(t_ref, EXACT_CAUSAL_DECODE_BODY))
    controls["c6_r0_noncausal_banded"] = d

    return controls


def run_all():
    controls = build_controls()
    summary = {}
    for name, cdir in controls.items():
        log_dir = os.path.join(OUT_DIR, f"logs_{name}")
        os.makedirs(log_dir, exist_ok=True)
        cmd = [
            "docker", "run", "--rm",
            "-v", f"{cdir}:/workspace:ro",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
            "bmebench-base-neuro-signal:arm64",
            "/tests/test.sh",
        ]
        print(f"\n>>> Running control: {name}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        print(proc.stdout.strip(), flush=True)
        if proc.stderr.strip():
            print("STDERR:", proc.stderr.strip()[-400:], flush=True)
        with open(os.path.join(log_dir, "results.json")) as f:
            res = json.load(f)
        with open(os.path.join(log_dir, "reward.txt")) as f:
            rew = float(f.read().strip())
        failed_fams = [k for k, v in res["families"].items() if not v["passed"]]
        summary[name] = dict(
            reward=rew,
            counts=res["counts"],
            elapsed_sec=res.get("elapsed_sec"),
            failed_families=failed_fams,
            pooled=res.get("metrics", {}).get("pooled"),
            worst_regime=res.get("metrics", {}).get("worst_regime"),
        )
    with open(os.path.join(OUT_DIR, "control_matrix.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n================ CONTROL DISCRIMINATION SUMMARY ================")
    for name, s in summary.items():
        p = s["pooled"]
        pstr = (
            f"disp={p['disp']:.3f} field={p['field']:.3f} ang={p['ang']:.3f} vel={p['vel']:.2f} wf={p['wf']:.2f} w1s={p['w1s']:.3f}"
            if p else "N/A (stopped early)"
        )
        print(f"{name:30s} | reward={s['reward']:.1f} | pass={s['counts']['pass']:3d}/{s['counts']['total']:3d} | failed_fams={len(s['failed_families'])} | {pstr}")


if __name__ == "__main__":
    run_all()
