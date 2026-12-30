"""Build and execute all 8 Round 2 Role B discrimination controls against the frozen hidden verifier."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = ROOT / "tasks/bme-138-ieeetnsre-eeg2gait-a-hierarchical"
AUTH_DIR = ROOT / "authoring/bme-138-ieeetnsre-eeg2gait-a-hierarchical"
ENV_DIR = TASK_DIR / "environment"
SOL_DIR = TASK_DIR / "solution"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = AUTH_DIR / "b-controls/r2"
IMAGE = "bmebench-b-bme-138-ieeetnsre-eeg2gait-a-hierarchical:verify"


def splice_edit(template_text: str, body_code: str) -> str:
    lines = template_text.splitlines(keepends=False)
    b_idx = next(i for i, l in enumerate(lines) if "# BEGIN EDIT" in l)
    e_idx = next(i for i, l in enumerate(lines) if "# END EDIT" in l)
    indented = [
        ("        " + l) if l.strip() else ""
        for l in body_code.strip("\n").splitlines()
    ]
    out = lines[: b_idx + 1] + indented + lines[e_idx:]
    return "\n".join(out) + "\n"


C3_RESTORE_NONCAUSAL = r'''
from scipy.linalg import lstsq
n = len(eeg)
z = np.zeros((n, 12), dtype=np.float64)
d = np.zeros((n, 2), dtype=np.float64)
if n == 0:
    return z, d
A = np.hstack([lead, nuisance])
for t in range(n):
    row = eeg[t]
    ok = np.isfinite(row) & (np.abs(row) < 64.99)
    if np.count_nonzero(ok) >= 20:
        w = 1.0 / np.maximum(sigma[ok], 1e-6)
        coef, *_ = lstsq(A[ok] * w[:, None], row[ok] * w)
        z[t] = np.clip(coef[:12], -1.5, 1.5)
    elif t > 0:
        z[t] = z[t - 1]
if n >= 5:
    z = 0.5 * z + 0.25 * np.roll(z, 1, axis=0) + 0.25 * np.roll(z, -1, axis=0)
return np.clip(z, -1.6, 1.6), d
'''

C3_DECODE_NONCAUSAL = r'''
n = len(tokens)
a = np.broadcast_to(atlas[:, 0, :].reshape(6), (n, 6)).astype(np.float64).copy()
if n >= 5:
    t_mean = np.mean(tokens, axis=0)
    a += 0.01 * np.clip(t_mean[:6], -1.0, 1.0)[None, :]
return a
'''

C4_RESTORE_STATIC = r'''
from scipy.linalg import solve
n = len(eeg)
z = np.zeros((n, 12), dtype=np.float64)
d = np.zeros((n, 2), dtype=np.float64)
if n == 0:
    return z, d
inv_s = 1.0 / np.maximum(sigma, 1e-6)
A = np.hstack([lead, nuisance]) * inv_s[:, None]
reg = np.eye(20) * 1e-3
prev = np.zeros(12, dtype=np.float64)
for t in range(n):
    row = eeg[t]
    ok = np.isfinite(row) & (np.abs(row) < 64.99)
    if np.count_nonzero(ok) >= 22:
        Ao = A[ok]
        yo = row[ok] * inv_s[ok]
        w = np.ones(len(yo), dtype=np.float64)
        for _ in range(3):
            Aw = Ao * w[:, None]
            coef = solve(Ao.T @ Aw + reg, Aw.T @ yo, assume_a="pos", check_finite=False)
            r = np.abs(yo - Ao @ coef)
            w = 1.0 / np.maximum(1.0, r / 2.5)
        zt = coef[:12]
        prev = 0.6 * prev + 0.4 * zt if t > 0 else zt
    z[t] = np.clip(prev, -1.55, 1.55)
return z, d
'''

C4_DECODE_STATIC = r'''
n = len(tokens)
a = np.empty((n, 6), dtype=np.float64)
if n == 0:
    return a
lo = np.array([-22.0, 0.0, -24.0, -22.0, 0.0, -24.0])
hi = np.array([48.0, 76.0, 22.0, 48.0, 76.0, 22.0])
for t in range(n):
    tok = tokens[t]
    raw = np.empty(6, dtype=np.float64)
    for s in range(2):
        blk = tok[6 * s : 6 * s + 6]
        phi = float(np.arctan2(blk[1], blk[0]))
        exc = float(np.clip(np.hypot(blk[0], blk[1]), 0.5, 1.35))
        h = np.array([
            np.cos(phi), np.sin(phi),
            np.cos(2 * phi), np.sin(2 * phi),
            np.cos(3 * phi), np.sin(3 * phi),
            np.cos(4 * phi), np.sin(4 * phi),
        ])
        raw[3 * s : 3 * s + 3] = atlas[s, 0] + exc * (h @ atlas[s, 1:])
    # Strict causal feasible-set intersection for ROM + vel + acc + jerk
    l_b, u_b = lo.copy(), hi.copy()
    if t >= 1:
        l_b = np.maximum(l_b, a[t - 1] - 6.0)
        u_b = np.minimum(u_b, a[t - 1] + 6.0)
    if t >= 2:
        p2 = 2.0 * a[t - 1] - a[t - 2]
        l_b = np.maximum(l_b, p2 - 0.94)
        u_b = np.minimum(u_b, p2 + 0.94)
    if t >= 3:
        p3 = 3.0 * a[t - 1] - 3.0 * a[t - 2] + a[t - 3]
        l_b = np.maximum(l_b, p3 - 0.22)
        u_b = np.minimum(u_b, p3 + 0.22)
    a[t] = np.clip(raw, np.minimum(l_b, u_b), np.maximum(l_b, u_b))
return a
'''

# Strong classical 2-DOF EKF + Huber IRLS + rail mask (no 3-DOF yaw, no bridging/pop/gain KFs, no slip GLRT)
C6_RESTORE_2DOF_STRONG = r'''
from scipy.linalg import solve

n = len(eeg)
z_out = np.zeros((n, 12), dtype=np.float64)
d_out = np.zeros((n, 2), dtype=np.float64)
if n == 0:
    return z_out, d_out

C = len(sigma)
inv_sig = 1.0 / np.maximum(sigma, 1e-6)
harm = np.arange(1, 4, dtype=np.float64)
L_w = lead * inv_sig[:, None]
Gx_w = gradient[0] * inv_sig[:, None]
Gy_w = gradient[1] * inv_sig[:, None]
N_w = nuisance * inv_sig[:, None]

S = 12
F = np.eye(S, dtype=np.float64)
F[np.arange(6), np.arange(6) + 6] = 1.0
F[8:12, 8:12] *= 0.96

Q = np.diag(np.array([
    0.0025, 0.0025, 0.0025, 0.0025, 0.015, 0.015,
    0.0008, 0.0008, 0.0009, 0.0009, 0.004, 0.004,
], dtype=np.float64) ** 2)

state = np.array([0.0, np.pi, 0.95, 0.95, 0.0, 0.0, 0.065, 0.065, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
P = np.diag(np.array([0.8, 0.8, 0.35, 0.35, 1.5, 1.5, 0.025, 0.025, 0.015, 0.015, 0.03, 0.03]) ** 2)
ch_var = np.ones(C, dtype=np.float64)
b_ema = np.zeros(8, dtype=np.float64)
I6 = np.eye(6)
I8 = np.eye(8)

def motor_basis(par):
    ph = par[:2, None] * harm[None, :]
    c, s = np.cos(ph), np.sin(ph)
    w = np.stack((c, s), axis=-1).reshape(2, 6)
    dv = (np.stack((-s, c), axis=-1) * harm[None, :, None]).reshape(2, 6)
    return (w * par[2:4, None]).reshape(12), w, dv

for t in range(n):
    row = eeg[t]
    fin = np.isfinite(row)
    ok = fin & (np.abs(row) < 64.99)
    cnt = int(np.count_nonzero(ok))

    if t > 0:
        state = F @ state
        P = F @ P @ F.T + Q
        state[2:4] = np.clip(state[2:4], 0.5, 1.35)
        state[4:6] = np.clip(state[4:6], -4.5, 4.5)
        state[6:8] = np.clip(state[6:8], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)

    if t == 0 and cnt >= 16:
        Nw = N_w[ok]
        Lw = L_w[ok]
        yw = row[ok] * inv_sig[ok]
        proj = np.eye(cnt) - Nw @ solve(Nw.T @ Nw + 1e-6 * I8, Nw.T, assume_a="pos", check_finite=False)
        yp = proj @ yw
        Lp = (proj @ Lw).reshape(-1, 2, 6)
        grid = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        best_e = 1e18
        best_p = state[:4].copy()
        for pl in grid:
            for dp in (-0.3, 0.0, 0.3):
                pr = pl + np.pi + dp
                wl = np.array([np.cos(pl), np.sin(pl), np.cos(2*pl), np.sin(2*pl), np.cos(3*pl), np.sin(3*pl)])
                wr = np.array([np.cos(pr), np.sin(pr), np.cos(2*pr), np.sin(2*pr), np.cos(3*pr), np.sin(3*pr)])
                B2 = np.column_stack([Lp[:, 0] @ wl, Lp[:, 1] @ wr])
                amp = np.clip(solve(B2.T @ B2 + 1e-6 * np.eye(2), B2.T @ yp, assume_a="pos", check_finite=False), 0.5, 1.35)
                err = float(np.sum((yp - B2 @ amp) ** 2))
                if err < best_e:
                    best_e = err
                    best_p = np.array([pl, pr, amp[0], amp[1]])
        state[:4] = best_p

    if cnt >= 10:
        idx = np.nonzero(ok)[0]
        yw = row[idx] * inv_sig[idx]
        Lw, Gx, Gy, Nw = L_w[idx], Gx_w[idx], Gy_w[idx], N_w[idx]
        base_w = 1.0 / np.maximum(ch_var[idx], 0.8)

        prior = state[:6].copy()
        info = solve(P[:6, :6] + 1e-9 * I6, I6, assume_a="pos", check_finite=False)
        b_prec = (0.04 if cnt < 22 else 1e-4) * np.ones(8)
        par = prior.copy()
        w = base_w.copy()
        for it in range(4):
            src, wv, dv = motor_basis(par)
            M = Lw + par[4] * Gx + par[5] * Gy
            fld = M @ src
            J = np.column_stack([
                M[:, :6] @ (dv[0] * par[2]),
                M[:, 6:] @ (dv[1] * par[3]),
                M[:, :6] @ wv[0],
                M[:, 6:] @ wv[1],
                Gx @ src,
                Gy @ src,
            ])
            rem = yw - fld
            wN = Nw.T * w
            An = wN @ Nw + np.diag(b_prec + 1e-7)
            rhs = np.column_stack([wN @ J, wN @ rem + b_prec * b_ema])
            prof = solve(An, rhs, assume_a="pos", check_finite=False)
            Jp = J - Nw @ prof[:, :6]
            rp = rem - Nw @ prof[:, 6]
            H = J.T @ (Jp * w[:, None])
            H = 0.5 * (H + H.T)
            g_sc = J.T @ (rp * w)
            post = solve(H + info + 1e-8 * I6, I6, assume_a="pos", check_finite=False)
            step = post @ (g_sc - info @ (par - prior))
            if it < 3:
                par = par + np.clip(step, [-0.25, -0.25, -0.25, -0.25, -1.0, -1.0],
                                          [ 0.25,  0.25,  0.25,  0.25,  1.0,  1.0])
                par[2:4] = np.clip(par[2:4], 0.5, 1.35)
                par[4:6] = np.clip(par[4:6], -4.5, 4.5)
                ru = np.abs(rp - Jp @ step) * np.sqrt(base_w)
                w = base_w / (1.0 + (ru / 2.6) ** 2)

        upd = par + step
        upd[2:4] = np.clip(upd[2:4], 0.5, 1.35)
        upd[4:6] = np.clip(upd[4:6], -4.5, 4.5)
        rel = (upd[1] - upd[0]) % (2.0 * np.pi) - np.pi
        if abs(rel) > 0.5:
            diff = rel - np.clip(rel, -0.5, 0.5)
            upd[0] += 0.5 * diff
            upd[1] -= 0.5 * diff

        K_gain = P[6:, :6] @ info
        state[6:] += K_gain @ (upd - prior)
        state[:6] = upd
        state[6:8] = np.clip(state[6:8], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)
        state[8:10] = np.clip(state[8:10], -0.025, 0.025)
        state[10:12] = np.clip(state[10:12], -0.12, 0.12)
        cp = K_gain @ post
        P[6:, 6:] += (cp - P[6:, :6]) @ K_gain.T
        P[6:, :6] = cp
        P[:6, 6:] = cp.T
        P[:6, :6] = post
        P = 0.5 * (P + P.T)

        if cnt >= 24:
            b_fit = prof[:, 6] - prof[:, :6] @ (upd - par)
            b_ema = 0.85 * b_ema + 0.15 * b_fit
            res_post = rp - Jp @ (upd - par)
            ch_var[idx] = np.clip(0.90 * ch_var[idx] + 0.10 * np.minimum(res_post ** 2, 25.0), 0.9, 12.0)

    z_out[t] = np.clip(motor_basis(state[:4])[0], -1.6, 1.6)
    d_out[t] = np.clip(state[4:6], -4.5, 4.5)

return z_out, d_out
'''

# Ultra-strong classical 3-DOF EKF + Huber IRLS + rail mask (tracks theta too, but NO sweat-bridge unmixing,
# NO 2-state biphasic pop KF, NO continuous gain g KF, NO multi-timescale slip GLRT)
C7_RESTORE_3DOF_NO_FAULT_KFS = r'''
from scipy.linalg import solve

n = len(eeg)
z_out = np.zeros((n, 12), dtype=np.float64)
d_out = np.zeros((n, 2), dtype=np.float64)
if n == 0:
    return z_out, d_out

C = len(sigma)
inv_sig = 1.0 / np.maximum(sigma, 1e-6)
harm = np.arange(1, 4, dtype=np.float64)
G_theta = -xyz[:, 1:2] * gradient[0] + xyz[:, 0:1] * gradient[1]
L_w = lead * inv_sig[:, None]
Gx_w = gradient[0] * inv_sig[:, None]
Gy_w = gradient[1] * inv_sig[:, None]
Gt_w = G_theta * inv_sig[:, None]
N_w = nuisance * inv_sig[:, None]

# 14-dim causal 3-DOF EKF: [phi_L, phi_R, r_L, r_R, dx, dy, theta, v_...]
S = 14
F = np.eye(S, dtype=np.float64)
F[np.arange(7), np.arange(7) + 7] = 1.0
F[9:14, 9:14] *= 0.96

Q = np.diag(np.array([
    0.0022, 0.0022, 0.0022, 0.0022, 0.014, 0.014, 0.00032,
    0.0007, 0.0007, 0.0008, 0.0008, 0.0038, 0.0038, 0.00008,
], dtype=np.float64) ** 2)

state = np.array([0.0, np.pi, 0.95, 0.95, 0.0, 0.0, 0.0, 0.065, 0.065, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
P = np.diag(np.array([0.8, 0.8, 0.35, 0.35, 1.5, 1.5, 0.035, 0.025, 0.025, 0.015, 0.015, 0.03, 0.03, 0.0006]) ** 2)
ch_var = np.ones(C, dtype=np.float64)
b_ema = np.zeros(8, dtype=np.float64)
I7 = np.eye(7)
I8 = np.eye(8)

def motor_basis(par):
    ph = par[:2, None] * harm[None, :]
    c, s = np.cos(ph), np.sin(ph)
    w = np.stack((c, s), axis=-1).reshape(2, 6)
    dv = (np.stack((-s, c), axis=-1) * harm[None, :, None]).reshape(2, 6)
    return (w * par[2:4, None]).reshape(12), w, dv

for t in range(n):
    row = eeg[t]
    fin = np.isfinite(row)
    ok = fin & (np.abs(row) < 64.99)
    cnt = int(np.count_nonzero(ok))

    if t > 0:
        state = F @ state
        P = F @ P @ F.T + Q
        state[2:4] = np.clip(state[2:4], 0.5, 1.35)
        state[4:6] = np.clip(state[4:6], -4.5, 4.5)
        state[6] = np.clip(state[6], -0.085, 0.085)
        state[7:9] = np.clip(state[7:9], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)

    if t == 0 and cnt >= 16:
        Nw = N_w[ok]
        Lw = L_w[ok]
        yw = row[ok] * inv_sig[ok]
        proj = np.eye(cnt) - Nw @ solve(Nw.T @ Nw + 1e-6 * I8, Nw.T, assume_a="pos", check_finite=False)
        yp = proj @ yw
        Lp = (proj @ Lw).reshape(-1, 2, 6)
        grid = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        best_e = 1e18
        best_p = state[:4].copy()
        for pl in grid:
            for dp in (-0.3, 0.0, 0.3):
                pr = pl + np.pi + dp
                wl = np.array([np.cos(pl), np.sin(pl), np.cos(2*pl), np.sin(2*pl), np.cos(3*pl), np.sin(3*pl)])
                wr = np.array([np.cos(pr), np.sin(pr), np.cos(2*pr), np.sin(2*pr), np.cos(3*pr), np.sin(3*pr)])
                B2 = np.column_stack([Lp[:, 0] @ wl, Lp[:, 1] @ wr])
                amp = np.clip(solve(B2.T @ B2 + 1e-6 * np.eye(2), B2.T @ yp, assume_a="pos", check_finite=False), 0.5, 1.35)
                err = float(np.sum((yp - B2 @ amp) ** 2))
                if err < best_e:
                    best_e = err
                    best_p = np.array([pl, pr, amp[0], amp[1]])
        state[:4] = best_p

    if cnt >= 10:
        idx = np.nonzero(ok)[0]
        yw = row[idx] * inv_sig[idx]
        Lw, Gx, Gy, Gt, Nw = L_w[idx], Gx_w[idx], Gy_w[idx], Gt_w[idx], N_w[idx]
        base_w = 1.0 / np.maximum(ch_var[idx], 0.8)

        prior = state[:7].copy()
        info = solve(P[:7, :7] + 1e-9 * I7, I7, assume_a="pos", check_finite=False)
        b_prec = (0.04 if cnt < 22 else 1e-4) * np.ones(8)
        par = prior.copy()
        w = base_w.copy()
        for it in range(4):
            src, wv, dv = motor_basis(par)
            M = Lw + par[4] * Gx + par[5] * Gy + par[6] * Gt
            fld = M @ src
            J = np.column_stack([
                M[:, :6] @ (dv[0] * par[2]),
                M[:, 6:] @ (dv[1] * par[3]),
                M[:, :6] @ wv[0],
                M[:, 6:] @ wv[1],
                Gx @ src,
                Gy @ src,
                Gt @ src,
            ])
            rem = yw - fld
            wN = Nw.T * w
            An = wN @ Nw + np.diag(b_prec + 1e-7)
            rhs = np.column_stack([wN @ J, wN @ rem + b_prec * b_ema])
            prof = solve(An, rhs, assume_a="pos", check_finite=False)
            Jp = J - Nw @ prof[:, :7]
            rp = rem - Nw @ prof[:, 7]
            H = J.T @ (Jp * w[:, None])
            H = 0.5 * (H + H.T)
            g_sc = J.T @ (rp * w)
            post = solve(H + info + 1e-8 * I7, I7, assume_a="pos", check_finite=False)
            step = post @ (g_sc - info @ (par - prior))
            if it < 3:
                par = par + np.clip(step, [-0.25, -0.25, -0.25, -0.25, -1.0, -1.0, -0.03],
                                          [ 0.25,  0.25,  0.25,  0.25,  1.0,  1.0,  0.03])
                par[2:4] = np.clip(par[2:4], 0.5, 1.35)
                par[4:6] = np.clip(par[4:6], -4.5, 4.5)
                par[6] = np.clip(par[6], -0.085, 0.085)
                ru = np.abs(rp - Jp @ step) * np.sqrt(base_w)
                w = base_w / (1.0 + (ru / 2.6) ** 2)

        upd = par + step
        upd[2:4] = np.clip(upd[2:4], 0.5, 1.35)
        upd[4:6] = np.clip(upd[4:6], -4.5, 4.5)
        upd[6] = np.clip(upd[6], -0.085, 0.085)
        rel = (upd[1] - upd[0]) % (2.0 * np.pi) - np.pi
        if abs(rel) > 0.5:
            diff = rel - np.clip(rel, -0.5, 0.5)
            upd[0] += 0.5 * diff
            upd[1] -= 0.5 * diff

        K_gain = P[7:, :7] @ info
        state[7:] += K_gain @ (upd - prior)
        state[:7] = upd
        state[7:9] = np.clip(state[7:9], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)
        state[9:11] = np.clip(state[9:11], -0.025, 0.025)
        state[11:13] = np.clip(state[11:13], -0.12, 0.12)
        state[13] = np.clip(state[13], -0.0025, 0.0025)
        cp = K_gain @ post
        P[7:, 7:] += (cp - P[7:, :7]) @ K_gain.T
        P[7:, :7] = cp
        P[:7, 7:] = cp.T
        P[:7, :7] = post
        P = 0.5 * (P + P.T)

        if cnt >= 24:
            b_fit = prof[:, 7] - prof[:, :7] @ (upd - par)
            b_ema = 0.85 * b_ema + 0.15 * b_fit
            res_post = rp - Jp @ (upd - par)
            ch_var[idx] = np.clip(0.90 * ch_var[idx] + 0.10 * np.minimum(res_post ** 2, 25.0), 0.9, 12.0)

    z_out[t] = np.clip(motor_basis(state[:4])[0], -1.6, 1.6)
    d_out[t] = np.clip(state[4:6], -4.5, 4.5)

return z_out, d_out
'''

# Myopic Stage 2 (exact fixed-graph forward model, naive 1-step regularized inversion without proper
# non-minimum-phase kinematic observer, with clean causal 3rd-order safety projection)
C8_DECODE_MYOPIC_S2 = r'''
from scipy.linalg import solve

n = len(tokens)
a_out = np.empty((n, 6), dtype=np.float64)
if n == 0:
    return a_out

as_np = lambda x: x.detach().cpu().numpy().astype(np.float64)
ker = as_np(graph.firstLayer[1].weight[:, 0, 0, :])
b0 = as_np(graph.firstLayer[1].bias)
adjs = as_np(graph.get_adj(self_loop=True))
A1, A2 = adjs[0], adjs[1]
sp_w = as_np(graph.spatialLayer.weight[:, 0, :, 0])

def get_gc(layer):
    return (
        as_np(layer.linear.weight),
        as_np(layer.linear.bias),
        as_np(layer.norm.weight),
        as_np(layer.norm.bias),
    )

g1 = get_gc(graph.GE1.layers[0])
g2a = get_gc(graph.GE2.layers[0])
g2b = get_gc(graph.GE2.layers[1])

def gc_step(x, A, params, act):
    W, b, nw, nb = params
    y = (A @ x) @ W.T + b
    mu = y.mean(axis=-1, keepdims=True)
    var = np.mean((y - mu) ** 2, axis=-1, keepdims=True)
    y = (y - mu) / np.sqrt(var + 1e-5) * nw + nb
    if act == "relu":
        return np.maximum(y, 0.0)
    return np.where(y > 0.0, y, np.expm1(np.clip(y, -20.0, 0.0)))

def forward_frame(x_hist):
    h0 = np.einsum("tc,ft->cf", x_hist, ker) + b0[None, :]
    e1 = gc_step(h0, A1, g1, "elu")
    e2 = gc_step(gc_step(h0, A2, g2a, "relu"), A2, g2b, "elu") + h0
    h = h0 + 0.5 * (e1 + e2)
    return np.einsum("fc,cf->f", sp_w, h)

harm3 = np.arange(1, 4, dtype=np.float64)
harm4 = np.arange(1, 5, dtype=np.float64)

def z_from_st(st):
    ph = st[:2, None] * harm3[None, :]
    w = np.stack((np.cos(ph), np.sin(ph)), axis=-1).reshape(2, 6)
    return (w * st[2:4, None]).reshape(12)

def angles_from_st(st):
    out = np.empty(6, dtype=np.float64)
    for s in range(2):
        ph = st[s] * harm4
        hv = np.stack((np.cos(ph), np.sin(ph)), axis=-1).reshape(8)
        out[3 * s : 3 * s + 3] = atlas[s, 0] + st[2 + s] * (hv @ atlas[s, 1:])
    return out

# Stationary/zero-lag inversion approximation: assumes z_t ≈ z_{t-1} ≈ ... ≈ z_{t-9} (ignores non-minimum-phase lag!)
st = np.array([0.0, np.pi, 0.95, 0.95], dtype=np.float64)
vel = np.array([0.065, 0.065, 0.0, 0.0], dtype=np.float64)
lo_rom = np.array([-22.0, 0.0, -24.0, -22.0, 0.0, -24.0])
hi_rom = np.array([48.0, 76.0, 22.0, 48.0, 76.0, 22.0])
reg_d = np.diag([0.05, 0.05, 0.12, 0.12])

for t in range(n):
    tok = tokens[t]
    if t == 0:
        grid = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
        best_e = 1e18
        for pl in grid:
            cand = np.array([pl, pl + np.pi, 0.95, 0.95])
            xc = z_from_st(cand) @ lead.T
            xh = np.broadcast_to(xc, (10, 59))
            e = float(np.sum((forward_frame(xh) - tok) ** 2))
            if e < best_e:
                best_e = e
                st = cand.copy()
    else:
        st = st + vel
        st[2:4] = np.clip(st[2:4], 0.5, 1.35)

    st_prior = st.copy()
    eps_fd = 1e-4
    for _ in range(3):
        xc = z_from_st(st) @ lead.T
        f0 = forward_frame(np.broadcast_to(xc, (10, 59)))
        res = tok - f0
        J = np.empty((12, 4), dtype=np.float64)
        for k in range(4):
            stp = st.copy()
            stp[k] += eps_fd
            xcp = z_from_st(stp) @ lead.T
            J[:, k] = (forward_frame(np.broadcast_to(xcp, (10, 59))) - f0) / eps_fd
        step = solve(J.T @ J + reg_d, J.T @ res - reg_d @ (st - st_prior), assume_a="pos", check_finite=False)
        st = st + np.clip(step, -0.20, 0.20)
        st[2:4] = np.clip(st[2:4], 0.5, 1.35)

    if t > 0:
        vel = 0.75 * vel + 0.25 * (st - (st_prior - vel))
        vel[:2] = np.clip(vel[:2], 0.5 * 2 * np.pi / 100.0, 1.7 * 2 * np.pi / 100.0)
        vel[2:4] = np.clip(vel[2:4], -0.025, 0.025)

    raw = angles_from_st(st)
    l_b, u_b = lo_rom.copy(), hi_rom.copy()
    if t >= 1:
        l_b = np.maximum(l_b, a_out[t - 1] - 6.0)
        u_b = np.minimum(u_b, a_out[t - 1] + 6.0)
    if t >= 2:
        p2 = 2.0 * a_out[t - 1] - a_out[t - 2]
        l_b = np.maximum(l_b, p2 - 0.94)
        u_b = np.minimum(u_b, p2 + 0.94)
    if t >= 3:
        p3 = 3.0 * a_out[t - 1] - 3.0 * a_out[t - 2] + a_out[t - 3]
        l_b = np.maximum(l_b, p3 - 0.22)
        u_b = np.minimum(u_b, p3 + 0.22)
    a_out[t] = np.clip(raw, np.minimum(l_b, u_b), np.maximum(l_b, u_b))

return a_out
'''


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmpl_g = (ENV_DIR / "graph.py").read_text(encoding="utf-8")
    tmpl_t = (ENV_DIR / "trajectory.py").read_text(encoding="utf-8")
    ora_g = (SOL_DIR / "restore.py").read_text(encoding="utf-8")
    ora_t = (SOL_DIR / "decode.py").read_text(encoding="utf-8")
    r1_dir = AUTH_DIR / "a-controls/r1_winner"
    r1_g = (r1_dir / "restore.py").read_text(encoding="utf-8")
    r1_t = (r1_dir / "decode.py").read_text(encoding="utf-8")

    controls: list[tuple[str, str, str]] = [
        ("c1_nop", tmpl_g, tmpl_t),
        ("c2_standalone_bypass", tmpl_g.replace("x = x + x_graph", "x = x  # bypassed"), tmpl_t),
        ("c3_noncausal_lookahead", splice_edit(tmpl_g, C3_RESTORE_NONCAUSAL), splice_edit(tmpl_t, C3_DECODE_NONCAUSAL)),
        ("c4_decoupled_static", splice_edit(tmpl_g, C4_RESTORE_STATIC), splice_edit(tmpl_t, C4_DECODE_STATIC)),
        ("c5_r1_winner", splice_edit(tmpl_g, r1_g), splice_edit(tmpl_t, r1_t)),
        ("c6_strong_2dof_clean_s2", splice_edit(tmpl_g, C6_RESTORE_2DOF_STRONG), splice_edit(tmpl_t, ora_t)),
        ("c7_strong_3dof_no_fault_kfs", splice_edit(tmpl_g, C7_RESTORE_3DOF_NO_FAULT_KFS), splice_edit(tmpl_t, ora_t)),
        ("c8_oracle_s1_myopic_s2", splice_edit(tmpl_g, ora_g), splice_edit(tmpl_t, C8_DECODE_MYOPIC_S2)),
    ]

    summary = {}
    for name, g_src, t_src in controls:
        cdir = OUT_DIR / name
        ldir = OUT_DIR / f"logs_{name}"
        shutil.rmtree(cdir, ignore_errors=True)
        shutil.rmtree(ldir, ignore_errors=True)
        cdir.mkdir(parents=True)
        ldir.mkdir(parents=True)
        (cdir / "graph.py").write_text(g_src, encoding="utf-8")
        (cdir / "trajectory.py").write_text(t_src, encoding="utf-8")

        t0 = time.monotonic()
        cmd = [
            "docker", "run", "--rm",
            "--cpus=2", "--memory=4g",
            "-v", f"{cdir / 'graph.py'}:/workspace/graph.py:ro",
            "-v", f"{cdir / 'trajectory.py'}:/workspace/trajectory.py:ro",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{ldir}:/logs/verifier",
            IMAGE,
            "/tests/test.sh",
        ]
        subprocess.run(cmd, capture_output=True, text=True)
        dt = time.monotonic() - t0
        reward = float((ldir / "reward.txt").read_text().strip())
        rj = json.loads((ldir / "results.json").read_text())
        failed_fams = [k for k, v in rj["families"].items() if v["fail"] > 0]
        summary[name] = {
            "reward": reward,
            "elapsed_sec": round(dt, 2),
            "counts": rj["counts"],
            "families": rj["families"],
            "failed_families": failed_fams,
            "pooled": rj.get("metrics", {}).get("pooled", {}),
            "regimes": rj.get("metrics", {}).get("regimes", {}),
            "safety_worst": rj.get("metrics", {}).get("safety_worst", {}),
        }
        print(
            f"{name:30s} reward={reward:.1f} pass={rj['counts']['pass']:3d}/{rj['counts']['total']:3d} "
            f"fail={rj['counts']['fail']:2d} time={dt:5.1f}s failed_fams={failed_fams}",
            flush=True,
        )

    (OUT_DIR / "control_matrix.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\nSaved control_matrix.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
