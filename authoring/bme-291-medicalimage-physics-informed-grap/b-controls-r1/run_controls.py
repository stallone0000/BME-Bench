"""Independent Round 1 discrimination controls for bme-291-medicalimage-physics-informed-grap.

Runs 5 wrong controls against the frozen hidden verifier inside
bmebench-b-bme-291-medicalimage-physics-informed-grap:verify:
  1. ctrl1_nop: untouched starter workspace
  2. ctrl2_standalone_bypass: tampers with fixed pipeline prefix / bypasses graph operators
  3. ctrl3_naive_decoupled: OLS background + naive phase averaging + flux scaling
  4. ctrl4_round0_winner_strategy: Round-0 winning strategy (robust bg + high-VENC anchor
     unwrapping + exact incompressible spectral fit, ignoring partial-volume & slab beat jumps)
  5. ctrl5_strong_competent_baseline: bug-free strong Round-1 classical 2-step solver
     (robust IRLS bg + exact incompressible spectral fit + nominal gain partial-volume
     inversion + slab beat-factor t[h,a] scaling, ignoring unknown slab bias b[h,a] and
     joint complex phase+magnitude likelihood)
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-291-medicalimage-physics-informed-grap")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-291-medicalimage-physics-informed-grap/b-controls-r1")
IMAGE = "bmebench-b-bme-291-medicalimage-physics-informed-grap:verify"

MARKER = "# --- implementation ---\n"
MAIN_PREFIX = (ENV_DIR / "main.py").read_text(encoding="utf-8").split(MARKER)[0] + MARKER
FEM_PREFIX = (ENV_DIR / "transforms/fem.py").read_text(encoding="utf-8").split(MARKER)[0] + MARKER


ROBUST_BG_IMPL = '''
def background(data):
    """Robust IRLS Tukey-biweight degree-2 polynomial fit to static observations."""
    p_ref = data.pos.mean(axis=0)
    p_scale = max(float(np.std(data.pos)), 1e-3)

    def design(pts):
        d = (pts - p_ref) / p_scale
        x, y, z = d[:, 0], d[:, 1], d[:, 2]
        return np.column_stack([np.ones(len(pts)), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z])

    X_st = design(data.static_pos)
    Y_st = data.static
    X_lu = design(data.pos)
    w = np.ones(len(Y_st), dtype=np.float64)
    for it in range(12):
        Xw = X_st * w[:, None]
        coef = np.linalg.lstsq(Xw, Y_st * w[:, None], rcond=None)[0]
        res = np.linalg.norm(Y_st - X_st @ coef, axis=1)
        mad = max(float(np.median(res)) * 1.4826, 1e-4)
        if it < 4:
            c = 1.5 * mad
            w = np.where(res <= c, 1.0, c / np.maximum(res, 1e-12))
        else:
            c = 4.685 * mad
            u = res / c
            w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
    return np.ascontiguousarray(X_lu @ coef, dtype=np.float64)
'''

NAIVE_BG_IMPL = '''
def background(data):
    """Naive OLS quadratic fit (no outlier rejection)."""
    p_ref = data.pos.mean(axis=0)
    p_scale = max(float(np.std(data.pos)), 1e-3)

    def design(pts):
        d = (pts - p_ref) / p_scale
        x, y, z = d[:, 0], d[:, 1], d[:, 2]
        return np.column_stack([np.ones(len(pts)), x, y, z, x*x, x*y, x*z, y*y, y*z, z*z])

    coef = np.linalg.lstsq(design(data.static_pos), data.static, rcond=None)[0]
    return np.ascontiguousarray(design(data.pos) @ coef, dtype=np.float64)
'''

NAIVE_FEM_IMPL = '''
def reconstruct(data, corrected):
    """Naive decoupled channel averaging + wall zero + section flux scaling."""
    N = len(data.pos)
    wall = data.wall
    u = np.zeros((N, 3), dtype=np.float64)
    c0 = corrected[:, 0, :]
    c1 = corrected[:, 1, :]
    ok0 = (~wall) & np.all(np.isfinite(c0), axis=1)
    ok1 = (~wall) & np.all(np.isfinite(c1), axis=1)
    both = ok0 & ok1
    u[ok0 & ~ok1] = c0[ok0 & ~ok1]
    u[ok1 & ~ok0] = c1[ok1 & ~ok0]
    u[both] = 0.5 * (c0[both] + c1[both])
    # Fill blind nodes with Poiseuille profile
    R_n = data.radius[data.section]
    U_n = data.flux / (np.pi * R_n ** 2)
    r2 = np.sum(data.uv ** 2, axis=1)
    q = np.where(wall, 0.0, np.maximum(0.0, 1.0 - r2))
    wz0 = 2.0 * q * U_n
    v0 = np.column_stack([data.slope[:, 0] * wz0, data.slope[:, 1] * wz0, wz0]) @ data.axes.T
    blind = (~wall) & (~ok0) & (~ok1)
    u[blind] = v0[blind]
    u[wall] = 0.0
    # Enforce exact section flux AND speed <= 2.45 cleanly
    loc = u @ data.axes
    v0_loc = v0 @ data.axes
    for _ in range(12):
        for k in range(len(data.z)):
            mk = (data.section == k) & (~wall)
            q_cur = float(np.sum(data.area[mk] * loc[mk, 2]))
            delta = (data.flux - q_cur) / float(np.sum(data.area[mk] * q[mk]))
            loc[mk, 2] += delta * q[mk]
        spd = np.linalg.norm(loc, axis=1)
        if np.max(spd) <= 2.45:
            break
        loc[~wall] = 0.7 * loc[~wall] + 0.3 * v0_loc[~wall]
    u = loc @ data.axes.T
    u[wall] = 0.0
    return np.ascontiguousarray(u, dtype=np.float64)
'''

SPECTRAL_BASIS_HELPER = '''
def _build_incompressible_basis(data):
    N = len(data.pos)
    K = len(data.z)
    wall = data.wall
    sec = data.section
    xi, eta = data.uv[:, 0], data.uv[:, 1]
    r2 = xi * xi + eta * eta
    q = np.where(wall, 0.0, np.maximum(0.0, 1.0 - r2))
    q2 = q * q
    R_n = data.radius[sec]
    U_n = data.flux / (np.pi * R_n ** 2)
    L_half = max(float(np.max(np.abs(data.z))), 1e-6)
    zeta = data.z[sec] / L_half

    P_ax = np.column_stack([
        np.ones(N), zeta, 0.5 * (3 * zeta ** 2 - 1),
        0.5 * (5 * zeta ** 3 - 3 * zeta), 0.125 * (35 * zeta ** 4 - 30 * zeta ** 2 + 3),
    ])
    dP_ax = np.column_stack([
        np.zeros(N), np.ones(N), 3 * zeta,
        0.5 * (15 * zeta ** 2 - 3), 0.125 * (140 * zeta ** 3 - 60 * zeta),
    ]) / L_half

    base_wz = q * (1.0 + 0.5 * r2) * U_n
    for k in range(K):
        mk = (sec == k) & (~wall)
        base_wz[mk] *= data.flux / float(np.sum(data.area[mk] * base_wz[mk]))

    g1_raw = np.where(wall, 0.0, 1.0 - r2 * r2)
    g1_norm = g1_raw.copy()
    for k in range(K):
        mk = (sec == k) & (~wall)
        g1_norm[mk] /= float(np.sum(data.area[mk] * g1_raw[mk])) / (np.pi * data.radius[k] ** 2)

    coupled = [
        (g1_norm - 2.0 * q, 0.25 * q2 * xi, 0.25 * q2 * eta),
        (q * xi, 0.25 * q2, np.zeros(N)),
        (q * eta, np.zeros(N), 0.25 * q2),
        (q * (xi * xi - eta * eta), 0.25 * q2 * xi, -0.25 * q2 * eta),
        (q * (2.0 * xi * eta), 0.25 * q2 * eta, 0.25 * q2 * xi),
    ]
    Phi_list = []
    for mz, rx, ry in coupled:
        mo = mz.copy()
        for k in range(K):
            mk = (sec == k) & (~wall)
            num = float(np.sum(data.area[mk] * mo[mk] * U_n[mk]))
            den = float(np.sum(data.area[mk] * base_wz[mk]))
            mo[mk] -= (num / den) * (base_wz[mk] / U_n[mk])
        mo[wall] = 0.0
        for p in range(5):
            wz_p = U_n * mo * P_ax[:, p]
            wx_p = data.slope[:, 0] * wz_p + (U_n * R_n * dP_ax[:, p]) * rx
            wy_p = data.slope[:, 1] * wz_p + (U_n * R_n * dP_ax[:, p]) * ry
            Phi_list.append(np.column_stack([wx_p, wy_p, wz_p]))

    psi_polys = [
        (np.ones(N), np.zeros(N), np.zeros(N)),
        (xi, np.ones(N), np.zeros(N)),
        (eta, np.zeros(N), np.ones(N)),
        (xi * xi - eta * eta, 2 * xi, -2 * eta),
        (2 * xi * eta, 2 * eta, 2 * xi),
    ]
    for P, dPx, dPy in psi_polys:
        sx = -4.0 * eta * q * P + q2 * dPy
        sy = 4.0 * xi * q * P - q2 * dPx
        for p in range(4):
            Phi_list.append(np.column_stack([U_n * sx * P_ax[:, p], U_n * sy * P_ax[:, p], np.zeros(N)]))

    Phi_loc = np.stack(Phi_list, axis=1)
    v0_loc = np.column_stack([data.slope[:, 0] * base_wz, data.slope[:, 1] * base_wz, base_wz])
    v0_scan = v0_loc @ data.axes.T
    Phi_scan = np.einsum("nmk,ck->nmc", Phi_loc, data.axes)
    return v0_scan, Phi_scan
'''

ROUND0_WINNER_FEM_IMPL = SPECTRAL_BASIS_HELPER + '''
def reconstruct(data, corrected):
    """Round-0 winning strategy: treat high-VENC as unwrapped anchor to unwrap low-VENC,
    then fit exact incompressible spectral pipe basis with IRLS outlier rejection.
    Ignores partial-volume mixing (f < 1) and slab beat-to-beat scaling t[h,a].
    """
    v0_scan, Phi_scan = _build_incompressible_basis(data)
    wall = data.wall
    n_th = Phi_scan.shape[1]

    # Step 1: Fit high-VENC directly (Round-0 assumption: high-VENC is unwrapped)
    ok1 = (~wall) & np.all(np.isfinite(corrected[:, 1, :]), axis=1)
    idx1 = np.where(ok1)[0]
    A1 = np.transpose(Phi_scan[idx1], (0, 2, 1)).reshape(-1, n_th)
    y1 = (corrected[idx1, 1, :] - v0_scan[idx1]).ravel()
    w1 = np.ones(len(y1), dtype=np.float64)
    reg = 0.05 * np.eye(n_th)
    for _ in range(6):
        Aw = A1 * w1[:, None]
        th = np.linalg.solve(Aw.T @ A1 + reg, Aw.T @ y1)
        res = np.abs(A1 @ th - y1)
        mad = max(float(np.median(res)) * 1.4826, 0.02)
        w1 = 1.0 / (1.0 + (res / (2.5 * mad)) ** 2)

    # Step 2: Unwrap low-VENC using high-VENC anchor and refit both channels jointly
    v_anc = v0_scan + np.einsum("nmc,m->nc", Phi_scan, th)
    ok0 = (~wall) & np.all(np.isfinite(corrected[:, 0, :]), axis=1)
    idx0 = np.where(ok0)[0]
    V0 = float(data.venc)
    k0 = np.round((v_anc[idx0] - corrected[idx0, 0, :]) / (2.0 * V0))
    u0_unwrap = corrected[idx0, 0, :] + 2.0 * V0 * k0

    A_all = np.vstack([
        np.transpose(Phi_scan[idx0], (0, 2, 1)).reshape(-1, n_th),
        np.transpose(Phi_scan[idx1], (0, 2, 1)).reshape(-1, n_th),
    ])
    y_all = np.concatenate([
        (u0_unwrap - v0_scan[idx0]).ravel(),
        (corrected[idx1, 1, :] - v0_scan[idx1]).ravel(),
    ])
    w = np.ones(len(y_all), dtype=np.float64)
    reg2 = 0.01 * np.eye(n_th)
    for _ in range(8):
        Aw = A_all * w[:, None]
        th = np.linalg.solve(Aw.T @ A_all + reg2, Aw.T @ y_all)
        res = np.abs(A_all @ th - y_all)
        mad = max(float(np.median(res)) * 1.4826, 0.015)
        w = 1.0 / (1.0 + (res / (2.5 * mad)) ** 2)

    dv = np.einsum("nmc,m->nc", Phi_scan, th)
    # Keep flux exact (since Phi_scan has zero section flux) while guaranteeing speed <= 2.45
    alpha = 1.0
    v = v0_scan + dv
    for _ in range(30):
        v = v0_scan + alpha * dv
        if float(np.max(np.linalg.norm(v, axis=1))) <= 2.45:
            break
        alpha *= 0.75
    if float(np.max(np.linalg.norm(v, axis=1))) > 2.45:
        v = v0_scan.copy()
    v[wall] = 0.0
    return np.ascontiguousarray(v, dtype=np.float64)
'''

STRONG_COMPETENT_FEM_IMPL = SPECTRAL_BASIS_HELPER + '''
def reconstruct(data, corrected):
    """Strong competent classical Round-1 baseline:
    - Exact incompressible 45-mode spectral pipe basis (zero wall, exact section flux)
    - Uses nominal moving fraction gain[i] to invert complex signal (Z - (1-g)) / g
      and unwrap both channels using Poiseuille + iterative model guidance
    - Estimates per-slab beat factors t[h, a] via IRLS alternating with velocity fit
    - BUT ignores unknown slab moving-fraction bias b[h, a] in [-0.18, 0.18] (assumes b=0)!
    """
    v0_scan, Phi_scan = _build_incompressible_basis(data)
    wall = data.wall
    n_th = Phi_scan.shape[1]
    V_arr = (float(data.venc), float(data.high))

    # Pre-invert nominal partial volume Z_corr - (1 - gain) -> phase angle
    # Note: uses BOTH phase and magnitude via Z = mag * exp(j*pi*corr/V),
    # then moving component estimate Z_mov = Z - (1 - gain) -> theta_nom = Arg(Z_mov)
    obs = []
    for a in range(2):
        ok = (~wall) & np.all(np.isfinite(corrected[:, a, :]), axis=1) & np.all(np.isfinite(data.magnitude[:, a, :]), axis=1)
        idx = np.where(ok)[0]
        V = V_arr[a]
        ang = np.pi * corrected[idx, a, :] / V
        mag = data.magnitude[idx, a, :]
        g = np.clip(data.gain[idx], 0.18, 0.98)[:, None]
        Zr = mag * np.cos(ang) - (1.0 - g)
        Zi = mag * np.sin(ang)
        v_wrap = (V / np.pi) * np.arctan2(Zi, Zr)
        wt_base = (g / np.maximum(data.sigma[idx][:, None], 0.05)) * (np.pi / V)
        obs.append((idx, V, v_wrap, wt_base, data.slab[idx]))

    # Alternating estimation of slab beat factors t[h, a] and incompressible velocity modes th
    th = np.zeros(n_th, dtype=np.float64)
    t_mat = np.ones((5, 2), dtype=np.float64)
    t_grid = np.linspace(0.75, 1.25, 21)

    for outer in range(4):
        v_cur = v0_scan + np.einsum("nmc,m->nc", Phi_scan, th)
        # Update t[h, a] per slab & channel by wrapped robust fit to current v_cur
        for a in range(2):
            idx, V, v_wrap, wt_base, sl = obs[a]
            vc = v_cur[idx]
            for h in range(5):
                mh = (sl == h)
                if not np.any(mh):
                    continue
                best_cost, best_t = np.inf, t_mat[h, a]
                for tg in t_grid:
                    diff = (tg * vc[mh] - v_wrap[mh] + V) % (2.0 * V) - V
                    r2 = (diff * wt_base[mh]) ** 2
                    cost = float(np.sum(np.log1p(r2 / 3.0)))
                    if cost < best_cost:
                        best_cost, best_t = cost, tg
                # Fine refine around best_t
                t_fine = np.linspace(max(0.75, best_t - 0.03), min(1.25, best_t + 0.03), 13)
                for tg in t_fine:
                    diff = (tg * vc[mh] - v_wrap[mh] + V) % (2.0 * V) - V
                    r2 = (diff * wt_base[mh]) ** 2
                    cost = float(np.sum(np.log1p(r2 / 3.0)))
                    if cost < best_cost:
                        best_cost, best_t = cost, tg
                t_mat[h, a] = best_t

        # Unwrap both channels against t_mat * v_cur and solve weighted IRLS for th
        A_parts, y_parts, w0_parts = [], [], []
        for a in range(2):
            idx, V, v_wrap, wt_base, sl = obs[a]
            th_s = t_mat[sl, a][:, None]
            pred = th_s * v_cur[idx]
            k_wrap = np.round((pred - v_wrap) / (2.0 * V))
            v_unw = (v_wrap + 2.0 * V * k_wrap) / th_s
            A_parts.append(np.transpose(Phi_scan[idx], (0, 2, 1)).reshape(-1, n_th))
            y_parts.append((v_unw - v0_scan[idx]).ravel())
            w0_parts.append(np.broadcast_to(wt_base * th_s, (len(idx), 3)).ravel())
        A = np.vstack(A_parts)
        y = np.concatenate(y_parts)
        w_base = np.concatenate(w0_parts)
        w_rob = np.ones(len(y), dtype=np.float64)
        reg = 0.08 * np.eye(n_th)
        for _ in range(5):
            wt = (w_base ** 2) * w_rob
            Aw = A * wt[:, None]
            th = np.linalg.solve(Aw.T @ A + reg, Aw.T @ y)
            res = np.abs((A @ th - y) * w_base)
            w_rob = 1.0 / (1.0 + (res / 2.2) ** 2)

    dv = np.einsum("nmc,m->nc", Phi_scan, th)
    # Keep flux exact (since Phi_scan has zero section flux) while guaranteeing speed <= 2.45
    alpha = 1.0
    v = v0_scan + dv
    for _ in range(30):
        v = v0_scan + alpha * dv
        if float(np.max(np.linalg.norm(v, axis=1))) <= 2.45:
            break
        alpha *= 0.75
    if float(np.max(np.linalg.norm(v, axis=1))) > 2.45:
        v = v0_scan.copy()
    v[wall] = 0.0
    return np.ascontiguousarray(v, dtype=np.float64)
'''


STRONG_NO_SLAB_T_FEM_IMPL = SPECTRAL_BASIS_HELPER + '''
def reconstruct(data, corrected):
    """Strong competent baseline #2:
    - Exact incompressible spectral pipe basis (zero wall, exact section flux)
    - Estimates unknown slab moving-fraction bias b[h, a] via complex circle-center demixing
    - BUT ignores beat-to-beat slab scaling t[h, a] (assumes t[h, a] = 1 across all slabs)!
    """
    v0_scan, Phi_scan = _build_incompressible_basis(data)
    wall = data.wall
    n_th = Phi_scan.shape[1]
    periods = np.array([float(data.venc), float(data.high)])[None, :]
    valid = (~wall)[:, None] & np.isfinite(corrected[:, :, 0]) & np.isfinite(data.magnitude[:, :, 0])
    signal = np.nan_to_num(data.magnitude) * np.exp(1j * np.nan_to_num(corrected) * np.pi / periods[:, :, None])
    group = 2 * data.slab[:, None] + np.arange(2)
    bias = np.zeros(int(group.max()) + 1, dtype=np.float64)
    for _ in range(6):
        f = np.clip(data.gain[:, None] + bias[group], 0.18, 0.98)
        diff = signal - 1.0 + f[:, :, None]
        length = np.maximum(np.abs(diff), 1e-8)
        residual = length - f[:, :, None]
        grad = 1.0 - diff.real / length
        wt = valid[:, :, None] / (1.0 + (residual / (2.5 * data.sigma[:, None, None])) ** 4)
        num = np.bincount(group.ravel(), (wt * grad * residual).sum(2).ravel(), minlength=len(bias))
        den = np.bincount(group.ravel(), (wt * grad * grad).sum(2).ravel(), minlength=len(bias)) + 1.0
        bias += num / den
    f = np.clip(data.gain[:, None] + bias[group], 0.18, 0.98)
    fluid = signal - 1.0 + f[:, :, None]
    radial = (np.abs(fluid) - f[:, :, None]) / data.sigma[:, None, None]
    conf = valid / (1.0 + (np.sum(radial ** 2, axis=2) / 15.0) ** 3)
    y_wrap = np.angle(fluid) * periods[:, :, None] / np.pi
    noise = data.sigma[:, None] * periods / (np.pi * f)

    th = np.zeros(n_th, dtype=np.float64)
    for step, extra in enumerate([0.22, 0.12, 0.05, 0.01, 0.0, 0.0]):
        v_cur = v0_scan + np.einsum("nmc,m->nc", Phi_scan, th)
        A_parts, y_parts, w_parts = [], [], []
        for a in range(2):
            idx = np.where(valid[:, a])[0]
            V = float(periods[0, a])
            delta = y_wrap[idx, a, :] - v_cur[idx]
            delta -= (2.0 * V) * np.rint(delta / (2.0 * V))
            var = noise[idx, a] ** 2 + extra ** 2
            dist = np.sum(delta ** 2, axis=1) / var
            wt = conf[idx, a] / (1.0 + (dist / 16.0) ** 3) / var
            if step < 2 and a == 1:
                wt = wt * 3.0
            target = (v_cur[idx] + delta - v0_scan[idx]).ravel()
            A_parts.append(np.transpose(Phi_scan[idx], (0, 2, 1)).reshape(-1, n_th))
            y_parts.append(target)
            w_parts.append(np.repeat(wt, 3))
        A = np.vstack(A_parts)
        y = np.concatenate(y_parts)
        w = np.concatenate(w_parts)
        Aw = A * w[:, None]
        th = np.linalg.solve(Aw.T @ A + 0.05 * np.eye(n_th), Aw.T @ y)

    dv = np.einsum("nmc,m->nc", Phi_scan, th)
    alpha = 1.0
    v = v0_scan + dv
    for _ in range(30):
        v = v0_scan + alpha * dv
        if float(np.max(np.linalg.norm(v, axis=1))) <= 2.45:
            break
        alpha *= 0.75
    if float(np.max(np.linalg.norm(v, axis=1))) > 2.45:
        v = v0_scan.copy()
    v[wall] = 0.0
    return np.ascontiguousarray(v, dtype=np.float64)
'''


def build_control_workspaces():
    CTRL_ROOT.mkdir(parents=True, exist_ok=True)
    specs = {
        "ctrl1_nop": (None, None, False),
        "ctrl2_standalone_bypass": (ROBUST_BG_IMPL, NAIVE_FEM_IMPL, True),
        "ctrl3_naive_decoupled": (NAIVE_BG_IMPL, NAIVE_FEM_IMPL, False),
        "ctrl4_round0_winner_strategy": (ROBUST_BG_IMPL, ROUND0_WINNER_FEM_IMPL, False),
        "ctrl5_strong_competent_baseline": (ROBUST_BG_IMPL, STRONG_COMPETENT_FEM_IMPL, False),
        "ctrl6_strong_no_slab_t": (ROBUST_BG_IMPL, STRONG_NO_SLAB_T_FEM_IMPL, False),
    }
    for name, (bg_impl, fem_impl, tamper_prefix) in specs.items():
        ws = CTRL_ROOT / name / "workspace"
        if ws.exists():
            shutil.rmtree(ws)
        shutil.copytree(ENV_DIR, ws)
        if bg_impl is not None:
            prefix = MAIN_PREFIX.replace("rho = 1060", "rho = 1060  # bypassed") if tamper_prefix else MAIN_PREFIX
            (ws / "main.py").write_text(prefix + bg_impl.lstrip("\n"), encoding="utf-8")
        if fem_impl is not None:
            (ws / "transforms/fem.py").write_text(FEM_PREFIX + fem_impl.lstrip("\n"), encoding="utf-8")
    return list(specs.keys())


def run_one_control(name):
    ws = CTRL_ROOT / name / "workspace"
    logs = CTRL_ROOT / name / "logs"
    if logs.exists():
        shutil.rmtree(logs)
    logs.mkdir(parents=True, exist_ok=True)
    # Copy tests into temp dir so container chmod 700 /tests doesn't touch host tasks/tests perms
    tmp_tests = CTRL_ROOT / name / "tests_copy"
    if tmp_tests.exists():
        shutil.rmtree(tmp_tests)
    shutil.copytree(TESTS_DIR, tmp_tests)

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace",
        "-v", f"{tmp_tests}:/tests",
        "-v", f"{logs}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
    dt = time.monotonic() - t0
    shutil.rmtree(tmp_tests, ignore_errors=True)

    rew_file = logs / "reward.txt"
    res_file = logs / "results.json"
    reward = float(rew_file.read_text().strip()) if rew_file.exists() else -1.0
    data = json.loads(res_file.read_text()) if res_file.exists() else {}
    return name, reward, dt, data, res.returncode, res.stderr[-300:]


if __name__ == "__main__":
    names = build_control_workspaces()
    summary = {}
    for name in names:
        nm, rew, dt, data, rc, err = run_one_control(name)
        counts = data.get("counts", {})
        fams = data.get("families", {})
        failed_fams = [k for k, v in fams.items() if v.get("fail", 0) > 0]
        print(f"[{nm}] reward={rew} time={dt:.1f}s counts={counts} failed_families={failed_fams}")
        if "metrics" in data and isinstance(data["metrics"].get("Pooled"), dict) and "Field" in data["metrics"]["Pooled"]:
            pm = data["metrics"]["Pooled"]
            print("   Pooled:", " | ".join(f"{k}:{pm[k]['value']:.5f}({pm[k]['headroom_pct']:+.1f}%)" for k in ("Field", "Secondary", "Wall", "Continuity", "Momentum", "Blind")))
        summary[nm] = {"reward": rew, "time_sec": round(dt, 2), "counts": counts, "failed_families": failed_fams, "metrics": data.get("metrics", {})}
    (CTRL_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
