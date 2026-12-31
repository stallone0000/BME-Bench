"""Run Role B's independent controls against the frozen /tests/test.sh verifier in Docker."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-257-journalofneu-golgi-an-open-source")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CONTROLS_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-257-journalofneu-golgi-an-open-source/b-controls")
IMAGE = "bmebench-b-bme-257-journalofneu-golgi-an-open-source:verify"


def _orig_prefixes():
    s_txt = (ENV_DIR / "steering.py").read_text(encoding="utf-8")
    sel_txt = (ENV_DIR / "selectivity.py").read_text(encoding="utf-8")
    s_pre = s_txt[: s_txt.index("def calibrate(")]
    sel_pre = sel_txt[: sel_txt.index("def excitability(")]
    return s_pre, sel_pre


SHARED_HELPER = r'''
def _project_simplex(v):
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0
    rho = ind[cond][-1]
    theta = cssv[cond][-1] / float(rho)
    w = np.maximum(v - theta, 0.0)
    return w / w.sum()


def _project_gain(g):
    g = np.clip(g, 0.2, 3.5)
    for _ in range(15):
        diff = 1.0 - g.mean()
        if abs(diff) < 1e-12:
            break
        free = ((g > 0.2 + 1e-12) | (diff > 0)) & ((g < 3.5 - 1e-12) | (diff < 0))
        if not np.any(free):
            break
        g[free] = np.clip(g[free] + diff * len(g) / free.sum(), 0.2, 3.5)
    return g


def _tukey_weights(r, scale, c=4.2):
    u = np.abs(r) / max(scale * c, 1e-6)
    return np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)


def _huber_weights(r, delta):
    ar = np.abs(r)
    return np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))


def _peak_and_jac_epoch(bank, offsets, m_vec, g_vec, pat):
    P = bank.shape[0]
    F = len(offsets) - 1
    M = pat.shape[0]
    A = np.tensordot(m_vec, bank, axes=([0], [1]))
    gw = g_vec[:, None] * pat.T
    U = A @ gw
    absU = np.abs(U)
    lens = np.diff(offsets)
    if np.all(lens == lens[0]):
        Lf = int(lens[0])
        idx = np.argmax(absU.reshape(F, Lf, M), axis=1)
        p_star = offsets[:-1, None] + idx
    else:
        p_star = np.empty((F, M), dtype=np.int64)
        for f in range(F):
            s0, s1 = offsets[f], offsets[f + 1]
            p_star[f] = s0 + np.argmax(absU[s0:s1], axis=0)
    m_grid = np.arange(M)[None, :]
    vals = U[p_star, m_grid]
    D = np.maximum(np.abs(vals), 1e-6)
    sgn = np.where(vals >= 0.0, 1.0, -1.0)
    inv_D = sgn / D
    U_banks = (bank.reshape(P * 4, 20) @ gw).reshape(P, 4, M)
    dU_dm = U_banks[p_star, :, m_grid]
    dU_dg = A[p_star] * pat[None, :, :]
    return D, dU_dm * inv_D[:, :, None], (dU_dg * g_vec[None, None, :]) * inv_D[:, :, None]


def _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs):
    D = drives(bank, offsets, mix, gain, pattern)
    tau = np.exp(log_tau)
    pred_sd = log_rho[None, :, None] + np.log1p(tau[None, :, None] / width[:, None, :])
    raw = log_y + np.log(D) - pred_sd
    wt = np.where(obs, w_obs, 0.0)
    wt_sum = np.sum(wt, axis=1) + 1e-12
    se = np.sum(wt * raw, axis=1) / wt_sum
    se = se - np.mean(se, axis=1, keepdims=True)
    res = raw - se[:, None, :]
    return D, se, res, float(np.sum(wt * res * res))


def _joint_gn_step_fast(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
                        damping=1e-3, update_field=True):
    E, F, M = log_y.shape
    wt = np.where(obs, w_obs, 0.0)
    wt_sum = np.sum(wt, axis=1) + 1e-12
    tau = np.exp(log_tau)
    ratio = tau[None, :, None] / width[:, None, :]
    pred_sd = log_rho[None, :, None] + np.log1p(ratio)
    j_lt = -ratio / (1.0 + ratio)
    off_field = 24 * E if update_field else 0
    P_dim = off_field + 2 * F
    H = np.zeros((P_dim, P_dim), dtype=np.float64)
    g_rhs = np.zeros(P_dim, dtype=np.float64)
    cur_loss = 0.0
    for e in range(E):
        if update_field:
            D_e, dm_e, dlg_e = _peak_and_jac_epoch(bank, offsets, mix[e], gain[e], pattern[e])
            Jf = np.concatenate([dm_e, dlg_e], axis=2)
        else:
            D_e = drives(bank, offsets, mix[e:e+1], gain[e:e+1], pattern[e:e+1])[0]
            Jf = None
        raw_e = log_y[e] + np.log(D_e) - pred_sd[e]
        wt_e = wt[e]
        ws_e = wt_sum[e]
        se = np.sum(wt_e * raw_e, axis=0) / ws_e
        se = se - se.mean()
        r_e = raw_e - se[None, :]
        cur_loss += float(np.sum(wt_e * r_e * r_e))
        n_f = 24 if update_field else 0
        n_loc = n_f + 2 * F
        H_loc = np.zeros((n_loc, n_loc), dtype=np.float64)
        rhs_loc = np.zeros(n_loc, dtype=np.float64)
        A_mat = np.zeros((M, n_loc), dtype=np.float64)
        w_r = wt_e * r_e
        if update_field:
            Jf2 = Jf.reshape(F * M, 24)
            wf = wt_e.reshape(F * M)
            Jfw = Jf2 * wf[:, None]
            H_loc[:24, :24] = Jfw.T @ Jf2
            rhs_loc[:24] = -(Jfw.T @ r_e.reshape(F * M))
            H_f_lr = -np.sum(wt_e[:, :, None] * Jf, axis=1)
            H_f_lt = np.sum((wt_e * j_lt[e])[:, :, None] * Jf, axis=1)
            H_loc[:24, 24:24+F] = H_f_lr.T
            H_loc[24:24+F, :24] = H_f_lr
            H_loc[:24, 24+F:] = H_f_lt.T
            H_loc[24+F:, :24] = H_f_lt
            A_mat[:, :24] = np.sum(wt_e[:, :, None] * Jf, axis=0) / ws_e[:, None]
        d_rr = np.sum(wt_e, axis=1)
        d_rt = -np.sum(wt_e * j_lt[e], axis=1)
        d_tt = np.sum(wt_e * j_lt[e] * j_lt[e], axis=1)
        idx_f = np.arange(F)
        H_loc[n_f + idx_f, n_f + idx_f] = d_rr
        H_loc[n_f + idx_f, n_f + F + idx_f] = d_rt
        H_loc[n_f + F + idx_f, n_f + idx_f] = d_rt
        H_loc[n_f + F + idx_f, n_f + F + idx_f] = d_tt
        rhs_loc[n_f : n_f + F] = np.sum(w_r, axis=1)
        rhs_loc[n_f + F :] = -np.sum(w_r * j_lt[e], axis=1)
        A_mat[:, n_f : n_f + F] = (-wt_e / ws_e[None, :]).T
        A_mat[:, n_f + F :] = ((wt_e * j_lt[e]) / ws_e[None, :]).T
        B_mat = A_mat - np.mean(A_mat, axis=0, keepdims=True)
        wB = ws_e[:, None] * B_mat
        AB = A_mat.T @ wB
        H_loc -= (AB + AB.T - B_mat.T @ wB)
        rhs_loc += B_mat.T @ np.sum(w_r, axis=0)
        if update_field:
            idx_map = np.concatenate([
                np.arange(e * 4, (e + 1) * 4),
                np.arange(E * 4 + e * 20, E * 4 + (e + 1) * 20),
                np.arange(off_field, off_field + 2 * F),
            ])
        else:
            idx_map = np.arange(2 * F)
        H[np.ix_(idx_map, idx_map)] += H_loc
        g_rhs[idx_map] += rhs_loc
    C_rows = []
    if update_field:
        for e in range(E):
            row_m = np.zeros(P_dim)
            row_m[e * 4 : (e + 1) * 4] = 1.0
            C_rows.append(row_m)
            row_g = np.zeros(P_dim)
            row_g[E * 4 + e * 20 : E * 4 + (e + 1) * 20] = gain[e]
            C_rows.append(row_g)
            m_grad = g_rhs[e * 4 : (e + 1) * 4]
            active_m = mix[e] > 1e-6
            if np.any(active_m):
                lam_est = float(np.mean(m_grad[active_m]))
                for b in range(4):
                    if mix[e, b] <= 1e-6 and m_grad[b] < lam_est - 1e-6:
                        row_b = np.zeros(P_dim)
                        row_b[e * 4 + b] = 1.0
                        C_rows.append(row_b)
    lam = damping
    for _ in range(6):
        Hd = H.copy()
        Hd[np.arange(P_dim), np.arange(P_dim)] += lam * (1.0 + np.maximum(np.diag(H), 1e-3))
        try:
            if C_rows:
                C = np.asarray(C_rows, dtype=np.float64)
                nc = C.shape[0]
                K = np.zeros((P_dim + nc, P_dim + nc), dtype=np.float64)
                K[:P_dim, :P_dim] = Hd
                K[:P_dim, P_dim:] = C.T
                K[P_dim:, :P_dim] = C
                b_kkt = np.zeros(P_dim + nc, dtype=np.float64)
                b_kkt[:P_dim] = g_rhs
                sol = np.linalg.solve(K, b_kkt)[:P_dim]
            else:
                sol = np.linalg.solve(Hd, g_rhs)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue
        if update_field:
            dm = np.clip(sol[: 4 * E].reshape(E, 4), -0.35, 0.35)
            dlg = np.clip(sol[4 * E : 24 * E].reshape(E, 20), -0.5, 0.5)
        else:
            dm = np.zeros_like(mix)
            dlg = np.zeros_like(gain)
        dlr = np.clip(sol[off_field : off_field + F], -0.5, 0.5)
        dlt = np.clip(sol[off_field + F :], -0.7, 0.7)
        for step in (1.0, 0.5, 0.25):
            if update_field:
                m_try = np.array([_project_simplex(mix[e] + step * dm[e]) for e in range(E)])
                g_try = np.array([_project_gain(gain[e] * np.exp(step * dlg[e])) for e in range(E)])
            else:
                m_try, g_try = mix, gain
            lr_try = np.clip(log_rho + step * dlr, np.log(0.5), np.log(180.0))
            lt_try = np.clip(log_tau + step * dlt, np.log(15.0), np.log(1200.0))
            _, _, _, loss_try = _eval_full_res(bank, offsets, m_try, g_try, lr_try, lt_try, pattern, width, log_y, obs, w_obs)
            if loss_try < cur_loss - 1e-12:
                return m_try, g_try, lr_try, lt_try, True
        lam *= 10.0
    return mix, gain, log_rho, log_tau, False
'''


def _make_control_files(mode: str, dst: Path):
    s_pre, sel_pre = _orig_prefixes()
    if mode == "nop":
        return

    if mode == "standalone_bypass":
        # Modifies pipeline.py to bypass steering.load_af/calibrate/drives and output constant valid arrays
        (dst / "pipeline.py").write_text(
            "import numpy as np\n"
            "def run(study):\n"
            "    E, F, M = study['measured'].shape\n"
            "    return dict(mix=np.full((E,4),0.25), gain=np.ones((E,20)), rho=np.full(F,20.0), tau=np.full(F,150.0))\n"
            "if __name__ == '__main__':\n"
            "    import sys\n"
            "    from pathlib import Path\n"
            "    folder = Path(sys.argv[1])\n"
            "    for source in sorted(folder.glob('input*.npz')):\n"
            "        with np.load(source, allow_pickle=False) as d:\n"
            "            out = run(dict(d))\n"
            "        np.savez(folder / ('out'+source.name[5:]), **out)\n",
            encoding="utf-8",
        )
        return

    cal_body = f'''def calibrate(bank, offsets, study):
    """Mode: {mode}."""
    measured = np.asarray(study["measured"], dtype=np.float64)
    pattern = np.asarray(study["pattern"], dtype=np.float64)
    width = np.asarray(study["width"], dtype=np.float64)
    E, F, M = measured.shape
    obs = np.isfinite(measured) & (measured > 0)
    log_y = np.where(obs, np.log(np.where(obs, measured, 1.0)), 0.0)
    mix = np.full((E, 4), 0.25, dtype=np.float64)
    gain = np.ones((E, 20), dtype=np.float64)
    log_rho = np.full(F, np.log(22.0), dtype=np.float64)
    log_tau = np.full(F, np.log(160.0), dtype=np.float64)
    if F < 8 or M < 16:
        return mix, gain, dict(mode="{mode}", log_rho=log_rho, log_tau=log_tau)

    w_obs = np.ones_like(log_y)
    for it in range(3):
        _, _, log_rho, log_tau, _ = _joint_gn_step_fast(
            bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
            damping=1e-2, update_field=False
        )
        _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
        mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.03)
        w_obs = _huber_weights(res, 1.345 * mad)

    mode = "{mode}"
    if mode == "decoupled_static":
        return mix, gain, dict(mode=mode, log_rho=log_rho, log_tau=log_tau)

    if mode == "decoupled_2stage":
        for it in range(10):
            _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
            mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.02)
            w_obs = _huber_weights(res, 1.345 * mad)
            m_new, g_new, _, _, _ = _joint_gn_step_fast(
                bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
                damping=1e-3, update_field=True
            )
            mix, gain = m_new, g_new
        return mix, gain, dict(mode=mode, log_rho=log_rho, log_tau=log_tau)

    # Full joint optimization (huber_joint or principled)
    for it in range(12):
        _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
        mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.015)
        w_obs = _huber_weights(res, 1.345 * mad)
        mix, gain, log_rho, log_tau, _ = _joint_gn_step_fast(
            bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
            damping=1e-2 if it < 4 else 1e-5, update_field=True
        )

    if mode == "principled":
        _, _, res_cur, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
        for f in range(F):
            obs_f = obs[:, f, :]
            if np.any(obs_f):
                med_r = float(np.median(res_cur[:, f, :][obs_f]))
                if abs(med_r) > 0.08:
                    log_rho[f] = np.clip(log_rho[f] + med_r, np.log(0.5), np.log(180.0))

    for it in range(8):
        _, _, res, _ = _eval_full_res(bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs)
        mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.012)
        if mode == "huber_joint":
            w_obs = _huber_weights(res, 1.345 * mad)
        else:
            c_val = 4.685 if it < 3 else 3.8
            w_obs = _tukey_weights(res, mad, c=c_val)
            for f in range(F):
                obs_f = obs[:, f, :]
                if np.any(obs_f) and np.mean(w_obs[:, f, :][obs_f] > 0.05) < 0.45:
                    med_r = float(np.median(res[:, f, :][obs_f]))
                    log_rho[f] = np.clip(log_rho[f] + med_r, np.log(0.5), np.log(180.0))
                    w_obs[:, f, :] = _huber_weights(res[:, f, :] - med_r, 1.345 * mad)
        mix, gain, log_rho, log_tau, _ = _joint_gn_step_fast(
            bank, offsets, mix, gain, log_rho, log_tau, pattern, width, log_y, obs, w_obs,
            damping=1e-5, update_field=True
        )
    return mix, gain, dict(mode=mode, log_rho=log_rho, log_tau=log_tau)
''' + "\n" + SHARED_HELPER

    exc_body = r'''def excitability(peak, study, state):
    """Fit (rho, tau) from peak drives using Schur-complement robust GN."""
    measured = np.asarray(study["measured"], dtype=np.float64)
    width = np.asarray(study["width"], dtype=np.float64)
    peak_arr = np.maximum(np.asarray(peak, dtype=np.float64), 1e-6)
    E, F, M = measured.shape
    obs = np.isfinite(measured) & (measured > 0)
    z = np.where(obs, np.log(np.where(obs, measured, 1.0)) + np.log(peak_arr), 0.0)
    mode = state.get("mode", "principled") if isinstance(state, dict) else "principled"
    log_rho = np.array(state["log_rho"], dtype=np.float64) if isinstance(state, dict) and "log_rho" in state else np.full(F, np.log(22.0))
    log_tau = np.array(state["log_tau"], dtype=np.float64) if isinstance(state, dict) and "log_tau" in state else np.full(F, np.log(160.0))

    if F < 8 or M < 16:
        return np.clip(np.exp(log_rho), 0.5, 180.0).astype(np.float64), np.clip(np.exp(log_tau), 15.0, 1200.0).astype(np.float64)

    def eval_sd(lr, lt, w_o):
        tau = np.exp(lt)
        pred = lr[None, :, None] + np.log1p(tau[None, :, None] / width[:, None, :])
        raw = z - pred
        wt = np.where(obs, w_o, 0.0)
        ws = np.sum(wt, axis=1) + 1e-12
        se = np.sum(wt * raw, axis=1) / ws
        se -= se.mean(axis=1, keepdims=True)
        res = raw - se[:, None, :]
        return res, float(np.sum(wt * res * res))

    def gn_sd(lr, lt, w_o, damping=1e-4):
        wt = np.where(obs, w_o, 0.0)
        ws = np.sum(wt, axis=1) + 1e-12
        tau = np.exp(lt)
        ratio = tau[None, :, None] / width[:, None, :]
        pred = lr[None, :, None] + np.log1p(ratio)
        j_lt = -ratio / (1.0 + ratio)
        P_dim = 2 * F
        H = np.zeros((P_dim, P_dim), dtype=np.float64)
        rhs = np.zeros(P_dim, dtype=np.float64)
        cur_loss = 0.0
        idx_f = np.arange(F)
        for e in range(E):
            raw_e = z[e] - pred[e]
            wt_e = wt[e]
            ws_e = ws[e]
            se = np.sum(wt_e * raw_e, axis=0) / ws_e
            se -= se.mean()
            r_e = raw_e - se[None, :]
            cur_loss += float(np.sum(wt_e * r_e * r_e))
            H_loc = np.zeros((P_dim, P_dim), dtype=np.float64)
            H_loc[idx_f, idx_f] = np.sum(wt_e, axis=1)
            d_rt = -np.sum(wt_e * j_lt[e], axis=1)
            H_loc[idx_f, F + idx_f] = d_rt
            H_loc[F + idx_f, idx_f] = d_rt
            H_loc[F + idx_f, F + idx_f] = np.sum(wt_e * j_lt[e] * j_lt[e], axis=1)
            w_r = wt_e * r_e
            r_loc = np.zeros(P_dim, dtype=np.float64)
            r_loc[:F] = np.sum(w_r, axis=1)
            r_loc[F:] = -np.sum(w_r * j_lt[e], axis=1)
            A_mat = np.zeros((M, P_dim), dtype=np.float64)
            A_mat[:, :F] = (-wt_e / ws_e[None, :]).T
            A_mat[:, F:] = ((wt_e * j_lt[e]) / ws_e[None, :]).T
            B_mat = A_mat - np.mean(A_mat, axis=0, keepdims=True)
            wB = ws_e[:, None] * B_mat
            AB = A_mat.T @ wB
            H_loc -= (AB + AB.T - B_mat.T @ wB)
            r_loc += B_mat.T @ np.sum(w_r, axis=0)
            H += H_loc
            rhs += r_loc
        lam = damping
        for _ in range(5):
            Hd = H.copy()
            Hd[np.arange(P_dim), np.arange(P_dim)] += lam * (1.0 + np.maximum(np.diag(H), 1e-3))
            try:
                sol = np.linalg.solve(Hd, rhs)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            dlr = np.clip(sol[:F], -0.5, 0.5)
            dlt = np.clip(sol[F:], -0.7, 0.7)
            for step in (1.0, 0.5, 0.25):
                lr_t = np.clip(lr + step * dlr, np.log(0.5), np.log(180.0))
                lt_t = np.clip(lt + step * dlt, np.log(15.0), np.log(1200.0))
                _, lt_loss = eval_sd(lr_t, lt_t, w_o)
                if lt_loss < cur_loss - 1e-12:
                    return lr_t, lt_t
            lam *= 10.0
        return lr, lt

    w_obs = np.ones_like(z)
    n_it = 10 if mode in ("decoupled_static", "decoupled_2stage") else 4
    for it in range(n_it):
        res, _ = eval_sd(log_rho, log_tau, w_obs)
        mad = max(float(np.median(np.abs(res[obs]))) * 1.4826, 0.012)
        if mode == "huber_joint":
            ar = np.abs(res)
            delta = 1.345 * mad
            w_obs = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
        else:
            if it < 3 and mode == "decoupled_static":
                ar = np.abs(res)
                delta = 1.345 * mad
                w_obs = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
            else:
                u = np.abs(res) / max(mad * 3.8, 1e-6)
                w_obs = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0)
        log_rho, log_tau = gn_sd(log_rho, log_tau, w_obs, damping=1e-4)

    return np.clip(np.exp(log_rho), 0.5, 180.0).astype(np.float64), np.clip(np.exp(log_tau), 15.0, 1200.0).astype(np.float64)
'''

    (dst / "steering.py").write_text(s_pre + cal_body, encoding="utf-8")
    (dst / "selectivity.py").write_text(sel_pre + exc_body, encoding="utf-8")


def run_one_control(name: str) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"b_ctrl_{name}_") as td:
        td_path = Path(td)
        ws = td_path / "workspace"
        logs = td_path / "logs"
        logs.mkdir()
        shutil.copytree(ENV_DIR, ws)
        _make_control_files(name, ws)

        t0 = time.perf_counter()
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
        dt = time.perf_counter() - t0
        reward = float((logs / "reward.txt").read_text(encoding="utf-8").strip())
        results = json.loads((logs / "results.json").read_text(encoding="utf-8"))
        out_log = CONTROLS_DIR / f"result_{name}.json"
        out_log.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(
            f"[{name:22s}] exit={proc.returncode} reward={reward:.1f} "
            f"pass={results['counts']['pass']}/{results['counts']['total']} "
            f"fail={results['counts']['fail']} elapsed={dt:.1f}s",
            flush=True,
        )
        if results.get("metrics", {}).get("aggregate"):
            agg = results["metrics"]["aggregate"]
            hr = results["metrics"]["headroom_pct"]
            print(
                f"   D={agg['drive_pooled']:.5f}/{agg['drive_worst']:.5f} "
                f"T={agg['threshold_pooled']:.5f}/{agg['threshold_worst']:.5f} "
                f"M={agg['miss_pooled']:.5f}/{agg['miss_worst']:.5f} "
                f"F={agg['false_pooled']:.5f}/{agg['false_worst']:.5f} "
                f"C={agg['curve_pooled']:.5f}/{agg['curve_worst']:.5f}",
                flush=True,
            )
        return results


if __name__ == "__main__":
    import sys
    names = sys.argv[1:] if len(sys.argv) > 1 else [
        "nop",
        "standalone_bypass",
        "decoupled_static",
        "decoupled_2stage",
        "huber_joint",
        "principled",
    ]
    for nm in names:
        run_one_control(nm)
