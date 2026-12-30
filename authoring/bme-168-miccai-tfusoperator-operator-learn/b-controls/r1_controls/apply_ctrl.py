#!/usr/bin/env python3
"""Shared Round-1 bug-free control installer:
mode='c3_static'   -> Archived Round 0 winning strategy (full commissioning, static X_e = X_0)
mode='c4_gaussian' -> Strong competent baseline (full bug-free commissioning + exact c_e/lag/fraction/slip/baseline/2-imp,
                      continuous Gaussian MAP tracker ignoring discrete 9-hypothesis shocks)
mode='c5_nomem'    -> Strong shock-aware baseline (full bug-free commissioning + 9-hypothesis shocks + exact slip/baseline/2-imp,
                      ignoring slow viscoelastic memory c_e and transitional fraction[l])
"""
import sys
from pathlib import Path

MODE = sys.argv[1]
assert MODE in ("c3_static", "c4_gaussian", "c5_nomem"), MODE
WS = Path("/workspace")
MARKER = b"    # Extension point\n"

def patch_after_marker(rel: str, body: str) -> None:
    p = WS / rel
    raw = p.read_bytes()
    idx = raw.index(MARKER) + len(MARKER)
    p.write_bytes(raw[:idx] + body.encode("utf-8"))

patch_after_marker("models/encoder.py", '''    def frames(self, case):
        import numpy as np, torch
        o = np.arange(4, dtype=np.float64) * 3.0 - 4.5
        gx, gy, gz = np.meshgrid(o, o, o, indexing="ij")
        off = np.stack([gx, gy, gz], axis=-1).reshape(64, 3)
        ff = torch.from_numpy(np.ascontiguousarray(case["ff"], dtype=np.float32).reshape(48, 1, 12, 12, 12))
        fc = torch.from_numpy(np.broadcast_to((off / 48.0).astype(np.float32), (48, 64, 3)).copy())
        ct = torch.from_numpy(np.broadcast_to(case["ct"][None], (3, 16, 12, 12, 12)).reshape(48, 1, 12, 12, 12).astype(np.float32, copy=True))
        sc = torch.from_numpy(np.tile(((case["skull_center"][:, None, :] + off[None, :, :]) / 48.0 - 1.0).astype(np.float32), (3, 1, 1)))
        hz = torch.from_numpy(np.repeat(case["hz"], 16).astype(np.float32))
        pos = torch.from_numpy(np.tile(case["pos"], (3, 1)).astype(np.float32))
        ax = torch.from_numpy(np.tile(case["axis"], (3, 1)).astype(np.float32))
        return (ff, fc, ct, sc, hz, pos, ax)
''')

patch_after_marker("models/decoder.py", '''    def carriers(self, case, raw):
        import numpy as np
        mag = np.clip(raw.detach().cpu().numpy().astype(np.float64), 0.0, 1.0)
        mag = mag.reshape(3, 16, 1728).transpose(0, 2, 1)
        v = np.arange(12, dtype=np.float64) - 5.5
        vx, vy, vz = np.meshgrid(v, v, v, indexing="ij")
        disp = np.stack([vx, vy, vz], axis=-1).reshape(1728, 3)
        f_mhz = case["hz"].astype(np.float64) / 1e6
        phi = (2.0 * np.pi / 1.5) * f_mhz[:, None, None] * np.einsum("sd,vd->vs", case["axis"], disp)[None, :, :]
        return (mag * np.exp(1j * phi)).astype(np.complex128)

    def compound(self, case, kernel, delay, log_tx):
        import numpy as np
        f_mhz = case["hz"].astype(np.float64) / 1e6
        drive = case["drive"]
        Q = drive.shape[1]
        out = np.empty((3, Q, 1728), dtype=np.float64)
        for b, f in enumerate(f_mhz):
            g = np.exp((f / 0.4) * log_tx + 2j * np.pi * f * delay)
            out[b] = np.abs(np.einsum("qs,vs,s->qv", drive[b], kernel[b], g))
        return out.reshape(3, Q, 12, 12, 12)
''')

HELPER_CODE = f'''"""Bug-free vectorized control solver ({MODE})."""
import numpy as np

MODE = {MODE!r}

def _build_proj(N: int):
    t = (np.arange(N, dtype=np.float64) - 3.0) if N == 7 else (2.0 * np.arange(N, dtype=np.float64) / (N - 1.0) - 1.0)
    masks = np.empty((N, N - 2), dtype=np.int64)
    projs = np.empty((N, N - 2, N - 2), dtype=np.float64)
    # Full N x N projection matrix per pair i0: zero on dropped pair, P_orth on kept slots
    full_P = np.zeros((N, N, N), dtype=np.float64)
    for i0 in range(N):
        keep = np.array([j for j in range(N) if j != i0 and j != (i0 + 1) % N], dtype=np.int64)
        B = np.column_stack([np.ones(N - 2), t[keep]])
        Q, _ = np.linalg.qr(B)
        P_o = np.eye(N - 2) - Q @ Q.T
        masks[i0] = keep
        projs[i0] = P_o
        full_P[i0][np.ix_(keep, keep)] = P_o
    shifts = np.array([(np.arange(N) + h) % N for h in range(N)], dtype=np.int64)
    return masks, projs, full_P, shifts

PROJ_CACHE = {{7: _build_proj(7), 18: _build_proj(18), 20: _build_proj(20)}}


def _safe_delay(d: np.ndarray) -> np.ndarray:
    d = d - d.mean()
    mx = float(np.max(np.abs(d)))
    if mx > 6.99:
        d = d * (6.99 / mx)
    d = d - d.mean()
    return d


def _solve_band_pilots(A: np.ndarray, y: np.ndarray, ps_b: float) -> np.ndarray:
    P, S = A.shape
    thr_hi = np.percentile(y, 88)
    keep = (y > 0) & (y <= thr_hi)
    row_n = np.linalg.norm(A[keep], axis=1) + 1e-12
    An = A[keep] / row_n[:, None]
    yn = y[keep] / row_n
    M = (An.conj().T * (yn ** 2)) @ An / max(int(keep.sum()), 1)
    _, vecs = np.linalg.eigh(M)
    g0 = vecs[:, -1]
    scale = np.median(y[keep] / np.maximum(np.abs(A[keep] @ g0), 1e-9))
    g0 = g0 * scale

    rng = np.random.default_rng(12345)
    inits = [g0, g0 * np.exp(1j * rng.normal(0, 0.4, S)), g0 * np.exp(1j * rng.normal(0, 0.8, S)),
             vecs[:, -2] * scale]
    best_g = g0
    best_loss = 1e30
    c_cut = 3.0 * ps_b
    for g_init in inits:
        g = g_init.copy()
        for it in range(20):
            z = A @ g
            p = np.abs(z)
            res = y - p
            sc = max(ps_b, 1.4826 * np.median(np.abs(res))) if it < 4 else ps_b
            c = 3.0 * sc
            wt = np.where(np.abs(res) <= c, 1.0, (c / np.maximum(np.abs(res), 1e-12)) ** 2)
            u = np.conj(z) / np.maximum(p, 1e-12)
            uA = u[:, None] * A
            J = np.hstack([np.real(uA), -np.imag(uA)])
            JtW = J.T * wt[None, :]
            step = np.linalg.solve(JtW @ J + 1e-7 * np.eye(32), JtW @ res)
            g = g + step[:16] + 1j * step[16:]
        res = np.abs(y - np.abs(A @ g))
        loss = float(np.sum(np.minimum(res ** 2, c_cut ** 2)))
        if loss < best_loss:
            best_loss = loss
            best_g = g
    return best_g


def _commission(case: dict, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f_mhz = case["hz"].astype(np.float64) / 1e6
    ps = case["ps"].astype(np.float64)
    fs = case["fs"].astype(np.float64)

    gs = []
    A_pilots = []
    for b, f in enumerate(f_mhz):
        A_p = case["pilot"][b] * kernel[b, case["pv"][b]]
        A_pilots.append(A_p)
        gs.append(_solve_band_pilots(A_p, case["coarse"][b], ps[b]))

    mags = np.array([np.abs(g) for g in gs])
    ref = int(np.argmax(np.min(mags, axis=0)))
    phi = np.array([np.angle(g / g[ref]) for g in gs])
    grid = np.linspace(-7.0, 7.0, 1401)
    d = np.zeros(16, dtype=np.float64)
    for s in range(16):
        if s == ref:
            continue
        pred = 2.0 * np.pi * f_mhz[:, None] * grid[None, :]
        diff = np.angle(np.exp(1j * (pred - phi[:, s:s+1])))
        d[s] = grid[int(np.argmin(np.sum(diff ** 2, axis=0)))]
    d = _safe_delay(d)
    logm = np.array([np.log(np.maximum(np.abs(g), 1e-6)) for g in gs])
    f_rel = f_mhz / 0.4
    a = np.clip(np.sum(f_rel[:, None] * logm, axis=0) / np.sum(f_rel ** 2), -1.49, 0.94)

    B = case["burst"].shape[1]
    A_bursts = [case["burst"][b] * kernel[b, case["bv"][b]][:, None, :] for b in range(3)]
    fine = case["fine"]
    masks7, projs7, fullP7, shifts7 = PROJ_CACHE[7]

    C_eq = np.zeros((1, 32), dtype=np.float64)
    C_eq[0, :16] = 1.0
    _, _, Vt = np.linalg.svd(C_eq, full_matrices=True)
    Nnull = Vt[1:].T

    for _outer in range(5):
        best_hp = []
        for b, f in enumerate(f_mhz):
            g = np.exp((f / 0.4) * a + 2j * np.pi * f * d)
            p_all = np.abs(np.einsum("bjs,s->bj", A_bursts[b], g))  # (B, 7)
            # Vectorized (B, 7_h, 7_j) diffs
            diffs = fine[b][:, None, :] - p_all[:, shifts7]  # (B, 7, 7)
            # cost[b, h, i0] = diff^T P[i0] diff
            costs = np.einsum("bhj,ijk,bhk->bhi", diffs, fullP7, diffs)
            flat = costs.reshape(B, 49)
            idx = np.argmin(flat, axis=1)
            best_hp.append((idx // 7, idx % 7))

        for _ in range(2):
            H_gn = np.zeros((32, 32), dtype=np.float64)
            rhs = np.zeros(32, dtype=np.float64)
            for b, f in enumerate(f_mhz):
                g = np.exp((f / 0.4) * a + 2j * np.pi * f * d)
                Tp = A_pilots[b] * g[None, :]
                zp = Tp.sum(axis=-1)
                pp = np.abs(zp)
                res_p = case["coarse"][b] - pp
                c_thr = 3.0 * ps[b]
                wt = np.where(np.abs(res_p) <= c_thr, 1.0, 0.0) / (ps[b] ** 2)
                up = np.conj(zp) / np.maximum(pp, 1e-12)
                Jp = np.hstack([np.real(up[:, None] * (2j * np.pi * f) * Tp),
                                np.real(up[:, None] * (f / 0.4) * Tp)])
                H_gn += (Jp.T * wt[None, :]) @ Jp
                rhs += Jp.T @ (wt * res_p)

                inv_v = 1.0 / (fs[b] ** 2)
                hs, i0s = best_hp[b]
                for bi in range(B):
                    h = int(hs[bi]); i0 = int(i0s[bi])
                    keep = masks7[i0]
                    P_o = projs7[i0]
                    Tb = A_bursts[b][bi, shifts7[h, keep]] * g[None, :]
                    zb = Tb.sum(axis=-1)
                    pb = np.abs(zb)
                    ub = np.conj(zb) / np.maximum(pb, 1e-12)
                    Jb = np.hstack([np.real(ub[:, None] * (2j * np.pi * f) * Tb),
                                    np.real(ub[:, None] * (f / 0.4) * Tb)])
                    r_proj = P_o @ (fine[b, bi, keep] - pb)
                    J_proj = P_o @ Jb
                    H_gn += inv_v * (J_proj.T @ J_proj)
                    rhs += inv_v * (J_proj.T @ r_proj)

            step_red = np.linalg.solve(Nnull.T @ H_gn @ Nnull + 1e-8 * np.eye(31), Nnull.T @ rhs)
            step = Nnull @ step_red
            d = _safe_delay(d + step[:16])
            a = np.clip(a + step[16:], -1.49, 0.94)

    return _safe_delay(d), np.clip(a, -1.5, 0.95)


def _eval_monitor_band(A_mon: np.ndarray, X_prev: np.ndarray, X_cur: np.ndarray,
                       frac: np.ndarray, lag: float, f: float, M_z: np.ndarray,
                       use_frac: bool = True):
    N = len(frac)
    t_arr = frac if use_frac else np.ones(N, dtype=np.float64)
    Y = (1.0 - t_arr)[:, None] * X_prev[None, :] + t_arr[:, None] * X_cur[None, :]  # (N, 32)
    vec = A_mon * np.exp((f / 0.4) * Y[:, 16:] + 2j * np.pi * f * Y[:, :16])  # (N, 16)
    zc = vec.sum(axis=-1)
    p = np.abs(zc)
    u = np.conj(zc) / np.maximum(p, 1e-12)
    dp_dX = np.hstack([np.real(u[:, None] * (2j * np.pi * f) * vec),
                       np.real(u[:, None] * (f / 0.4) * vec)])  # (N, 32)
    dp_dz = (t_arr[:, None] * dp_dX) @ M_z  # (N, 8)
    # IIR filter g_l = lag g_(l-1) + (1-lag) p_l
    g_arr = np.empty(N, dtype=np.float64)
    J_g = np.empty((N, 8), dtype=np.float64)
    gp = 0.0
    dgp = np.zeros(8, dtype=np.float64)
    oml = 1.0 - lag
    for l in range(N):
        gp = lag * gp + oml * p[l]
        dgp = lag * dgp + oml * dp_dz[l]
        g_arr[l] = gp
        J_g[l] = dgp
    return g_arr, J_g


def _best_shift_pair_vec(y: np.ndarray, g_arr: np.ndarray, N: int):
    _, _, fullP, shifts = PROJ_CACHE[N]
    diffs = y[None, :] - g_arr[shifts]  # (N_h, N)
    costs = np.einsum("hj,ijk,hk->hi", diffs, fullP, diffs)  # (N_h, N_i0)
    idx = int(np.argmin(costs))
    h, i0 = divmod(idx, N)
    return (h, i0), float(costs[h, i0])


class ControlTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.X0 = None
        self.z_prev = np.zeros(8, dtype=np.float64)
        self.c_prev = np.zeros(8, dtype=np.float64)
        self.X_prev = None

    def step(self, case: dict, kernel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ep = int(case["epoch"])
        if ep == 0:
            self.reset()
            d0, a0 = _commission(case, kernel)
            self.X0 = np.concatenate([d0, a0])
            self.X_prev = self.X0.copy()
            return d0, a0

        if MODE == "c3_static":
            return _safe_delay(self.X0[:16].copy()), np.clip(self.X0[16:].copy(), -1.5, 0.95)

        f_mhz = case["hz"].astype(np.float64) / 1e6
        H = case["response"].astype(np.float64)
        shocks = case["shocks"].astype(np.float64)
        rho = float(case["rho"])
        beta = float(case["beta"])
        sd = float(case["sd"])
        lag = float(case["lag"])
        frac = case["fraction"].astype(np.float64)
        ms = case["ms"].astype(np.float64)
        trace = case["trace"].astype(np.float64)
        mon = case["monitor"]
        mv = case["mv"]
        N = len(frac)
        if N not in PROJ_CACHE:
            PROJ_CACHE[N] = _build_proj(N)
        masks, projs, _, shifts = PROJ_CACHE[N]
        A_mon = [mon[b] * kernel[b, mv[b]][None, :] for b in range(3)]

        if MODE == "c4_gaussian":
            # Strong bug-free baseline: exact c_e, lag, fraction, slip, baseline, 2-imp,
            # continuous Gaussian MAP tracker (no discrete 9-hypothesis shock selection)
            M_z = H[:, :8] + (1.0 - beta) * H[:, 8:]
            j_var = 0.45 * float(np.mean(np.sum(shocks ** 2, axis=1))) / 8.0
            prior_prec = np.eye(8) / (sd ** 2 + j_var)
            z_mean = rho * self.z_prev
            z_cur = z_mean.copy()
            for _outer in range(5):
                c_cur = beta * self.c_prev + (1.0 - beta) * z_cur
                X_cur = self.X0 + H @ np.concatenate([z_cur, c_cur])
                hps = []
                for b, f in enumerate(f_mhz):
                    g_arr, _ = _eval_monitor_band(A_mon[b], self.X_prev, X_cur, frac, lag, f, M_z, True)
                    hp, _ = _best_shift_pair_vec(trace[b], g_arr, N)
                    hps.append(hp)
                for _ in range(2):
                    c_cur = beta * self.c_prev + (1.0 - beta) * z_cur
                    X_cur = self.X0 + H @ np.concatenate([z_cur, c_cur])
                    H_gn = prior_prec.copy()
                    rhs = prior_prec @ (z_mean - z_cur)
                    for b, f in enumerate(f_mhz):
                        h, i0 = hps[b]
                        keep = masks[i0]
                        P_o = projs[i0]
                        g_arr, J_g = _eval_monitor_band(A_mon[b], self.X_prev, X_cur, frac, lag, f, M_z, True)
                        sh = shifts[h, keep]
                        r_p = P_o @ (trace[b, keep] - g_arr[sh])
                        J_p = P_o @ J_g[sh]
                        inv_v = 1.0 / (ms[b] ** 2)
                        H_gn += inv_v * (J_p.T @ J_p)
                        rhs += inv_v * (J_p.T @ r_p)
                    z_cur = z_cur + np.clip(np.linalg.solve(H_gn + 1e-6 * np.eye(8), rhs), -1.0, 1.0)
            c_cur = beta * self.c_prev + (1.0 - beta) * z_cur
            X_cur = self.X0 + H @ np.concatenate([z_cur, c_cur])
            self.z_prev = z_cur
            self.c_prev = c_cur
            self.X_prev = X_cur
            return _safe_delay(X_cur[:16]), np.clip(X_cur[16:], -1.5, 0.95)

        else:
            # c5_nomem: 9-hypothesis shock search + exact slip/baseline/2-imp,
            # but ignores slow viscoelastic memory c_e and assumes settled monitor (fraction=1)
            M_z = H[:, :8]
            cands = [np.zeros(8, dtype=np.float64)] + [shocks[k] for k in range(8)]
            log_priors = [np.log(0.55)] + [np.log(0.45 / 8.0)] * 8
            best_obj = 1e30
            best_z = rho * self.z_prev
            inv_sd2 = 1.0 / (sd ** 2)
            for k, jmp in enumerate(cands):
                z_mu = rho * self.z_prev + jmp
                z_cur = z_mu.copy()
                for _outer in range(2):
                    X_cur = self.X0 + H @ np.concatenate([z_cur, np.zeros(8)])
                    hps = []
                    for b, f in enumerate(f_mhz):
                        g_arr, _ = _eval_monitor_band(A_mon[b], self.X_prev, X_cur, frac, lag, f, M_z, False)
                        hp, _ = _best_shift_pair_vec(trace[b], g_arr, N)
                        hps.append(hp)
                    for _ in range(2):
                        X_cur = self.X0 + H @ np.concatenate([z_cur, np.zeros(8)])
                        H_gn = inv_sd2 * np.eye(8)
                        rhs = inv_sd2 * (z_mu - z_cur)
                        for b, f in enumerate(f_mhz):
                            h, i0 = hps[b]
                            keep = masks[i0]
                            P_o = projs[i0]
                            g_arr, J_g = _eval_monitor_band(A_mon[b], self.X_prev, X_cur, frac, lag, f, M_z, False)
                            sh = shifts[h, keep]
                            r_p = P_o @ (trace[b, keep] - g_arr[sh])
                            J_p = P_o @ J_g[sh]
                            inv_v = 1.0 / (ms[b] ** 2)
                            H_gn += inv_v * (J_p.T @ J_p)
                            rhs += inv_v * (J_p.T @ r_p)
                        z_cur = z_cur + np.clip(np.linalg.solve(H_gn + 1e-6 * np.eye(8), rhs), -0.8, 0.8)
                X_cur = self.X0 + H @ np.concatenate([z_cur, np.zeros(8)])
                nll = 0.5 * inv_sd2 * float(np.sum((z_cur - z_mu) ** 2)) - log_priors[k]
                for b, f in enumerate(f_mhz):
                    g_arr, _ = _eval_monitor_band(A_mon[b], self.X_prev, X_cur, frac, lag, f, M_z, False)
                    _, cost = _best_shift_pair_vec(trace[b], g_arr, N)
                    nll += 0.5 * cost / (ms[b] ** 2)
                if nll < best_obj:
                    best_obj = nll
                    best_z = z_cur.copy()
            X_cur = self.X0 + H @ np.concatenate([best_z, np.zeros(8)])
            self.z_prev = best_z
            self.X_prev = X_cur
            return _safe_delay(X_cur[:16]), np.clip(X_cur[16:], -1.5, 0.95)
'''

helper_path = WS / "models" / "ctrl_helper.py"
helper_path.write_text(HELPER_CODE, encoding="utf-8")
helper_path.chmod(0o644)

patch_after_marker("models/model.py", '''    def calibrate(self, case, kernel):
        from .ctrl_helper import ControlTracker
        if not hasattr(self, "_ctrl_tracker"):
            self._ctrl_tracker = ControlTracker()
        return self._ctrl_tracker.step(case, kernel)
''')
print(f"Applied Control ({MODE})")
