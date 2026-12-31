"""Control 4b: ultra-strong competent baseline adding temporal gain smoothing (drift +
bridge jump + common step) and 4-epoch f_b segmentation on top of full pilot/bridge/fault/U/GLS/debias."""
import math
import numpy as np

REF_RMS = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)
GRID_EDGES = []
for _r in range(4):
    for _c in range(4):
        _u = 4 * _r + _c
        if _c + 1 < 4:
            GRID_EDGES.append((_u, _u + 1))
        if _r + 1 < 4:
            GRID_EDGES.append((_u, _u + 4))


def _build_bases():
    H = np.array([[1.0]], dtype=np.float64)
    for _ in range(3):
        H = np.block([[H, H], [H, -H]])
    j = np.arange(200, dtype=np.float64)
    V = np.empty((8, 200), dtype=np.float64)
    for idx, k in enumerate((31, 37, 43, 49)):
        ang = (2.0 * np.pi * k / 200.0) * j
        V[2 * idx] = np.cos(ang)
        V[2 * idx + 1] = np.sin(ang)
    P5 = np.array([2.25 * math.sqrt(2.0 / 8.0) * (H[k] @ V) for k in range(5)])
    Proj5 = P5 / (200.0 * 2.25 ** 2)
    null_H = np.array([(H[k] @ V) / math.sqrt(800.0) for k in (5, 6, 7)])

    def band_b(freqs):
        B = np.empty((2 * len(freqs), 200), dtype=np.float64)
        s = math.sqrt(2.0 / 200.0)
        for idx, k in enumerate(freqs):
            ang = (2.0 * np.pi * k / 200.0) * j
            B[2 * idx] = s * np.cos(ang)
            B[2 * idx + 1] = s * np.sin(ang)
        return B

    B_lo = band_b((8, 9, 10, 11, 12))
    B_hi = band_b((18, 19, 20, 21, 22))
    N_basis = band_b(tuple(range(55, 86)))
    codes = np.array([((e // 4) + 2 * (e % 4)) % 5 for e in range(16)], dtype=np.int64)
    return Proj5, null_H, N_basis, B_lo, B_hi, codes


PROJ5, NULL_H, N_BASIS, B_LO, B_HI, CODES = _build_bases()


def _smooth_log_gains(log_g_raw, good, cp_bridge):
    w_arr = np.arange(16, dtype=np.float64)
    w_norm = (w_arr - 7.5) / 7.5
    med_g = np.zeros(16, dtype=np.float64)
    for w in range(16):
        g_idx = np.flatnonzero(good[w])
        med_g[w] = np.median(log_g_raw[w, g_idx]) if len(g_idx) else 0.0

    best_step = 8
    best_sse = 1e30
    for ws in range(3, 14):
        step_col = (w_arr >= ws).astype(np.float64)
        b_col = (w_arr >= cp_bridge).astype(np.float64)
        X = np.column_stack([np.ones(16), w_norm, w_norm ** 2, b_col, step_col])
        coef, _, _, _ = np.linalg.lstsq(X, med_g, rcond=None)
        sse = float(np.sum((med_g - X @ coef) ** 2))
        if sse < best_sse:
            best_sse = sse
            best_step = ws

    step_col = (w_arr >= best_step).astype(np.float64)
    b_col = (w_arr >= cp_bridge).astype(np.float64)
    X_full = np.column_stack([np.ones(16), w_norm, w_norm ** 2, b_col, step_col])
    reg = np.diag([0.0, 0.05, 0.25, 0.05, 0.02])
    log_g_sm = np.empty_like(log_g_raw)
    for e in range(16):
        ge = good[:, e]
        if np.sum(ge) >= 5:
            Xe = X_full[ge]
            ye = log_g_raw[ge, e]
            coef = np.linalg.solve(Xe.T @ Xe + reg, Xe.T @ ye)
            pred = X_full @ coef
            log_g_sm[:, e] = np.where(ge, 0.80 * pred + 0.20 * log_g_raw[:, e], pred)
        else:
            log_g_sm[:, e] = log_g_raw[:, e]
    return np.clip(log_g_sm, -1.0, 1.0)


def _segment_fb(diff_cal):
    med_lo = np.median(diff_cal[:, :, :3], axis=(0, 2))
    med_hi = np.median(diff_cal[:, :, 3:], axis=(0, 2))
    best_loss = 1e30
    best_f = None
    for e1 in (3, 4, 5):
        for e2 in (7, 8, 9):
            for e3 in (11, 12, 13):
                segs = [(0, e1), (e1, e2), (e2, e3), (e3, 16)]
                loss = 0.0
                f_lo = np.empty(16, dtype=np.float64)
                f_hi = np.empty(16, dtype=np.float64)
                for a, b in segs:
                    ml = float(np.mean(med_lo[a:b]))
                    mh = float(np.mean(med_hi[a:b]))
                    f_lo[a:b] = ml
                    f_hi[a:b] = mh
                    loss += float(np.sum((med_lo[a:b] - ml) ** 2) + np.sum((med_hi[a:b] - mh) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    best_f = (f_lo, f_hi)
    f_lo, f_hi = best_f
    return np.concatenate([np.repeat(f_lo[:, None], 3, axis=1), np.repeat(f_hi[:, None], 3, axis=1)], axis=1)


def _extract_raw(Y_all, M_all):
    N = Y_all.shape[0]
    Z_raw = np.zeros((N, 16, 6), dtype=np.float64)
    var_Z = np.full((N, 16, 6), 0.02, dtype=np.float64)

    samp_idx = np.linspace(0, N - 1, min(N, 40), dtype=int)
    proj_n = np.einsum("nwet,kt->nwek", Y_all[samp_idx].astype(np.float64), N_BASIS)
    sigma_e = math.sqrt(float(np.median(np.mean(proj_n ** 2, axis=-1))))

    for i in range(N):
        Y = Y_all[i].astype(np.float64)
        M = M_all[i].astype(np.float64)
        C5 = np.einsum("wet,kt->wek", Y, PROJ5)
        Cn = np.einsum("wet,kt->wek", Y, N_BASIS)
        en_noise = np.mean(Cn ** 2, axis=-1)
        Cnull = np.einsum("wet,kt->wek", Y, NULL_H)
        en_null = np.mean(Cnull ** 2, axis=-1)
        self_c = C5[:, np.arange(16), CODES]

        fault = (
            (en_noise < 0.25 * sigma_e ** 2)
            | (en_noise > 3.0 * sigma_e ** 2)
            | (en_null > 10.0 * sigma_e ** 2)
            | (self_c < 0.18)
            | (self_c > 3.2)
        )
        good = ~fault

        h_edge_w = np.zeros((16, len(GRID_EDGES)), dtype=np.float64)
        w_edge_w = np.zeros((16, len(GRID_EDGES)), dtype=np.float64)
        for ei, (u, v) in enumerate(GRID_EDGES):
            cu, cv = CODES[u], CODES[v]
            for w in range(16):
                vals = []
                su = C5[w, u, cu] + C5[w, u, cv]
                if good[w, u] and su > 0.2:
                    vals.append(C5[w, u, cv] / su)
                sv = C5[w, v, cv] + C5[w, v, cu]
                if good[w, v] and sv > 0.2:
                    vals.append(C5[w, v, cu] / sv)
                if vals:
                    h_edge_w[w, ei] = float(np.mean(vals))
                    w_edge_w[w, ei] = float(len(vals))

        best_cp = 8
        best_loss = 1e30
        for cp in range(4, 13):
            loss = 0.0
            for seg in (slice(0, cp), slice(cp, 16)):
                ws = w_edge_w[seg]
                hs = h_edge_w[seg]
                den = np.sum(ws, axis=0)
                mh = np.where(den > 0, np.sum(ws * hs, axis=0) / np.maximum(den, 1.0), 0.0)
                loss += float(np.sum(ws * (hs - mh[None, :]) ** 2))
            if loss < best_loss:
                best_loss = loss
                best_cp = cp

        def build_L_seg(seg):
            ws = w_edge_w[seg]
            hs = h_edge_w[seg]
            den = np.sum(ws, axis=0)
            mh = np.where(den > 0, np.sum(ws * hs, axis=0) / np.maximum(den, 1.0), 0.0)
            cand = [(mh[ei], ei) for ei in range(len(GRID_EDGES)) if mh[ei] > 0.085 and den[ei] >= 1]
            cand.sort(reverse=True)
            used = set()
            L = np.eye(16, dtype=np.float64)
            cnt = 0
            for val, ei in cand:
                if cnt >= 6:
                    break
                u, v = GRID_EDGES[ei]
                if u not in used and v not in used:
                    h_cl = float(np.clip(val, 0.11, 0.38))
                    L[u, u] = 1.0 - h_cl
                    L[u, v] = h_cl
                    L[v, u] = h_cl
                    L[v, v] = 1.0 - h_cl
                    used.add(u)
                    used.add(v)
                    cnt += 1
            return L

        L_pre = build_L_seg(slice(0, best_cp))
        L_post = build_L_seg(slice(best_cp, 16))

        g_raw = np.ones((16, 16), dtype=np.float64)
        for w in range(16):
            Lw = L_pre if w < best_cp else L_post
            Ep = np.zeros((16, 5), dtype=np.float64)
            for e in range(16):
                for ep in range(16):
                    if Lw[e, ep] != 0.0:
                        Ep[e, CODES[ep]] += Lw[e, ep]
            num = np.sum(C5[w] * Ep, axis=-1)
            den = np.sum(Ep * Ep, axis=-1)
            g_raw[w] = np.clip(num / np.maximum(den, 1e-6), math.exp(-1.05), math.exp(1.05))

        g_hat = np.exp(_smooth_log_gains(np.log(g_raw), good, best_cp))

        Y_lo = np.einsum("wet,kt->wek", Y, B_LO)
        Y_hi = np.einsum("wet,kt->wek", Y, B_HI)

        for w in range(16):
            Lw = L_pre if w < best_cp else L_post
            gw = g_hat[w]
            Hw = np.column_stack([gw[:, None] * (Lw @ M), np.ones(16)])
            g_idx = np.flatnonzero(good[w])
            if len(g_idx) < 7:
                Z_raw[i, w] = 0.0
                var_Z[i, w] = 1.0
                continue
            H_sub = Hw[g_idx]
            Y_both = np.concatenate([Y_lo[w, g_idx], Y_hi[w, g_idx]], axis=-1)
            pinv_H = np.linalg.pinv(H_sub)
            X_both = pinv_H @ Y_both
            res = Y_both - H_sub @ X_both
            lev = np.clip(1.0 - np.sum(H_sub * pinv_H.T, axis=-1), 0.05, 1.0)
            res_en = np.sum(res ** 2, axis=-1) / (20.0 * lev * sigma_e ** 2)
            max_k = int(np.argmax(res_en))
            if res_en[max_k] > 2.2 and len(g_idx) >= 8:
                g_idx = np.delete(g_idx, max_k)
                H_sub = Hw[g_idx]
                Y_both = np.concatenate([Y_lo[w, g_idx], Y_hi[w, g_idx]], axis=-1)
                pinv_H = np.linalg.pinv(H_sub)
                X_both = pinv_H @ Y_both

            kappa2 = np.sum(pinv_H[:3] ** 2, axis=-1)
            en_lo = np.sum(X_both[:3, :10] ** 2, axis=-1)
            en_hi = np.sum(X_both[:3, 10:] ** 2, axis=-1)
            noise_en = 10.0 * kappa2 * (sigma_e ** 2)
            a2_lo = np.maximum((en_lo - noise_en) / 200.0, 0.20)
            a2_hi = np.maximum((en_hi - noise_en) / 200.0, 0.12)
            A_hat = np.concatenate([np.sqrt(a2_lo), np.sqrt(a2_hi)])
            Z_raw[i, w] = np.log(A_hat / REF_RMS)
            sig2_s = np.concatenate([kappa2, kappa2]) * (sigma_e ** 2)
            a2_all = np.concatenate([a2_lo, a2_hi])
            v_noise = (sig2_s / (200.0 * a2_all)) * (1.0 + sig2_s / (40.0 * a2_all))
            var_Z[i, w] = v_noise + 0.0005
    return Z_raw, var_Z


def prepare_impl(eeg, maps, calibration):
    cal_eeg, cal_maps, cal_C, cal_S = calibration
    Z_cal_raw, _ = _extract_raw(cal_eeg, cal_maps)
    Z_cal_true = cal_S[:, None, :].astype(np.float64) + np.exp(0.5 * cal_S[:, None, :].astype(np.float64)) * cal_C.astype(np.float64)
    diff_cal = Z_cal_raw - Z_cal_true
    log_f = _segment_fb(diff_cal)

    Z_q_raw, var_q = _extract_raw(eeg, maps)
    Z_q = Z_q_raw - log_f[None, :, :]
    q_idx = [0, 1, 2, 14, 15]
    w_q = 1.0 / np.maximum(var_q[:, q_idx, :], 1e-4)
    prior = np.sum(w_q * Z_q[:, q_idx, :], axis=1) / np.sum(w_q, axis=1)
    logp = np.clip(-np.log(np.maximum(var_q, 1e-4)), -7.0, 7.0)
    grid = np.clip(Z_q[:, None, :, :], -5.0, 5.0)
    prior = np.clip(prior, -2.0, 2.0)
    return grid.astype(np.float32), prior.astype(np.float32), logp.astype(np.float32)
