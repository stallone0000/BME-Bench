    @staticmethod
    def prepare(eeg, maps, calibration):
        return _decoupled_static_prepare(eeg, maps, calibration)


import numpy as np

_REF_RMS = np.array([8.0, 8.0, 8.0, 5.0, 5.0, 5.0], dtype=np.float64)


def _build_bases():
    j = np.arange(200, dtype=np.float64)
    def bb(freqs):
        out = np.empty((2 * len(freqs), 200), dtype=np.float64)
        for i, k in enumerate(freqs):
            a = 2.0 * np.pi * k * j / 200.0
            out[2 * i] = np.cos(a)
            out[2 * i + 1] = np.sin(a)
        return out
    B_lo = bb((8, 9, 10, 11, 12))
    B_hi = bb((18, 19, 20, 21, 22))
    V_pi = bb((31, 37, 43, 49))
    W = np.array([[1.0]])
    for _ in range(3):
        W = np.block([[W, W], [W, -W]])
    P = np.empty((16, 200), dtype=np.float64)
    scale = 2.25 * np.sqrt(2.0 / 8.0)
    for e in range(16):
        r, c = divmod(e, 4)
        P[e] = scale * (W[(r + 2 * c) % 5] @ V_pi)
    return B_lo, B_hi, P


_B_LO, _B_HI, _P = _build_bases()


def _extract_naive_Z(eeg, maps):
    """Decoupled/naive: own-code gain only, nominal [F, N, 1], ignores L, U, H_w, t_w."""
    B, W, E, T = eeg.shape
    # Project onto pilot own-code -> rough gain & fault threshold
    p_norm2 = np.sum(_P ** 2, axis=1)  # (16,) = 1012.5
    # eeg: (B, W, E, T)
    Z_raw = np.zeros((B, W, 6), dtype=np.float64)
    ones = np.ones((16, 1), dtype=np.float64)

    for b in range(B):
        Y = eeg[b].astype(np.float64)  # (W, 16, 200)
        g_est = np.einsum("wet,et->we", Y, _P) / p_norm2[None, :]
        # Simple fault mask: gain out of physical [0.25, 3.5]
        good = (g_est > 0.25) & (g_est < 3.5)
        g_safe = np.clip(g_est, 0.30, 3.0)

        Y_lo = np.einsum("wet,kt->wek", Y, _B_LO) / 100.0  # (W, 16, 10)
        Y_hi = np.einsum("wet,kt->wek", Y, _B_HI) / 100.0
        M = maps[b].astype(np.float64)

        for w in range(W):
            clean = good[w]
            if clean.sum() < 6:
                clean = np.ones(16, dtype=bool)
            A = np.hstack([g_safe[w, :, None] * M, ones])[clean]
            pinv = np.linalg.pinv(A)[:3]
            for bi, Yb in enumerate((Y_lo[w], Y_hi[w])):
                xc = pinv @ Yb[clean]
                rms = np.sqrt(np.maximum(0.5 * np.sum(xc ** 2, axis=1), 0.1 ** 2))
                Z_raw[b, w, 3 * bi : 3 * bi + 3] = np.log(rms / _REF_RMS[3 * bi : 3 * bi + 3])
    return Z_raw


def _decoupled_static_prepare(eeg, maps, calibration):
    cal_eeg, cal_maps, cal_C, cal_S = calibration
    Z_cal_raw = _extract_naive_Z(cal_eeg, cal_maps)
    Z_cal_true = cal_S.astype(np.float64)[:, None, :] + np.exp(0.5 * cal_S.astype(np.float64)[:, None, :]) * cal_C.astype(np.float64)
    # Estimate cohort-shared log f_b (2, 16) via median over calibration subjects and 3 cortical channels
    diff = Z_cal_raw - Z_cal_true  # (K, 16, 6)
    log_f_lo = np.median(diff[:, :, :3], axis=(0, 2))
    log_f_hi = np.median(diff[:, :, 3:], axis=(0, 2))

    Z_q = _extract_naive_Z(eeg, maps)
    Z_q[:, :, :3] -= log_f_lo[None, :, None]
    Z_q[:, :, 3:] -= log_f_hi[None, :, None]

    S_hat = np.mean(Z_q[:, [0, 1, 2, 14, 15], :], axis=1)
    S_hat = np.clip(S_hat, -2.0, 2.0)
    Z_q = np.clip(Z_q, -5.0, 5.0)
    logp = np.full((eeg.shape[0], 16, 6), 2.5, dtype=np.float32)
    return Z_q[:, None, :, :].astype(np.float32), S_hat.astype(np.float32), logp
