"""Control 4: Strong-competent classical baseline encoder.

Performs per-lung calibration, background detrending, cross-correlation shift estimation,
2-cluster KMeans program assignment, linear least-squares estimation of (g, b) per program,
prior subtraction, and single-Gaussian local refinement — without full dual-pulse deconvolution,
without full parallax/mount calibration, and without joint multi-component robust demixing.
"""
# APPEND_TO_ENCODER
import math
import numpy as np
from sklearn.cluster import KMeans
import alignment as _al

_Y, _X = np.mgrid[:64, :64].astype(np.float64)
_XN = (_X - 31.5) / 31.5
_YN = (_Y - 31.5) / 31.5
_BG_BASIS = np.stack([np.ones_like(_XN), _XN, _YN, _XN**2, _XN * _YN, _YN**2], axis=-1).reshape(4096, 6)
_BG_PINV = np.linalg.pinv(_BG_BASIS)

def _sat(z):
    if z < 5.5:
        return 5.5 + 2.0 * math.tanh((z - 5.5) / 2.0)
    if z > 57.5:
        return 57.5 + 2.0 * math.tanh((z - 57.5) / 2.0)
    return z

def _gauss(cx, cy, s1, s2, th, a=1.0):
    dx = _X - cx
    dy = _Y - cy
    c, s = math.cos(th), math.sin(th)
    r = dx * c + dy * s
    t = -dx * s + dy * c
    return a * np.exp(-0.5 * ((r / max(s1, 0.4)) ** 2 + (t / max(s2, 0.4)) ** 2))

def _encode_outputs(maps_4, masses_4, probs_4):
    B = maps_4.shape[0]
    queries = np.zeros((B, 4, 8), dtype=np.float32)
    for k in range(4):
        queries[:, k, k] = math.sqrt(8.0)
    keys = np.zeros((B, 4096, 8), dtype=np.float32)
    for k in range(4):
        keys[:, :, k] = np.log(np.maximum(maps_4[:, k, :], 1e-12)).astype(np.float32)
    mass = np.clip(masses_4, 0.0, 30.0).astype(np.float32)
    visual = np.zeros((B, 5, 8), dtype=np.float32)
    for k in range(5):
        visual[:, k, k] = 1.0
    words = np.full((B, 4, 8), -8.0, dtype=np.float32)
    p = np.clip(probs_4, 1e-4, 1.0 - 1e-4)
    for j in range(4):
        words[:, j, j] = (0.1 * np.log(p[:, j])).astype(np.float32)
        words[:, j, 4] = (0.1 * np.log(1.0 - p[:, j])).astype(np.float32)
    return queries, keys, mass, words, visual

def propose(cal_images, cal_reports, images, reports):
    w = _al._fit_calibration(cal_images, cal_reports)
    cal_pred = _al._predict_cal(reports, w)  # (B, 4, 6)
    B = len(images)

    # Detrend smooth background
    flat = images.astype(np.float64).reshape(B, 4096)
    coeffs = flat @ _BG_PINV.T
    clean = (flat - coeffs @ _BG_BASIS.T).reshape(B, 64, 64)

    # Render calibrated templates sum per study
    cal_tmps = np.zeros((B, 64, 64), dtype=np.float64)
    for i in range(B):
        for j in range(4):
            cal_tmps[i] += _gauss(*cal_pred[i, j])

    # Estimate per-study global shift via coarse FFT cross-correlation (range 4..9 px)
    shifts = np.zeros((B, 2), dtype=np.float64)
    for i in range(B):
        F1 = np.fft.rfft2(clean[i])
        F2 = np.fft.rfft2(cal_tmps[i])
        cc = np.fft.irfft2(F1 * np.conj(F2), s=(64, 64))
        best_val = -1e18
        best_d = (5.0, 0.0)
        for dy in range(-9, 10):
            for dx in range(-9, 10):
                r2 = dx * dx + dy * dy
                if 12 <= r2 <= 85:
                    val = cc[dy % 64, dx % 64]
                    if val > best_val:
                        best_val = val
                        best_d = (float(dx), float(dy))
        shifts[i] = best_d

    # Cluster into 2 programs with KMeans
    km = KMeans(n_clusters=2, n_init=10, random_state=0)
    labels = km.fit_predict(shifts)
    v_prog = km.cluster_centers_

    # Estimate (g, b) per program by simple least squares of clean ~ g*T_shifted + b*R_cal
    g_prog = np.array([1.0, 1.0], dtype=np.float64)
    b_prog = np.array([0.0, 0.0], dtype=np.float64)
    for p in (0, 1):
        idxs = np.where(labels == p)[0]
        if len(idxs) == 0:
            continue
        A_rows = []
        y_rows = []
        vp = v_prog[p]
        for i in idxs:
            t_cur = np.zeros((64, 64), dtype=np.float64)
            for j in range(4):
                cx, cy, s1, s2, th, a = cal_pred[i, j]
                t_cur += _gauss(_sat(cx + vp[0]), _sat(cy + vp[1]), s1 * 1.25, s2 * 1.25, th, a)
            A_rows.append(np.stack([t_cur.ravel(), cal_tmps[i].ravel()], axis=-1))
            y_rows.append(clean[i].ravel())
        A = np.concatenate(A_rows, axis=0)
        y = np.concatenate(y_rows, axis=0)
        sol, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
        g_prog[p] = float(np.clip(sol[0], 0.65, 1.35))
        b_prog[p] = float(np.clip(sol[1], -0.95, 0.95))

    # Reconstruct each row after subtracting estimated prior b*R_cal
    maps = np.zeros((B, 4, 4096), dtype=np.float64)
    masses = np.zeros((B, 4), dtype=np.float64)
    probs = np.zeros((B, 4), dtype=np.float64)

    for i in range(B):
        p = labels[i]
        vp = v_prog[p]
        gp = g_prog[p]
        bp = b_prog[p]
        # Subtract prior only where prior template has matching sign
        res_img = clean[i].copy()
        for j in range(4):
            rj = _gauss(*cal_pred[i, j])
            amp_r = float((res_img * rj).sum() / ((rj * rj).sum() + 1e-12))
            if bp * amp_r > 0.25 * (bp * bp):
                res_img -= bp * rj

        for j in range(4):
            cx, cy, s1, s2, th, a = cal_pred[i, j]
            mcx = _sat(cx + vp[0])
            mcy = _sat(cy + vp[1])
            # Local search ±2 px around midpoint
            best_score = -1e18
            best_c = (mcx, mcy)
            for ddy in (-2, -1, 0, 1, 2):
                for ddx in (-2, -1, 0, 1, 2):
                    g_test = _gauss(mcx + ddx, mcy + ddy, s1 * 1.15, s2 * 1.15, th, 1.0)
                    sc = float((res_img * g_test).sum() / (math.sqrt((g_test * g_test).sum()) + 1e-12))
                    if sc > best_score:
                        best_score = sc
                        best_c = (mcx + ddx, mcy + ddy)
            g_mid = _gauss(best_c[0], best_c[1], s1, s2, th, 1.0)
            gsum = float(g_mid.sum()) + 1e-12
            maps[i, j] = (g_mid / gsum).reshape(-1)

            g_wide = _gauss(best_c[0], best_c[1], s1 * 1.2, s2 * 1.2, th, 1.0)
            est_a = float((res_img * g_wide).sum() / ((g_wide * g_wide).sum() + 1e-12)) / max(gp, 0.5)
            est_a_clamped = min(0.32, max(0.0, 0.5 * est_a + 0.5 * a))
            m_val = min(27.5, est_a_clamped * gsum)
            # Ensure F pixel <= 0.35
            max_map = float(maps[i, j].max())
            if m_val * max_map > 0.34:
                m_val = 0.34 / max_map
            masses[i, j] = m_val

            snr = est_a / max(a, 0.04)
            probs[i, j] = 1.0 / (1.0 + math.exp(-(snr - 0.45) / 0.18))

    return _encode_outputs(maps, masses, probs)
