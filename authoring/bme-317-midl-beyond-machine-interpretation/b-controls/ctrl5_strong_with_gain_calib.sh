#!/usr/bin/env bash
# Control 5: strong-competent-baseline WITH consensus limb-gain calibration & 100/120Hz notch,
# representing a strong classical solver that carefully reads the limb-gain clause of CONTRACT.md,
# yet relies on standard per-beat filtering (no cross-beat subspace/template denoising, no joint
# baseline/transient spline modeling, and classical linear/angle features).
set -euo pipefail
python3 - <<'PY'
from pathlib import Path

p = Path("/workspace/ecg_data.py").read_text()
head = p[:p.index("def restore(")]
body = '''def restore(raw, standardized, marks):
    from itertools import combinations
    from scipy.signal import medfilt, butter as _butter, filtfilt as _filtfilt

    sig = raw.astype(np.float64).copy()
    n_leads, n_samp = sig.shape

    # 1. Detect exact zero runs (>= 8 consecutive zeros) and linearly interpolate per lead
    zero_mask = np.zeros_like(sig, dtype=bool)
    for l in range(n_leads):
        z = (sig[l] == 0.0)
        if z.any():
            padded = np.concatenate(([False], z, [False]))
            d = np.diff(padded.astype(np.int8))
            starts = np.flatnonzero(d == 1)
            ends = np.flatnonzero(d == -1)
            for s, e in zip(starts, ends):
                if e - s >= 8:
                    zero_mask[l, s:e] = True
            if zero_mask[l].any() and (~zero_mask[l]).sum() >= 2:
                idx = np.arange(n_samp)
                good = ~zero_mask[l]
                sig[l, zero_mask[l]] = np.interp(idx[zero_mask[l]], idx[good], sig[l, good])

    # 2. Hampel spike suppression
    for l in range(n_leads):
        med = medfilt(sig[l], kernel_size=9)
        res = sig[l] - med
        mad = np.median(np.abs(res - np.median(res))) + 1e-6
        spikes = np.abs(res) > 7.5 * 1.4826 * mad
        for m in marks:
            spikes[max(0, int(m)-4):min(n_samp, int(m)+5)] = False
        sig[l, spikes] = med[spikes]

    # 3. 50/60 Hz + 100/120 Hz notches + 48 Hz LPF
    for f in (50.0, 60.0, 100.0, 120.0):
        sig = _notch(sig, f)
    b_lp, a_lp = _butter(3, 48.0 / (_FS / 2.0), btype="low")
    sig = _filtfilt(b_lp, a_lp, sig, axis=-1)

    # 4. Extract beats & linear edge detrend
    B = len(marks)
    beats = np.empty((B, n_leads, 156), dtype=np.float64)
    t_win = np.arange(156, dtype=np.float64)
    for b, m in enumerate(marks):
        s = int(m) - 60
        seg = sig[:, s:s+156].copy()
        y0 = np.median(seg[:, :10], axis=1)
        y1 = np.median(seg[:, 146:], axis=1)
        base = y0[:, None] + (y1 - y0)[:, None] * (t_win[None, :] / 155.0)
        beats[b] = seg - base

    # 5. Consensus 4-of-6 limb-gain calibration across QRS samples (ignoring zero-run beats)
    M = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [-0.5, -0.5],
        [1.0, -0.5],
        [-0.5, 1.0],
    ], dtype=np.float64)
    valid_qrs = []
    for b, m in enumerate(marks):
        s = int(m) - 60
        if not zero_mask[:6, s+42:s+81].any():
            valid_qrs.append(beats[b, :6, 42:81])
    gains = np.ones(6, dtype=np.float64)
    if valid_qrs:
        Y = np.concatenate(valid_qrs, axis=1)  # (6, T)
        best_err = float("inf")
        best_sub = (0, 1, 2, 3)
        for sub in combinations(range(6), 4):
            Ms = M[list(sub)]
            Ys = Y[list(sub)]
            Ps = Ms @ np.linalg.pinv(Ms)
            err = float(np.linalg.norm(Ys - Ps @ Ys) / (np.linalg.norm(Ys) + 1e-8))
            if err < best_err:
                best_err = err
                best_sub = sub
        Ms = M[list(best_sub)]
        AB = np.linalg.pinv(Ms) @ Y[list(best_sub)]
        Yhat = M @ AB
        for l in range(6):
            if l not in best_sub:
                denom = float(np.dot(Yhat[l], Yhat[l])) + 1e-8
                g_est = float(np.dot(Y[l], Yhat[l]) / denom)
                if 0.45 <= g_est <= 2.15:
                    gains[l] = np.clip(g_est, 0.5, 2.0)
    beats[:, :6, :] /= gains[None, :, None]

    # 6. Project limb leads onto exact Einthoven/Goldberger 2D subspace
    P_full = M @ np.linalg.pinv(M)
    for b, m in enumerate(marks):
        s = int(m) - 60
        zm = zero_mask[:6, s:s+156]
        if not zm.any():
            beats[b, :6] = P_full @ beats[b, :6]
        else:
            for k in range(156):
                act = ~zm[:, k]
                if act.sum() >= 2:
                    Ma = M[act]
                    ab = np.linalg.lstsq(Ma, beats[b, :6, k][act], rcond=None)[0]
                    beats[b, :6, k] = M @ ab
                else:
                    beats[b, :6, k] = P_full @ beats[b, :6, k]

    beats = np.clip(beats, -5.0, 5.0)
    I = beats[:, 0, :]
    II = beats[:, 1, :]
    beats[:, 2, :] = II - I
    beats[:, 3, :] = -0.5 * (I + II)
    beats[:, 4, :] = I - 0.5 * II
    beats[:, 5, :] = II - 0.5 * I
    return np.clip(beats, -5.0, 5.0)
'''
Path("/workspace/ecg_data.py").write_text(head + body)

p2 = Path("/workspace/ecg_loss.py").read_text()
head2 = p2[:p2.index("def encode(")]
body2 = '''def encode(beats):
    N = beats.shape[0]
    med_b = np.median(beats, axis=1)
    qrs = med_b[:, :, 42:81]
    area_limb = qrs[:, :6, :].mean(axis=-1)
    vx = area_limb[:, 0]
    vy = area_limb[:, 5] / np.sqrt(0.75)
    norm_xy = np.hypot(vx, vy) + 1e-4
    ang = np.arctan2(vy, vx)
    f1 = np.column_stack([
        vx / norm_xy,
        vy / norm_xy,
        ang / np.pi,
        area_limb / norm_xy[:, None],
    ])
    rms_p = np.sqrt(np.mean(qrs[:, 6:, :]**2, axis=-1)) + 1e-4
    early_p = qrs[:, 6:, :18].mean(axis=-1) / rms_p
    late_p = qrs[:, 6:, 20:].mean(axis=-1) / rms_p
    pwr = np.sum(qrs**2, axis=1)
    w15 = (pwr > 0.15 * pwr.max(axis=1, keepdims=True)).mean(axis=1, keepdims=True)
    f2 = np.concatenate([early_p, late_p, w15 * 4.0], axis=1)
    return np.clip(f1, -10.0, 10.0), np.clip(f2, -10.0, 10.0)
'''
Path("/workspace/ecg_loss.py").write_text(head2 + body2)
PY
