#!/usr/bin/env bash
# Control 4: strong-competent-baseline (bug-free classical ECG processing + classical clinical features,
# passes all physical invariants, handles baseline/50-60 notch/basic dropouts/Hampel/LPF/Einthoven LS,
# but lacks coupled limb-gain estimation, harmonic line cancellation, cross-beat low-rank denoising,
# and nonlinear hexaxial/terminal-force phenotype descriptors)
set -euo pipefail
python3 - <<'PY'
from pathlib import Path

p = Path("/workspace/ecg_data.py").read_text()
head = p[:p.index("def restore(")]
body = '''def restore(raw, standardized, marks):
    from scipy.signal import medfilt, savgol_filter, butter as _butter, filtfilt as _filtfilt

    sig = raw.astype(np.float64).copy()
    n_leads, n_samp = sig.shape

    # 1. Detect exact zero runs (>= 8 consecutive zeros) and linearly interpolate per lead
    zero_mask = np.zeros_like(sig, dtype=bool)
    for l in range(n_leads):
        z = (sig[l] == 0.0)
        if z.any():
            # Find runs >= 8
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

    # 2. Hampel-style spike suppression using short median residual
    for l in range(n_leads):
        med = medfilt(sig[l], kernel_size=9)
        res = sig[l] - med
        mad = np.median(np.abs(res - np.median(res))) + 1e-6
        spikes = np.abs(res) > 7.5 * 1.4826 * mad
        # Do not suppress spikes right at R-peak marks (+-4 samples)
        for m in marks:
            spikes[max(0, int(m)-4):min(n_samp, int(m)+5)] = False
        sig[l, spikes] = med[spikes]

    # 3. Standard 50 Hz and 60 Hz IIR notches (Q=30)
    for f in _NOTCHES:
        sig = _notch(sig, f)

    # 4. Mild zero-phase low-pass filter (45 Hz, 3rd order) to tame EMG
    b_lp, a_lp = _butter(3, 45.0 / (_FS / 2.0), btype="low")
    sig = _filtfilt(b_lp, a_lp, sig, axis=-1)

    # 5. Extract beats and remove per-beat linear isoelectric baseline using TP/PQ edges
    B = len(marks)
    beats = np.empty((B, n_leads, 156), dtype=np.float64)
    t_win = np.arange(156, dtype=np.float64)
    edge_l = slice(0, 10)
    edge_r = slice(146, 156)
    for b, m in enumerate(marks):
        s = int(m) - 60
        seg = sig[:, s:s+156].copy()
        y0 = np.median(seg[:, edge_l], axis=1)
        y1 = np.median(seg[:, edge_r], axis=1)
        base = y0[:, None] + (y1 - y0)[:, None] * (t_win[None, :] / 155.0)
        beats[b] = seg - base

    # 6. Project limb leads onto exact Einthoven/Goldberger 2D subspace (using active leads when dropped)
    M = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [-1.0, 1.0],
        [-0.5, -0.5],
        [1.0, -0.5],
        [-0.5, 1.0],
    ], dtype=np.float64)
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

    # Exact algebraic reconstruction of derived leads to guarantee < 1e-15 identity error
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
    # Competent classical clinical features (mean QRS areas, peak R/S, simple width, lead energies)
    # Deliberately omits nonlinear hexaxial sector margins and terminal-vs-initial precordial decomposition
    N = beats.shape[0]
    med_b = np.median(beats, axis=1)  # (N, 12, 156)
    qrs = med_b[:, :, 42:81]          # (N, 12, 39)

    # Frontal features: mean & signed area & max/min of limb leads I, II, III, aVR, aVL, aVF
    area_limb = qrs[:, :6, :].mean(axis=-1)
    peak_pos = qrs[:, :6, :].max(axis=-1)
    peak_neg = qrs[:, :6, :].min(axis=-1)
    net_limb = peak_pos + peak_neg
    # Normalized I and aVF
    norm_f = np.sqrt(area_limb[:, 0]**2 + area_limb[:, 5]**2) + 1e-4
    f1 = np.concatenate([
        area_limb / norm_f[:, None],
        net_limb / (np.abs(peak_pos) + np.abs(peak_neg) + 1e-4),
    ], axis=1)

    # Conduction features: QRS energy spread + precordial amplitudes & areas
    rms_all = np.sqrt(np.mean(qrs**2, axis=-1)) + 1e-4
    area_prec = qrs[:, 6:, :].mean(axis=-1) / rms_all[:, 6:]
    max_prec = qrs[:, 6:, :].max(axis=-1) / rms_all[:, 6:]
    min_prec = qrs[:, 6:, :].min(axis=-1) / rms_all[:, 6:]
    # Simple QRS width proxy: fraction of samples above 25% of peak power
    pwr = np.sum(qrs**2, axis=1)  # (N, 39)
    width_proxy = (pwr > 0.15 * pwr.max(axis=1, keepdims=True)).mean(axis=1, keepdims=True)
    f2 = np.concatenate([area_prec, max_prec, min_prec, width_proxy * 4.0], axis=1)

    return np.clip(f1, -10.0, 10.0), np.clip(f2, -10.0, 10.0)
'''
Path("/workspace/ecg_loss.py").write_text(head2 + body2)
PY
