from itertools import combinations
import warnings

from scipy.ndimage import gaussian_filter1d as smooth

L = np.array([[1,0],[0,1],[-1,1],[-.5,-.5],[1,-.5],[-.5,1.]])
projection = L @ np.linalg.pinv(L)


# The six singleton and fifteen pair hypotheses leave at least four
# calibrated channels. Each mask selects free inverse gain corrections.
_faults = np.array([np.isin(np.arange(6), ids)
                    for n in range(3) for ids in combinations(range(6), n)])


def limb_calibration(template):
    # Remove slow offsets from a robust beat before measuring inconsistency.
    # For inverse gains h, ||(I-P) diag(h) Y||_F^2 = h.T @ gram @ h.
    y = smooth(template[:6], 1.2, axis=1) - smooth(template[:6], 9., axis=1)
    gram = (np.eye(6) - projection) * (y @ y.T)
    # Regularize weak leads, and charge each departure from the unit gauge
    # to avoid fitting noise in otherwise calibrated records.
    active = _faults[:, :, None] & _faults[:, None, :]
    lhs = gram * active + .01 * np.eye(6)
    rhs = -_faults.astype(float) * gram.sum(axis=1)
    delta = np.linalg.solve(lhs, rhs[..., None])[..., 0].clip(-.5, 1.)
    h = 1. + delta
    cost = ((h @ gram) * h).sum(1) + .01 * (delta**2).sum(1)
    cost += .006 * _faults.sum(1)
    return h[cost.argmin()]


def restore(raw, standardized, marks):
    from scipy.signal import medfilt, butter as _butter, filtfilt as _filtfilt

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

    # Estimate sparse calibration from the aligned ensemble, prior to LS.
    beats[:, :6] *= limb_calibration(np.median(beats, axis=0))[:, None]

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

    beats[:, :6] /= np.maximum(1., abs(beats[:, :6]).max(axis=1,keepdims=True) / 5.)
    return np.clip(beats, -5., 5.)
