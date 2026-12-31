"""Wrong Control 4: strong-competent-baseline (inverts FusionStem & SpectralLayer, static strip & tile RGB regression, MAD occlusion gating, STFT+Viterbi HR tracker)."""
from pathlib import Path

STEM_EXT = '''
from scipy.linalg import solve_banded
from scipy.signal import butter, filtfilt

_AB_CACHE = None

def _invert_fusion_stem(tokens):
    global _AB_CACHE
    T = tokens.shape[0]
    if _AB_CACHE is None:
        # Operator: y[t] = (1 + 2/32)*x[t] - (1/32)*x[clamp(t-2)] - (1/32)*x[clamp(t+2)]
        A = np.zeros((T, T), dtype=np.float64)
        for t in range(T):
            A[t, t] += 1.0 + 2.0 / 32.0
            A[t, max(0, t - 2)] -= 1.0 / 32.0
            A[t, min(T - 1, t + 2)] -= 1.0 / 32.0
        # Store as banded (u=2, l=2)
        ab = np.zeros((5, T), dtype=np.float64)
        for diag, row in [(2, 0), (1, 1), (0, 2), (-1, 3), (-2, 4)]:
            if diag >= 0:
                ab[row, diag:] = np.diag(A, k=diag)
            else:
                ab[row, : T + diag] = np.diag(A, k=diag)
        _AB_CACHE = ab
    flat = tokens.reshape(T, -1)
    inv = solve_banded((2, 2), _AB_CACHE, flat)
    return inv.reshape(tokens.shape)

def calibrate(tokens):
    log_rgb = _invert_fusion_stem(tokens)
    T = log_rgb.shape[0]
    b_hp, a_hp = butter(2, 0.35 / 15.0, btype="high")
    # High-pass to remove static reflectance offsets
    dlog = filtfilt(b_hp, a_hp, log_rgb, axis=0)

    # Reference strips: rows 0 and 5 (8 cells x 3 channels = 24, reduce via top/bottom means + x-gradient)
    top = dlog[:, 0, :, :]      # (T, 4, 3)
    bot = dlog[:, 5, :, :]      # (T, 4, 3)
    x_coord = np.array([-1.5, -0.5, 0.5, 1.5], dtype=np.float64)
    top_mean = top.mean(axis=1)
    bot_mean = bot.mean(axis=1)
    top_gx = (top * x_coord[None, :, None]).mean(axis=1)
    bot_gx = (bot * x_coord[None, :, None]).mean(axis=1)
    X_ref = np.concatenate([top_mean, bot_mean, top_gx, bot_gx], axis=1)  # (T, 12)

    skin = dlog[:, 1:5, :, :]   # (T, 4, 4, 3)
    raw_skin = log_rgb[:, 1:5, :, :]

    # Detect local occlusion frames per cell via robust deviation from median
    med_raw = np.median(raw_skin, axis=0, keepdims=True)
    dev = np.linalg.norm(raw_skin - med_raw, axis=-1)  # (T, 4, 4)
    mad = np.median(np.abs(dev - np.median(dev, axis=0, keepdims=True)), axis=0, keepdims=True) + 1e-4
    z_occ = np.maximum(0.0, (dev - np.median(dev, axis=0, keepdims=True)) / (1.4826 * mad) - 4.0)
    conf = np.clip(np.exp(-0.6 * z_occ ** 2), 0.001, 1.0)

    # Static per-tile ridge regression onto reference strips, then static per-tile G onto [R, B]
    out_val = np.empty((T, 4, 4), dtype=np.float64)
    I_ref = np.eye(X_ref.shape[1])
    I_rb = np.eye(2)

    for r in range(4):
        for c in range(4):
            w = conf[:, r, c]
            sw = np.sqrt(w)[:, None]
            Xw = X_ref * sw
            Yw = skin[:, r, c, :] * sw
            G_ref = Xw.T @ Xw
            lam_ref = 1e-4 * np.trace(G_ref) / X_ref.shape[1] + 1e-10
            beta_ref = np.linalg.solve(G_ref + lam_ref * I_ref, Xw.T @ Yw)
            res = skin[:, r, c, :] - X_ref @ beta_ref  # (T, 3)

            RB = res[:, [0, 2]]
            G = res[:, 1]
            RBw = RB * sw
            Gw = G * sw[:, 0]
            G_rb = RBw.T @ RBw
            lam_rb = 1e-4 * np.trace(G_rb) / 2.0 + 1e-10
            beta_rb = np.linalg.solve(G_rb + lam_rb * I_rb, RBw.T @ Gw)
            # Keep pulse sign positive for increased absorption (-delta log I)
            pulse_est = -(G - RB @ beta_rb) * 1000.0
            out_val[:, r, c] = pulse_est

    # Additional outlier check on residual pulse magnitude
    med_p = np.median(out_val, axis=(1, 2), keepdims=True)
    diff_p = np.abs(out_val - med_p)
    mad_p = np.median(diff_p) + 0.5
    conf2 = conf * np.clip(np.exp(-0.15 * np.maximum(0.0, diff_p / (1.4826 * mad_p) - 3.5) ** 2), 0.001, 1.0)
    conf2 = np.clip(conf2, 0.001, 1.0)

    out = np.empty((T, 4, 4, 2), dtype=np.float64)
    out[..., 0] = np.clip(out_val, -80.0, 80.0)
    out[..., 1] = conf2
    return out
'''

PRED_EXT = '''
from scipy.signal import butter, filtfilt, savgol_filter

def _invert_spectral_and_block(channels):
    T, C = channels.shape
    x_fre = np.fft.fft(channels, axis=0, norm="ortho")
    f = np.fft.fftfreq(T, 1.0 / 30.0)
    r = -1.0 / (1.0 + (f / 0.48) ** 4) + 0.08 * np.exp(-((np.abs(f) - 3.0) / 2.0) ** 2)
    im = 0.15 * np.sin(2.0 * np.pi * f / 30.0)
    H = r + 1j * im
    # Invert I + H(f)*(0.8 I + 0.05 J):
    # common mode eigenvalue: 1 + H(f), diff mode eigenvalue: 1 + 0.8*H(f)
    common = x_fre.mean(axis=1, keepdims=True)
    diff = x_fre - common
    x_inv_fre = common / (1.0 + H[:, None]) + diff / (1.0 + 0.8 * H[:, None])

    # Approximate steady-state Block.attn inversion assuming nominal gate ~ 0.95 (delta = 1.67)
    delta_nom = 0.15 + 1.6 * 0.95
    a_nom = np.exp(-delta_nom)
    z_inv = np.exp(-1j * 2.0 * np.pi * f / 30.0)
    H_lpf = (1.0 - a_nom) / (1.0 - a_nom * z_inv)
    H_blk = 0.25 + 0.75 * H_lpf
    x_inv_fre = x_inv_fre / H_blk[:, None]
    return np.fft.ifft(x_inv_fre, axis=0, norm="ortho").real

def predict(channels):
    T = channels.shape[0]
    rec = _invert_spectral_and_block(channels)

    # Robust inverse-variance + median fusion across 4 quadrants
    b_bp, a_bp = butter(3, [0.68 / 15.0, 7.8 / 15.0], btype="band")
    filt = filtfilt(b_bp, a_bp, rec, axis=0)
    med = np.median(filt, axis=1, keepdims=True)
    dev = np.abs(filt - med)
    scale = np.median(dev, axis=0, keepdims=True) + 1e-4
    w_q = 1.0 / (1.0 + (dev / (2.5 * scale)) ** 2)
    sig = (w_q * filt).sum(axis=1) / np.maximum(w_q.sum(axis=1), 1e-8)

    # Standard sliding-window STFT (4.0 s Hann window) + Viterbi DP HR tracker
    win_len = 120  # 4.0 seconds
    nfft = 4096
    freqs = np.fft.rfftfreq(nfft, d=1.0 / 30.0)
    f_mask = (freqs >= 47.0 / 60.0) & (freqs <= 148.0 / 60.0)
    f_grid = freqs[f_mask]
    bpm_grid = f_grid * 60.0
    n_f = len(bpm_grid)

    step = 6
    centers = np.arange(0, T, step)
    hann = np.hanning(win_len)
    pad = win_len // 2
    sig_pad = np.pad(sig, (pad, pad), mode="reflect")
    # Harmonic product / sum spectrum per window
    scores = np.empty((len(centers), n_f), dtype=np.float64)
    for idx, c in enumerate(centers):
        seg = sig_pad[c : c + win_len]
        seg = (seg - seg.mean()) * hann
        sp = np.abs(np.fft.rfft(seg, n=nfft))
        s1 = sp[f_mask]
        # Weak 2nd harmonic reinforcement
        f2_idx = np.clip(np.round(2.0 * f_grid * nfft / 30.0).astype(int), 0, len(sp) - 1)
        s = s1 + 0.25 * sp[f2_idx]
        scores[idx] = s / (np.max(s) + 1e-12)

    # Viterbi DP across centers
    dp = np.zeros_like(scores)
    back = np.zeros((len(centers), n_f), dtype=np.int32)
    dp[0] = np.log(scores[0] + 1e-4)
    lam_jump = 0.045
    for k in range(1, len(centers)):
        # allow up to +-10 bpm per 0.2s step
        diff_bpm = bpm_grid[:, None] - bpm_grid[None, :]
        trans = dp[k - 1][None, :] - lam_jump * (diff_bpm ** 2)
        best_prev = np.argmax(trans, axis=1)
        dp[k] = np.log(scores[k] + 1e-4) + trans[np.arange(n_f), best_prev]
        back[k] = best_prev

    path = np.empty(len(centers), dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for k in range(len(centers) - 2, -1, -1):
        path[k] = back[k + 1, path[k + 1]]
    hr_coarse = bpm_grid[path]
    hr = np.interp(np.arange(T), centers, hr_coarse)
    hr = savgol_filter(hr, 31, 2)
    hr = np.clip(hr, 45.0, 150.0)
    # Enforce |diff| <= 2.0
    for i in range(1, T):
        hr[i] = np.clip(hr[i], hr[i - 1] - 1.95, hr[i - 1] + 1.95)

    # Waveform normalization
    w = sig - sig.mean()
    s = w.std()
    w = w / s if s > 1e-8 else np.cos(2 * np.pi * 1.2 * np.arange(T) / 30.0)
    w = np.clip(w, -6.0, 6.0)

    out = np.empty((T, 2), dtype=np.float64)
    out[:, 0] = w
    out[:, 1] = hr
    return out
'''

def install(ws: Path, env_dir: Path) -> None:
    marker = "# --- editable extension ---\n"
    s_base = (env_dir / "stem.py").read_text().split(marker)[0] + marker
    p_base = (env_dir / "predictor.py").read_text().split(marker)[0] + marker
    (ws / "stem.py").write_text(s_base + 'import numpy as np\n' + STEM_EXT)
    (ws / "predictor.py").write_text(p_base + 'import numpy as np\n' + PRED_EXT)
