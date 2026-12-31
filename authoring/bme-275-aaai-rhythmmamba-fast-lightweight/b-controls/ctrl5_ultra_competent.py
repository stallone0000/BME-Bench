"""Wrong Control 5: ultra-competent baseline (exact FusionStem/SpectralLayer/Block inversion, properly regularized static strip + tile RGB regression, MAD occlusion gating, STFT+Viterbi HR + phase-tracked 3-harmonic waveform)."""
from pathlib import Path

from ctrl4_strong_baseline import STEM_EXT

PRED_EXT = '''
from scipy.signal import butter, filtfilt, savgol_filter, hilbert

def _invert_spectral_and_block(channels):
    T, C = channels.shape
    x_fre = np.fft.fft(channels, axis=0, norm="ortho")
    f = np.fft.fftfreq(T, 1.0 / 30.0)
    r = -1.0 / (1.0 + (f / 0.48) ** 4) + 0.08 * np.exp(-((np.abs(f) - 3.0) / 2.0) ** 2)
    im = 0.15 * np.sin(2.0 * np.pi * f / 30.0)
    H = r + 1j * im
    common = x_fre.mean(axis=1, keepdims=True)
    diff = x_fre - common
    x_inv_fre = common / (1.0 + H[:, None]) + diff / (1.0 + 0.8 * H[:, None])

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

    b_bp, a_bp = butter(3, [0.65 / 15.0, 8.0 / 15.0], btype="band")
    filt = filtfilt(b_bp, a_bp, rec, axis=0)
    med = np.median(filt, axis=1, keepdims=True)
    dev = np.abs(filt - med)
    scale = np.median(dev, axis=0, keepdims=True) + 1e-4
    w_q = 1.0 / (1.0 + (dev / (2.5 * scale)) ** 2)
    sig = (w_q * filt).sum(axis=1) / np.maximum(w_q.sum(axis=1), 1e-8)

    # STFT (3.0s window) + Viterbi DP HR tracker
    win_len = 90
    nfft = 4096
    freqs = np.fft.rfftfreq(nfft, d=1.0 / 30.0)
    f_mask = (freqs >= 47.0 / 60.0) & (freqs <= 148.0 / 60.0)
    f_grid = freqs[f_mask]
    bpm_grid = f_grid * 60.0
    n_f = len(bpm_grid)

    step = 4
    centers = np.arange(0, T, step)
    hann = np.hanning(win_len)
    pad = win_len // 2
    sig_pad = np.pad(sig, (pad, pad), mode="reflect")
    scores = np.empty((len(centers), n_f), dtype=np.float64)
    for idx, c in enumerate(centers):
        seg = sig_pad[c : c + win_len]
        seg = (seg - seg.mean()) * hann
        sp = np.abs(np.fft.rfft(seg, n=nfft))
        s1 = sp[f_mask]
        f2_idx = np.clip(np.round(2.0 * f_grid * nfft / 30.0).astype(int), 0, len(sp) - 1)
        s = s1 + 0.25 * sp[f2_idx]
        scores[idx] = s / (np.max(s) + 1e-12)

    dp = np.zeros_like(scores)
    back = np.zeros((len(centers), n_f), dtype=np.int32)
    dp[0] = np.log(scores[0] + 1e-4)
    lam_jump = 0.035
    for k in range(1, len(centers)):
        diff_bpm = bpm_grid[:, None] - bpm_grid[None, :]
        trans = dp[k - 1][None, :] - lam_jump * (diff_bpm ** 2)
        best_prev = np.argmax(trans, axis=1)
        dp[k] = np.log(scores[k] + 1e-4) + trans[np.arange(n_f), best_prev]
        back[k] = best_prev

    path = np.empty(len(centers), dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for k in range(len(centers) - 2, -1, -1):
        path[k] = back[k + 1, path[k + 1]]
    hr = np.interp(np.arange(T), centers, bpm_grid[path])
    hr = savgol_filter(hr, 25, 2)
    hr = np.clip(hr, 45.0, 150.0)
    for i in range(1, T):
        hr[i] = np.clip(hr[i], hr[i - 1] - 1.95, hr[i - 1] + 1.95)

    # Phase-tracked sliding 3-harmonic projection (windowed RLS/OLS over 2.5s windows)
    dphi = 0.5 * (hr[:-1] + hr[1:]) / 1800.0
    phi = np.concatenate([[0.0], np.cumsum(dphi)]) * 2.0 * np.pi
    basis = np.column_stack([
        np.cos(phi), np.sin(phi),
        np.cos(2 * phi), np.sin(2 * phi),
        np.cos(3 * phi), np.sin(3 * phi),
    ])
    w = np.zeros(T, dtype=np.float64)
    w_sum = np.zeros(T, dtype=np.float64)
    half = 36
    hw = np.hanning(2 * half + 1)
    for c in range(0, T, 12):
        lo = max(0, c - half)
        hi = min(T, c + half + 1)
        wt = hw[lo - (c - half) : hi - (c - half)]
        B = basis[lo:hi] * wt[:, None]
        y = sig[lo:hi] * wt
        coef = np.linalg.solve(B.T @ B + 1e-3 * np.eye(6), B.T @ y)
        w[lo:hi] += wt * (basis[lo:hi] @ coef)
        w_sum[lo:hi] += wt
    w /= np.maximum(w_sum, 1e-8)

    w = w - w.mean()
    s = w.std()
    w = w / s if s > 1e-8 else np.cos(2 * np.pi * 1.2 * np.arange(T) / 30.0)
    w = np.clip(w, -6.0, 6.0)
    return np.column_stack([w, hr])
'''

def install(ws: Path, env_dir: Path) -> None:
    marker = "# --- editable extension ---\n"
    s_base = (env_dir / "stem.py").read_text().split(marker)[0] + marker
    p_base = (env_dir / "predictor.py").read_text().split(marker)[0] + marker
    (ws / "stem.py").write_text(s_base + 'import numpy as np\n' + STEM_EXT)
    (ws / "predictor.py").write_text(p_base + 'import numpy as np\n' + PRED_EXT)
