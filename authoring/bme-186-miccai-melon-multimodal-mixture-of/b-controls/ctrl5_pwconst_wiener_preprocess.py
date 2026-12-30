# Control 5: piecewise-constant-wiener preprocess.py
# Strong baseline with nonlinear + lagged channels, robust IRLS, AND adaptive STFT Wiener denoising,
# but piecewise-constant per-1200-sample gains instead of continuous linear interpolation across knots.
import numpy as np
from scipy import signal
from scipy.fft import rfft


def create_spectrogram(accel_sequence, fs=20):
    sig = np.ascontiguousarray(accel_sequence.mean(axis=1), dtype=np.float64)
    _, _, Sxx = signal.spectrogram(
        sig, fs=fs, window=("tukey", 0.25), nperseg=64, noverlap=32,
        nfft=64, detrend="constant", scaling="spectrum", mode="psd"
    )
    return 10.0 * np.log10(Sxx + 1e-10)


def compute_window_features(accel_subset, sampling_interval_sec=0.05):
    x, y, z = accel_subset[:, 0], accel_subset[:, 1], accel_subset[:, 2]
    vm = np.sqrt(x * x + y * y + z * z)
    angle = np.rad2deg(np.arcsin(np.clip(x / vm, -1.0, 1.0)))
    yf = rfft(vm - np.mean(vm))
    yf[0] = 0.0
    mag = np.abs(yf)
    df = 0.0 if np.max(mag) == 0.0 else int(np.argmax(mag)) * (1.0 / (len(vm) * sampling_interval_sec))
    return np.array([vm.mean(), vm.std(ddof=1), angle.mean(), angle.std(ddof=1), df], dtype=np.float64)


def _make_channels(R):
    N = R.shape[0]
    Z = np.zeros((N, 12), dtype=np.float64)
    Z[:, 0:3] = R
    Z[1:, 3:6] = R[:-1]
    Z[2:, 6:9] = R[:-2]
    Z[:, 9:12] = R * np.abs(R) / 0.1
    return Z


def restore(wrist, witness, noise):
    B, N, _ = wrist.shape
    X = np.empty((B, N, 3), dtype=np.float64)
    sos_low = signal.butter(3, 0.35 / 10.0, btype="low", output="sos")
    sos_guide = signal.butter(4, 4.5 / 10.0, btype="low", output="sos")
    idx_all = np.arange(N)
    seg_len = 1200
    n_seg = N // seg_len
    win = signal.get_window("hann", 64)
    noise_pow = (noise**2) * np.sum(win**2) / (np.sum(win) ** 2)

    for b in range(B):
        Y = wrist[b].copy()
        R = witness[b]
        nan_mask = np.isnan(Y[:, 0])
        valid = ~nan_mask
        Z = _make_channels(R)

        Phi_pc = np.zeros((N, n_seg * 12), dtype=np.float64)
        for s in range(n_seg):
            Phi_pc[s * seg_len : (s + 1) * seg_len, s * 12 : (s + 1) * 12] = Z[s * seg_len : (s + 1) * seg_len]

        Y_fill = Y.copy()
        for c in range(3):
            Y_fill[nan_mask, c] = np.interp(idx_all[nan_mask], idx_all[valid], Y[valid, c])

        d2 = np.zeros_like(Y_fill)
        d2[1:-1] = Y_fill[1:-1] - 0.5 * (Y_fill[:-2] + Y_fill[2:])
        d2n = np.linalg.norm(d2, axis=1)
        med = np.median(d2n[valid])
        mad = np.median(np.abs(d2n[valid] - med)) * 1.4826 + 1e-6
        good = valid & (d2n < med + 6.0 * mad)

        gt = good[1:-1] & good[:-2] & good[2:]
        Phi_d2 = Phi_pc[1:-1] - 0.5 * (Phi_pc[:-2] + Phi_pc[2:])
        Y_d2 = Y[1:-1] - 0.5 * (Y[:-2] + Y[2:])
        reg = 1e-4 * np.eye(n_seg * 12)
        theta = np.linalg.solve(Phi_d2[gt].T @ Phi_d2[gt] + reg, Phi_d2[gt].T @ Y_d2[gt])

        w_obs = good.astype(np.float64)
        for _ in range(4):
            clean_obs = Y - Phi_pc @ theta
            ok = valid & (w_obs > 0.2)
            tmp = np.empty_like(clean_obs)
            for c in range(3):
                tmp[:, c] = np.interp(idx_all, idx_all[ok], clean_obs[ok, c])
            S_est = signal.sosfiltfilt(sos_guide, tmp, axis=0)
            res = clean_obs - S_est
            res_norm = np.where(valid, np.linalg.norm(res, axis=1), 0.0)
            r_scale = max(np.median(res_norm[valid]) * 1.4826, np.sqrt(3.0) * noise * 1.15)
            u = res_norm / (2.5 * r_scale + 1e-9)
            w_obs = np.where(valid, 1.0 / (1.0 + u**4), 0.0)
            w_obs[res_norm > max(4.5 * r_scale, 0.032)] = 0.0
            S_low = signal.sosfiltfilt(sos_low, tmp, axis=0)
            mask_w = w_obs > 0
            sw = np.sqrt(w_obs[mask_w])[:, None]
            theta = np.linalg.solve(
                (Phi_pc[mask_w] * sw).T @ (Phi_pc[mask_w] * sw) + reg,
                (Phi_pc[mask_w] * sw).T @ ((Y - S_low)[mask_w] * sw),
            )

        raw_clean = Y - Phi_pc @ theta
        ok = valid & (w_obs > 0.1)
        tmp = np.empty_like(raw_clean)
        for c in range(3):
            tmp[:, c] = np.interp(idx_all, idx_all[ok], raw_clean[ok, c])
        S_guide = signal.sosfiltfilt(sos_guide, tmp, axis=0)
        res_norm = np.where(valid, np.linalg.norm(raw_clean - S_guide, axis=1), np.inf)
        bad = nan_mask | (res_norm > max(5.0 * np.sqrt(3.0) * noise, 0.045))
        good_idx = idx_all[~bad]
        X_cur = np.empty_like(raw_clean)
        for c in range(3):
            X_cur[:, c] = np.interp(idx_all, good_idx, raw_clean[good_idx, c])
        S_slow = signal.sosfiltfilt(sos_low, X_cur, axis=0)
        dyn = X_cur - S_slow
        dyn_den = np.empty_like(dyn)
        pad = 64
        for c in range(3):
            x_pad = np.pad(dyn[:, c], pad, mode="reflect")
            f_stft, _, Zxx = signal.stft(x_pad, fs=20.0, window="hann", nperseg=64, noverlap=48)
            Pxx = np.abs(Zxx) ** 2
            gain = np.maximum(0.0, 1.0 - 1.15 * noise_pow / (Pxx + 1e-18))
            _, x_rec = signal.istft(Zxx * gain, fs=20.0, window="hann", nperseg=64, noverlap=48)
            dyn_den[:, c] = x_rec[pad : pad + N]
        X_b = S_slow + dyn_den
        nrm = np.linalg.norm(X_b, axis=1, keepdims=True)
        X[b] = np.clip(nrm, 0.25, 2.5) / np.maximum(nrm, 1e-9) * X_b
    return X
