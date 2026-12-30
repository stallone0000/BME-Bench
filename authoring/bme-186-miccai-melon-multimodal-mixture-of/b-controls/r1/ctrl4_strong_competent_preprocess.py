# SPDX-License-Identifier: GPL-3.0-only
"""Control 4: Strong classical baseline (per-epoch integer k, piecewise-linear 12-ch IRLS,
cubic spline gap fill, adaptive STFT Wiener denoising; omits fractional f and nonlinear m,c)."""
import numpy as np
from scipy import signal, ndimage
from scipy.fft import rfft
from scipy.interpolate import CubicSpline


def create_spectrogram(accel_sequence, fs=20):
    sig = np.ascontiguousarray(np.mean(accel_sequence, axis=1), dtype=np.float64)
    _, _, Sxx = signal.spectrogram(
        sig, fs=fs, window=("tukey", 0.25), nperseg=64, noverlap=32,
        nfft=64, detrend="constant", return_onesided=True, scaling="spectrum", mode="psd",
    )
    return 10.0 * np.log10(Sxx + 1e-10)


def compute_window_features(accel_subset, sampling_interval_sec=0.05):
    w = np.ascontiguousarray(accel_subset, dtype=np.float64)
    x, y, z = w[:, 0], w[:, 1], w[:, 2]
    vm = np.sqrt(x * x + y * y + z * z)
    ang = np.rad2deg(np.arcsin(np.clip(x / vm, -1.0, 1.0)))
    yf = rfft(vm - np.mean(vm))
    yf[0] = 0.0
    mag = np.abs(yf)
    df = 0.0 if float(np.max(mag)) == 0.0 else float(int(np.argmax(mag))) / (len(vm) * sampling_interval_sec)
    return np.array([vm.mean(), vm.std(ddof=1), ang.mean(), ang.std(ddof=1), df], dtype=np.float64)


def _build_Z(U):
    N = U.shape[0]
    Z = np.zeros((N, 12), dtype=np.float64)
    Z[:, 0:3] = U
    Z[1:, 3:6] = U[:-1]
    Z[2:, 6:9] = U[:-2]
    Z[:, 9:12] = U * np.abs(U) / 0.1
    return Z


def _pwl_design(Z):
    """Piecewise linear knot design matrix: (N, n_knots * 12)."""
    N = Z.shape[0]
    n_knots = N // 1200 + 1
    Phi = np.zeros((N, n_knots * 12), dtype=np.float64)
    a = np.arange(1200, dtype=np.float64) / 1200.0
    for q in range(n_knots - 1):
        s0, s1 = q * 1200, (q + 1) * 1200
        Phi[s0:s1, q * 12 : (q + 1) * 12] = (1.0 - a)[:, None] * Z[s0:s1]
        Phi[s0:s1, (q + 1) * 12 : (q + 2) * 12] = a[:, None] * Z[s0:s1]
    return Phi


def _stft_wiener(y, noise_sd):
    """Adaptive STFT Wiener filter preserving active cadence/harmonics while denoising quiet."""
    N = y.shape[0]
    out = np.empty_like(y)
    # Remove smooth baseline before STFT so boundary artifacts are tiny
    base = ndimage.uniform_filter1d(y, size=61, axis=0, mode="reflect")
    hp = y - base
    nperseg = 64
    noverlap = 48
    for ax in range(3):
        _, _, Zxx = signal.stft(hp[:, ax], fs=20.0, window="hann", nperseg=nperseg, noverlap=noverlap)
        win_norm = np.sum(signal.get_window("hann", nperseg) ** 2) / (np.sum(signal.get_window("hann", nperseg)) ** 2)
        noise_pow = (noise_sd ** 2) * win_norm * 2.0
        pow_sm = ndimage.uniform_filter(np.abs(Zxx) ** 2, size=(1, 3), mode="nearest")
        gain = np.maximum(0.0, (pow_sm - 1.3 * noise_pow) / np.maximum(pow_sm, 1e-18))
        # High-frequency > 6 Hz attenuation
        freqs = np.fft.rfftfreq(nperseg, d=0.05)
        gain[freqs > 6.2] *= 0.05
        _, rec = signal.istft(Zxx * gain, fs=20.0, window="hann", nperseg=nperseg, noverlap=noverlap)
        out[:, ax] = base[:, ax] + rec[:N]
    return out


def restore(wrist, witness, noise):
    W = np.array(wrist, dtype=np.float64, copy=True)
    R = np.ascontiguousarray(witness, dtype=np.float64)
    B, N, _ = W.shape
    X = np.empty_like(W)
    n_epochs = N // 600
    t_idx = np.arange(N, dtype=np.float64)

    for b in range(B):
        wb = W[b].copy()
        rb = R[b]
        obs = np.all(np.isfinite(wb), axis=-1)

        # Initial linear fill for high-pass filtering
        w_init = wb.copy()
        for ax in range(3):
            w_init[~obs, ax] = np.interp(t_idx[~obs], t_idx[obs], wb[obs, ax])

        # High-pass to separate pickup from gravity/posture
        sos = signal.butter(3, 0.35, btype="highpass", fs=20.0, output="sos")
        w_hp = signal.sosfiltfilt(sos, w_init, axis=0)

        # Detect obvious electronic glitches via rolling median MAD
        med = ndimage.median_filter(w_hp, size=(9, 1))
        dev = np.linalg.norm(w_hp - med, axis=-1)
        mad = float(np.median(dev[obs])) * 1.4826 + 1e-6
        good = obs & (dev < max(0.055, 6.0 * mad))

        # Per-epoch integer k search (f fixed at 0.5 midpoint)
        U = np.zeros_like(rb)
        for j in range(n_epochs):
            s0, s1 = j * 600, (j + 1) * 600
            g_ep = good[s0:s1]
            best_k, best_loss = 0, np.inf
            for k in (0, 1, 2, 3):
                idx = np.arange(s0, s1)
                i0, i1 = idx - k, idx - k - 1
                r0 = np.where((i0 >= 0)[:, None], rb[np.maximum(i0, 0)], 0.0)
                r1 = np.where((i1 >= 0)[:, None], rb[np.maximum(i1, 0)], 0.0)
                u_try = 0.5 * r0 + 0.5 * r1
                # Simple 3-ch + quad fit on epoch to score k
                X_try = np.hstack([u_try, u_try * np.abs(u_try) / 0.1])
                if g_ep.sum() < 20:
                    continue
                coef, *_ = np.linalg.lstsq(X_try[g_ep], w_hp[s0:s1][g_ep], rcond=None)
                res = w_hp[s0:s1][g_ep] - X_try[g_ep] @ coef
                loss = float(np.mean(res * res))
                if loss < best_loss:
                    best_loss = loss
                    best_k = k
            idx = np.arange(s0, s1)
            i0, i1 = idx - best_k, idx - best_k - 1
            r0 = np.where((i0 >= 0)[:, None], rb[np.maximum(i0, 0)], 0.0)
            r1 = np.where((i1 >= 0)[:, None], rb[np.maximum(i1, 0)], 0.0)
            U[s0:s1] = 0.5 * r0 + 0.5 * r1

        Z = _build_Z(U)
        Phi = _pwl_design(Z)
        # Filter Phi identically to w_hp for unbiased estimation
        Phi_hp = signal.sosfiltfilt(sos, Phi, axis=0)
        p_dim = Phi.shape[1]
        reg = 1e-4 * np.eye(p_dim)

        # 3-iteration Huber IRLS
        wts = good.astype(np.float64)
        for _ in range(3):
            A_mat = (Phi_hp.T * wts) @ Phi_hp + reg
            B_mat = (Phi_hp.T * wts) @ w_hp
            theta = np.linalg.solve(A_mat, B_mat)
            res = w_hp - Phi_hp @ theta
            rn = np.linalg.norm(res, axis=-1)
            scale = float(np.median(rn[good])) * 1.4826 + 1e-6
            huber = np.minimum(1.0, (2.5 * scale) / np.maximum(rn, 1e-12))
            wts = obs.astype(np.float64) * huber

        pickup = Phi @ theta
        s_raw = wb - pickup

        # Reject residual electronic glitches (including gap-bordering ones)
        s_tmp = s_raw.copy()
        for ax in range(3):
            s_tmp[~obs, ax] = np.interp(t_idx[~obs], t_idx[obs], s_raw[obs, ax])
        s_med = ndimage.median_filter(s_tmp, size=(7, 1))
        r_norm = np.linalg.norm(s_tmp - s_med, axis=-1)
        r_mad = float(np.median(r_norm[obs])) * 1.4826 + 1e-6
        clean_mask = obs & (r_norm < max(0.045, 7.0 * r_mad))

        # Cubic spline interpolation over lost & glitch samples
        s_interp = np.empty_like(s_raw)
        valid_t = t_idx[clean_mask]
        for ax in range(3):
            cs = CubicSpline(valid_t, s_raw[clean_mask, ax], bc_type="natural")
            s_interp[:, ax] = cs(t_idx)

        X[b] = _stft_wiener(s_interp, float(noise))

    norms = np.linalg.norm(X, axis=-1, keepdims=True)
    X = np.where(norms < 0.25, X / np.maximum(norms, 1e-8) * 0.25, X)
    X = np.where(norms > 2.5, X / np.maximum(norms, 1e-8) * 2.5, X)
    return X
