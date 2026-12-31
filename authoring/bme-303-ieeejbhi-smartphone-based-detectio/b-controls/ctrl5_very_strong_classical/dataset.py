"""Control 5 (Very Strong Classical Baseline): Quiet-gated leakage cancellation (z = x1 - alpha*x0)
+ energy-gated overlapping short-window 13-tap regularized LS regression of x0 on z.

This represents a genuinely strong classical DSP solution (exact algebraic lung-leakage
elimination in the reference + burst gating + short-window LTV FIR tracking), but without
full IIR (I - alpha*H)^{-1} deconvolution or continuous spline basis tracking across fast
multipath modulation.
"""

import numpy as np
from scipy import signal
import torch
import torchaudio


class Recording:
    def resample_audio(self, audio, original_sample_rate, target_sample_rate):
        resampler_down = torchaudio.transforms.Resample(orig_freq=original_sample_rate, new_freq=target_sample_rate)
        audio_resampled = resampler_down(audio)
        return audio_resampled

    def butter_lowpass_filter(self, data, cutoff=1000, fs=48000, order=8):
        data_np = data.numpy()
        nyquist = 0.5 * fs
        normal_cutoff = cutoff / nyquist
        sos = signal.butter(order, normal_cutoff, btype='low', analog=False, output='sos')
        filtered = signal.sosfiltfilt(sos, data_np, axis=-1)
        return torch.from_numpy(filtered.copy()).float()

    def align(self, audio):
        filtered = self.butter_lowpass_filter(torch.tensor(audio))
        return self.resample_audio(filtered, 48000, 4000).numpy()

    def recover(self, phone, scope):
        """Leakage-eliminated reference z = x1 - alpha*x0 + burst-gated short-window 13-tap WLS."""
        al = self.align(phone).astype(np.float64)
        x0, x1 = al[0], al[1]
        n = x0.shape[0]
        taps = 13

        # Step 1: Robust quiet-frame estimation of lung leakage alpha
        win_q = 160  # 40 ms
        hop_q = 80
        ratios = []
        alphas = []
        for s in range(0, n - win_q + 1, hop_q):
            seg0 = x0[s:s + win_q]
            seg1 = x1[s:s + win_q]
            e0 = float(np.dot(seg0, seg0))
            e1 = float(np.dot(seg1, seg1))
            if e0 > 1e-12:
                ratios.append(e1 / e0)
                alphas.append(float(np.dot(seg0, seg1) / e0))
        ratios = np.asarray(ratios)
        alphas = np.asarray(alphas)
        q_cut = np.percentile(ratios, 18.0)
        q_mask = ratios <= q_cut
        alpha = float(np.clip(np.median(alphas[q_mask]), 0.0, 0.33))

        # Step 2: Leakage-free ambient proxy z = x1 - alpha * x0 = (I - alpha*H) u + noise
        z = x1 - alpha * x0

        # Smooth energy envelope of z vs quiet noise floor to gate cancellation cleanly
        sm_win = 81
        e_z = np.convolve(z ** 2, np.ones(sm_win) / sm_win, mode="same")
        e_x0 = np.convolve(x0 ** 2, np.ones(sm_win) / sm_win, mode="same")
        z_floor = float(np.percentile(e_z, 15.0))
        # Soft burst gate in [0, 1]: near 0 during quiet, near 1 during bursts
        snr_z = e_z / (z_floor + 1e-14)
        gate = np.clip((snr_z - 3.0) / 12.0, 0.0, 1.0)
        # If entire clip is pure quiet (boundary clip), return x0 directly
        if float(np.max(snr_z)) < 8.0 or float(np.mean(e_z)) < 0.02 * float(np.mean(e_x0) + 1e-14):
            return np.clip(x0, -1.0, 1.0)

        # Lag matrix of z (lags 0..12)
        Z = np.zeros((n, taps), dtype=np.float64)
        for d in range(taps):
            if d == 0:
                Z[:, d] = z
            else:
                Z[d:, d] = z[:-d]

        # Global fallback G estimated on loud frames
        loud = e_z > np.percentile(e_z, 75.0)
        Zl = Z[loud]
        y0l = x0[loud]
        reg_g = 1e-4 * float(np.mean(z[loud] ** 2) + 1e-14) * np.eye(taps)
        g_global = np.linalg.solve(Zl.T @ Zl + reg_g, Zl.T @ y0l)

        # Step 3: Overlapping 80 ms (320-sample) Hann-windowed 13-tap WLS of x0 on z
        win = 320
        hop = 80
        w_hann = np.hanning(win)
        num = np.zeros(n, dtype=np.float64)
        den = np.zeros(n, dtype=np.float64)

        for s in range(0, n - win + 1, hop):
            e = s + win
            Zb = Z[s:e]
            y0b = x0[s:e]
            ez_b = float(np.mean(z[s:e] ** 2))
            if ez_b > 8.0 * z_floor:
                reg_b = 5e-4 * ez_b * np.eye(taps)
                gb = np.linalg.solve(Zb.T @ Zb + reg_b, Zb.T @ y0b)
            else:
                gb = g_global
            est_c = Zb @ gb
            num[s:e] += w_hann * est_c
            den[s:e] += w_hann

        est_contam = np.zeros(n, dtype=np.float64)
        nz = den > 1e-9
        est_contam[nz] = num[nz] / den[nz]
        if not np.all(nz):
            est_contam[~nz] = Z[~nz] @ g_global

        y = x0 - gate * est_contam
        return np.clip(y, -1.0, 1.0)
