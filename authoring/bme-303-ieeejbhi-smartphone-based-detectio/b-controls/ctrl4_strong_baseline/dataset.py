"""Control 4 (Strong Competent Baseline): Two-step quiet-gated leakage estimation + overlapping
block-wise 13-tap regularized Wiener cancellation with first-order gain correction.

Genuinely competent classical DSP implementation (typical strong LLM attempt),
without full joint basis-function time-varying IIR deconvolution.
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
        """Quiet-gated alpha estimation + overlapping block-wise 13-tap Wiener cancellation."""
        al = self.align(phone).astype(np.float64)
        x0, x1 = al[0], al[1]
        n = x0.shape[0]
        taps = 13

        # Step 1: Estimate lung leakage alpha from quietest 20% frames (lowest x1/x0 energy ratio)
        win_q = 200  # 50 ms
        hop_q = 100
        ratios = []
        alphas = []
        for s in range(0, n - win_q + 1, hop_q):
            e0 = float(np.dot(x0[s:s+win_q], x0[s:s+win_q]))
            e1 = float(np.dot(x1[s:s+win_q], x1[s:s+win_q]))
            if e0 > 1e-12:
                ratios.append(e1 / e0)
                a_est = float(np.dot(x0[s:s+win_q], x1[s:s+win_q]) / e0)
                alphas.append(a_est)
        ratios = np.asarray(ratios)
        alphas = np.asarray(alphas)
        q_thresh = np.percentile(ratios, 20.0)
        q_mask = ratios <= q_thresh
        alpha = float(np.clip(np.median(alphas[q_mask]), 0.0, 0.33))

        # Step 2: Overlapping 160 ms (640-sample) block-wise regularized 13-tap Wiener FIR
        X = np.zeros((n, taps), dtype=np.float64)
        for d in range(taps):
            if d == 0:
                X[:, d] = x1
            else:
                X[d:, d] = x1[:-d]

        win = 640
        hop = 160
        w_hann = np.hanning(win)
        num = np.zeros(n, dtype=np.float64)
        den = np.zeros(n, dtype=np.float64)

        # Global fallback filter estimated on loud segments (top 30% ambient energy)
        e1_blk = np.convolve(x1 ** 2, np.ones(200) / 200.0, mode="same")
        loud = e1_blk > np.percentile(e1_blk, 70.0)
        Xl = X[loud]
        y0l = x0[loud]
        reg_g = 1e-3 * float(np.mean(x1[loud] ** 2) + 1e-12) * np.eye(taps)
        h_global = np.linalg.solve(Xl.T @ Xl + reg_g, Xl.T @ y0l)

        p1_med = float(np.median(e1_blk) + 1e-12)
        for s in range(0, n - win + 1, hop):
            e = s + win
            Xb = X[s:e]
            y0b = x0[s:e]
            e1_local = float(np.mean(x1[s:e] ** 2))
            e0_local = float(np.mean(y0b ** 2))
            if e1_local > max(0.35 * e0_local, 1.5 * p1_med):
                reg_b = 2e-3 * e1_local * np.eye(taps)
                hb = np.linalg.solve(Xb.T @ Xb + reg_b, Xb.T @ y0b)
            else:
                hb = h_global
            res = y0b - Xb @ hb
            # First-order direct-tap lung-leakage rescaling (ignores reflection feedback & EIV bias)
            scale = max(0.4, 1.0 - alpha * hb[0])
            yb = res / scale
            num[s:e] += w_hann * yb
            den[s:e] += w_hann

        # Handle boundary regions
        nz = den > 1e-9
        y = np.zeros(n, dtype=np.float64)
        y[nz] = num[nz] / den[nz]
        if not np.all(nz):
            fallback = (x0 - X @ h_global) / max(0.4, 1.0 - alpha * h_global[0])
            y[~nz] = fallback[~nz]

        return np.clip(y, -1.0, 1.0)
