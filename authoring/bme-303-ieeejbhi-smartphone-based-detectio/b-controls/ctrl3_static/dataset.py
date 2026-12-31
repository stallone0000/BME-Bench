"""Control 3: Decoupled static 13-tap Wiener FIR canceller ignoring channel time-variation & lung leakage."""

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
        """Static 13-tap Wiener FIR cancellation ignoring time-variation and lung leakage."""
        al = self.align(phone).astype(np.float64)
        x0, x1 = al[0], al[1]
        n = x0.shape[0]
        taps = 13
        X = np.zeros((n, taps), dtype=np.float64)
        for d in range(taps):
            if d == 0:
                X[:, d] = x1
            else:
                X[d:, d] = x1[:-d]
        reg = 1e-6 * np.mean(x1 ** 2) * np.eye(taps)
        h = np.linalg.solve(X.T @ X + reg, X.T @ x0)
        y = x0 - X @ h
        return np.clip(y, -1.0, 1.0)
