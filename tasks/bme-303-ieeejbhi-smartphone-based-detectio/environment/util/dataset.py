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
        """Return a 4 kHz clean contact estimate. Extend this method."""
        return self.align(phone)[0]
