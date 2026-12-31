# GPL-3.0, see COPYING. Adapted 2026-12-31 for streaming EEG patches.
import torch
import torch.nn as nn


class MSSEncoder(nn.Module):
    def stft(self, sample, n_fft):
        spectral = torch.stft(
            input=sample.squeeze(1),
            n_fft=n_fft,
            hop_length=n_fft,
            window=torch.ones(n_fft, dtype=sample.dtype, device=sample.device),
            center=False,
            onesided=True,
            return_complex=True,
        )
        return torch.abs(spectral)

    # EDIT BELOW
    def forward(self, eeg, lead, nuisance):
        """Return one feature row per independent second."""
        return torch.zeros(len(eeg), 16)
