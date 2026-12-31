import math
import numpy as np
import torch
from functools import lru_cache


# BEGIN EDIT
def observations(video, memory):
    """Build calibration evidence. Editable."""
    raise NotImplementedError
# END EDIT


@lru_cache(maxsize=4)
def _basis(N, Fs):

    cur_device = torch.device("cpu")

    def harmonics(k, N):
        two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
        hanning = torch.from_numpy(np.hanning(N)).type(torch.FloatTensor).view(1, -1)

        k = k.type(torch.FloatTensor).to(cur_device)
        two_pi_n_over_N = two_pi_n_over_N.to(cur_device)
        hanning = hanning.to(cur_device)

        phase = k.view(1, -1, 1) * two_pi_n_over_N.view(1, 1, -1)
        return hanning * torch.sin(phase[0]), hanning * torch.cos(phase[0])

    bpm_range = torch.arange(40, 180, dtype=torch.float)
    unit_per_hz = Fs / N
    feasible_bpm = bpm_range / 60.0
    k = feasible_bpm / unit_per_hz


    return harmonics(k, N)


def cal_psd_hr(output, Fs=30, return_type='psd'):
    """Batched CPU evaluation, last dimension is time."""
    sine, cosine = _basis(output.size(-1), Fs)
    output = output.float()
    complex_absolute = (output @ sine.T) ** 2 + (output @ cosine.T) ** 2
    complex_absolute = complex_absolute.clamp_min(1e-12)
    complex_absolute = complex_absolute / complex_absolute.sum(-1, keepdim=True)
    if return_type == 'psd':
        return complex_absolute
    elif return_type == 'hr':
        return complex_absolute.argmax(-1).float() + 40


def single_psd_hr(output, Fs, return_type):

    cur_device = output.device

    def compute_complex_absolute_given_k(output, k, N):
        two_pi_n_over_N = 2 * math.pi * torch.arange(0, N, dtype=torch.float) / N
        hanning = torch.from_numpy(np.hanning(N)).type(torch.FloatTensor).view(1, -1)

        k = k.type(torch.FloatTensor).to(cur_device)
        two_pi_n_over_N = two_pi_n_over_N.to(cur_device)
        hanning = hanning.to(cur_device)

        output = output.view(1, -1) * hanning
        output = output.view(1, 1, -1).type(torch.FloatTensor)
        k = k.view(1, -1, 1)
        two_pi_n_over_N = two_pi_n_over_N.view(1, 1, -1)
        complex_absolute = torch.sum(output * torch.sin(k * two_pi_n_over_N), dim=-1) ** 2 \
                           + torch.sum(output * torch.cos(k * two_pi_n_over_N), dim=-1) ** 2
        return complex_absolute

    output = output.view(1, -1)

    N = output.size()[1]
    bpm_range = torch.arange(40, 180, dtype=torch.float)
    unit_per_hz = Fs / N
    feasible_bpm = bpm_range / 60.0
    k = feasible_bpm / unit_per_hz


    complex_absolute = compute_complex_absolute_given_k(output, k, N)
    complex_absolute = complex_absolute.clamp_min(1e-12)
    complex_absolute = (1.0 / complex_absolute.sum().clamp_min(1e-12)) * complex_absolute
    complex_absolute = complex_absolute.view(-1)
    whole_max_val, whole_max_idx = complex_absolute.max(0)
    whole_max_idx = whole_max_idx.type(torch.float)

    if return_type == 'psd':
        return complex_absolute
    elif return_type == 'hr':
        return whole_max_idx + 40

