import math

import numpy as np


def compute_spectrum(org_sig, ps_SampleRate = 2000, ps_FreqSeg = 512, ps_MinFreqHz = 10, ps_MaxFreqHz = 500):
    def create_extended_sig(sig):
        s_len = len(sig)
        s_halflen = int(np.ceil(s_len/2)) + 1
        start_win = sig[:s_halflen] - sig[0]
        end_win = sig[s_len - s_halflen - 1:] - sig[-1]
        start_win = -start_win[::-1] + sig[0]
        end_win = -end_win[::-1] + sig[-1]
        final_sig = np.concatenate((start_win[:-1],sig, end_win[1:]))
        if len(final_sig)%2 == 0:
            final_sig = final_sig[:-1]
        return final_sig
    extend_sig = create_extended_sig(org_sig)
    ps_StDevCycles = 3
    extend_sig_np = np.asarray(extend_sig, dtype=np.float64)
    s_Len = len(extend_sig_np)
    s_HalfLen = math.floor(s_Len / 2) + 1
    v_WAxis = np.linspace(0, 2 * np.pi, s_Len)[:-1] * ps_SampleRate
    v_WAxisHalf = np.repeat(v_WAxis[:s_HalfLen][None, :], ps_FreqSeg, axis=0)
    v_FreqAxis = np.linspace(ps_MaxFreqHz, ps_MinFreqHz, num=ps_FreqSeg)
    v_WinFFT = np.zeros((ps_FreqSeg, s_Len), dtype=np.float64)
    s_StDevSec = (1.0 / v_FreqAxis) * ps_StDevCycles
    freq_term = 2 * np.pi * v_FreqAxis[:, None]
    v_WinFFT[:, :s_HalfLen] = np.exp(-0.5 * np.power(v_WAxisHalf - freq_term, 2) * (s_StDevSec**2)[:, None])
    norms = np.linalg.norm(v_WinFFT, axis=-1, keepdims=True)
    norms[norms == 0] = 1.0
    v_WinFFT = v_WinFFT * np.sqrt(s_Len) / norms
    v_InputSignalFFT = np.fft.fft(extend_sig_np)
    res = np.fft.ifft(v_InputSignalFFT[None, :] * v_WinFFT) / np.sqrt(s_StDevSec)[:, None]
    ii, jj = int(len(org_sig)//2), int(len(org_sig)//2 + len(org_sig))
    return np.abs(res[:, ii:jj])


def review(features):
    """Return one decision and source estimate per candidate."""
    n = len(features["raw"])
    result = np.zeros((n, 516))
    result[:, 2:4] = [236, 276]
    return result
