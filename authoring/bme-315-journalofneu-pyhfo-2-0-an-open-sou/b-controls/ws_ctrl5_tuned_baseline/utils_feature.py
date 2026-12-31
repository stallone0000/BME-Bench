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
    from scipy.special import expit
    dip = np.asarray(features["dip"], dtype=np.float64)
    far = np.asarray(features["far"], dtype=np.float64)
    spec = np.asarray(features["spec"], dtype=np.float64)
    skew = np.asarray(features["skew"], dtype=np.float64)
    imp = np.asarray(features["imp"], dtype=np.float64)
    amp = np.asarray(features["amp"], dtype=np.float64)
    spk_z = np.asarray(features["spk_z"], dtype=np.float64)
    spk_dip = np.asarray(features["spk_dip"], dtype=np.float64)
    l = np.asarray(features["l"], dtype=np.float64)
    r = np.asarray(features["r"], dtype=np.float64)
    v = np.asarray(features["v"], dtype=np.float64)

    ev = (
        10.0 * (dip - 0.14)
        - 7.0 * np.maximum(far - 0.15, 0.0)
        + 6.0 * (spec - 0.55)
        - 6.0 * np.maximum(skew - 0.16, 0.0)
        - 0.14 * np.maximum(imp - 36.0, 0.0)
        - 0.6 * np.maximum(6.0 - amp, 0.0)
    )
    p = expit(ev)
    q = expit(0.75 * (spk_z - 5.2) + 3.0 * (spk_dip - 0.25))
    out = np.zeros((len(dip), 516), dtype=np.float64)
    out[:, 0] = p
    out[:, 1] = q
    out[:, 2] = np.clip(np.rint(l), 0.0, 492.0)
    out[:, 3] = np.clip(np.rint(r), out[:, 2] + 20.0, np.minimum(512.0, out[:, 2] + 300.0))
    out[:, 4:] = np.clip(v, -250.0, 250.0)
    return out
