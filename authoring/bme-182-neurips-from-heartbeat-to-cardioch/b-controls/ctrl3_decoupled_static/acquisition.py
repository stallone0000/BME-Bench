"""Decoupled static control Stage 1: basic per-lead echo-aware matched filter."""
import numpy as np
from phantom import SIGN, pulse


def measure(trace, calibration):
    B = trace.shape[0]
    out = np.zeros((B, 12, 4), dtype=np.float64)
    unc = np.full((B, 12, 4), 25.0, dtype=np.float64)
    t = np.arange(600, dtype=np.float64)
    tp = float(calibration["tp"])
    mv = np.asarray(calibration["mv"], dtype=np.float64)
    echo = np.asarray(calibration["echo"], dtype=np.float64)
    tap = np.asarray(calibration["tap"], dtype=np.int64)
    sigma = float(calibration["sigma"])
    pwave = 0.11 * np.exp(-0.5 * ((t - 512.0) / 12.0) ** 2)
    q_clock = (t + 300.0) % 600.0 - 300.0
    t_clock = t - tp
    q_grid = np.arange(-20, 21, 1, dtype=np.float64)
    t_grid = np.arange(-44, 45, 2, dtype=np.float64)
    q_tpl = pulse(q_clock[None, :] - q_grid[:, None], 0)
    t_tpl = pulse(t_clock[None, :] - t_grid[:, None], 1)

    for l in range(12):
        g = SIGN[l] * mv[l]
        e_l, k_l = echo[l], int(tap[l])
        pw = (pwave + e_l * np.roll(pwave, k_l)) / (1.0 + e_l)
        qt = (q_tpl + e_l * np.roll(q_tpl, k_l, axis=1)) / (1.0 + e_l)
        tt = (t_tpl + e_l * np.roll(t_tpl, k_l, axis=1)) / (1.0 + e_l)
        for b in range(B):
            y_raw = trace[b, l]
            valid = np.isfinite(y_raw)
            if valid.sum() < 40:
                continue
            y = np.where(valid, y_raw / g - pw, 0.0)
            y -= np.median(y[valid])
            yv = np.clip(y, -2.5, 2.5) * valid
            q_num = qt @ yv
            q_den = (qt * qt) @ valid + 1e-8
            iq = int(np.argmax(q_num / np.sqrt(q_den)))
            dq = q_grid[iq]
            gq = np.log(np.clip(q_num[iq] / q_den[iq], 0.3, 3.0))

            t_num = tt @ yv
            t_den = (tt * tt) @ valid + 1e-8
            it = int(np.argmax(t_num / np.sqrt(t_den)))
            dt = t_grid[it]
            gt = np.log(np.clip(t_num[it] / t_den[it], 0.3, 3.0))

            out[b, l] = [dq, dt, gq, gt]
            unc[b, l] = [
                max(0.3, 8.0 * sigma),
                max(1.2, 35.0 * sigma),
                max(0.05, 1.5 * sigma),
                max(0.06, 1.8 * sigma),
            ]
    return out, unc
