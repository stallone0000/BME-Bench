"""Strong competent baseline Stage 1: AR(1)-whitened dual-path echo IRLS solver."""
import numpy as np
from phantom import SIGN, pulse


def _whiten(v, ar):
    w = v.copy()
    w[..., 1:] -= ar * v[..., :-1]
    w[..., 0] *= np.sqrt(max(1.0 - ar * ar, 1e-6))
    return w


def _pulse_deriv(t, wave):
    if wave == 0:
        terms = [(1.0, 0.0, 4.6), (-0.23, -10.0, 3.2), (-0.36, 12.0, 4.7)]
    else:
        terms = [(0.31, 0.0, 21.0), (0.055, -24.0, 14.0)]
    y = np.zeros_like(t, dtype=np.float64)
    dy = np.zeros_like(t, dtype=np.float64)
    for amp, mu, sig in terms:
        z = (t - mu) / sig
        g = amp * np.exp(-0.5 * z * z)
        y += g
        dy += g * z / sig
    return y, dy


def measure(trace, calibration):
    B = trace.shape[0]
    ar = float(calibration["ar"])
    sigma = float(calibration["sigma"])
    mv = np.asarray(calibration["mv"], dtype=np.float64)
    echo = np.asarray(calibration["echo"], dtype=np.float64)
    tap = np.asarray(calibration["tap"], dtype=np.int64)
    tp = float(calibration["tp"])

    gain = np.broadcast_to(SIGN * mv, (B, 12)).reshape(-1)
    present = np.isfinite(trace).any(axis=-1).ravel()
    out = np.zeros((B * 12, 4), dtype=np.float64)
    unc = np.full((B * 12, 4), 1e4, dtype=np.float64)
    if not present.any():
        return out.reshape(B, 12, 4), unc.reshape(B, 12, 4)

    y_raw = trace.reshape(-1, 600)[present] / gain[present, None]
    sd = (sigma * np.sqrt(max(1.0 - ar * ar, 1e-6)) / np.abs(gain[present]))[:, None]
    valid = np.isfinite(y_raw)
    valid[:, 1:] &= valid[:, :-1].copy()
    lead = np.flatnonzero(present) % 12
    t = np.arange(600, dtype=np.int64)
    tau = tap[lead, None]
    rat = echo[lead, None]

    pwave = 0.11 * np.exp(-0.5 * ((t - 512.0) / 12.0) ** 2)
    p_echo = (pwave + rat * pwave[(t - tau) % 600]) / (1.0 + rat)
    y = _whiten(np.nan_to_num(y_raw) - p_echo, ar)

    h = np.linspace(-1.0, 1.0, 600)
    Bmat = _whiten(np.stack([np.ones(600), h, np.cos(np.pi * h), np.sin(np.pi * h)]), ar)
    BB_inv = np.linalg.inv(Bmat @ Bmat.T)

    clocks = [(t + 300) % 600 - 300.0, t - tp]
    a = np.zeros((len(y), 8), dtype=np.float64)
    for k, span in enumerate((22, 50)):
        grid = np.arange(-span, span + 1, k + 1, dtype=np.float64)
        direct = pulse(clocks[k][None, :] - grid[:, None], k)
        w_all = _whiten(
            (direct + echo[:, None, None] * direct[:, (t - tap[:, None]) % 600].transpose(1, 0, 2))
            / (1.0 + echo[:, None, None]),
            ar,
        )
        w_all -= (w_all @ Bmat.T) @ (BB_inv @ Bmat)
        y_clip = np.clip(y, -(0.9 - 0.5 * ar), 0.9 - 0.5 * ar)
        num = np.empty((len(y), len(grid)))
        den = np.empty_like(num)
        for ch in range(12):
            rows = lead == ch
            if rows.any():
                num[rows] = (valid[rows] * y_clip[rows]) @ w_all[ch].T
                den[rows] = valid[rows].astype(float) @ (w_all[ch] ** 2).T
        score = num / np.sqrt(den + 1e-8) - 0.25 * sd * (grid / (8.0 + 8.0 * k)) ** 2
        best = score.argmax(axis=-1)
        idx = np.arange(len(y))
        a[:, k] = grid[best]
        a[:, 2 + k] = np.log(np.clip(num[idx, best] / (den[idx, best] + 1e-7), 0.45, 1.8))

    J = np.empty((len(y), 8, 600), dtype=np.float64)
    J[:, 4:] = Bmat
    prior = np.array([14.0, 32.0, 0.7, 0.8, 0.25, 0.18, 0.14, 0.14]) ** -2
    for it in range(5):
        for k, clock in enumerate(clocks):
            reg_mask = np.abs(clock - 12.0) < (68 + 104 * k)
            w, dw = _pulse_deriv(clock[reg_mask] - a[:, k : k + 1], k)
            we, dwe = _pulse_deriv(clock[(t[reg_mask] - tau) % 600] - a[:, k : k + 1], k)
            ampl = np.exp(a[:, k + 2 : k + 3]) / (1.0 + rat)
            J[:, k] = 0.0
            J[:, k + 2] = 0.0
            J[:, k, reg_mask] = ampl * (dw + rat * dwe)
            J[:, k + 2, reg_mask] = ampl * (w + rat * we)
        J[:, :4] = _whiten(J[:, :4], ar)
        res = y - J[:, 2] - J[:, 3] - a[:, 4:] @ Bmat
        wt = valid / np.maximum(1.0, (res / (sd * (4.0 if it == 0 else 2.8))) ** 2)
        Jw = J * wt[:, None, :]
        lhs = Jw @ J.swapaxes(1, 2) + np.eye(8) * prior * (sd[:, None] ** 2)
        rhs = (Jw @ res[..., None])[..., 0] - (sd ** 2) * a * prior
        a += np.linalg.solve(lhs, rhs[..., None])[..., 0]
        a[:, 2:4] = np.clip(a[:, 2:4], -1.5, 1.5)

    diag_inv = np.linalg.inv(lhs).diagonal(axis1=1, axis2=2)[:, :4]
    out[present] = a[:, :4]
    unc[present] = np.maximum(np.sqrt(np.maximum(diag_inv, 1e-12)) * sd, 1e-4)
    return out.reshape(B, 12, 4), unc.reshape(B, 12, 4)
