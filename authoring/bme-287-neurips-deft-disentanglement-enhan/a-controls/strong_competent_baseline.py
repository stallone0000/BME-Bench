def prepare(eeg, maps, calibration):
    """Super-strong classical baseline: out-of-band artifact screening + 32-iter Huber-weighted
    alternating least squares with smooth non-periodic polynomial+sinusoidal gain drift +
    GLS 5-source unmixing + noise debiasing + calibration empirical-Bayes temporal posterior.
    Loses accuracy because alternating updates converge poorly under strong field overlap.
    """
    import numpy as np
    from itertools import permutations

    BANDS = [8, 9, 10, 11, 12, 18, 19, 20, 21, 22]
    REF = np.array([8.0] * 3 + [5.0] * 3)
    n, w, m, _ = eeg.shape
    a = maps.astype(float)[:, None]
    spec = np.fft.rfft(eeg, axis=-1) * (np.sqrt(2.0) / 200.0)
    band = spec[..., BANDS]
    y = np.stack([band.real, band.imag], axis=-1).reshape(n, w, m, 20).astype(float)
    hf = np.mean(np.abs(spec[..., 55:95]) ** 2, -1) * 10000.0
    floor = np.median(hf, (1, 2), keepdims=True)
    good = (hf > floor * 0.05) & (hf < floor * 3.8)
    variance = floor / 20000.0

    tau = np.linspace(-1.0, 1.0, w)
    B_t = np.stack([np.ones(w), tau, tau ** 2 - 1.0 / 3.0, np.sin(np.pi * tau)], axis=1)
    BtB_inv = np.linalg.pinv(B_t)

    g = np.ones((n, w, m), dtype=float)
    wt = good.astype(float)
    for _ in range(32):
        ga = g[..., None] * a
        wga = wt[..., None] * ga
        inv = np.linalg.solve(ga.swapaxes(-1, -2) @ wga + 1e-6 * np.eye(5), wga.swapaxes(-1, -2))
        s_hat = inv @ y
        pred = a @ s_hat
        num = np.sum(pred * y, axis=-1)
        den = np.sum(pred * pred, axis=-1)
        valid = good & (den > 1e-3) & (num > 0.0)
        g_raw = np.where(valid, np.clip(num / np.maximum(den, 1e-6), 0.25, 3.5), g)
        u_raw = np.log(g_raw)
        # Smooth over time via B_t projection
        coef = np.einsum("kw,nwm->nkm", BtB_inv, u_raw)
        u_sm = np.einsum("wk,nkm->nwm", B_t, coef)
        u_sm -= np.mean(u_sm, axis=2, keepdims=True)
        g = np.exp(np.clip(u_sm, -1.6, 1.6))
        res = y - g[..., None] * pred
        err = np.mean(res ** 2, axis=-1)
        wt = good / (1.0 + err / (8.0 * variance))

    ga = g[..., None] * a
    wga = wt[..., None] * ga
    inv = np.linalg.solve(ga.swapaxes(-1, -2) @ wga + 1e-6 * np.eye(5), wga.swapaxes(-1, -2))
    x = inv @ y
    power = np.sum(x[:, :, :3].reshape(n, w, 3, 2, 10) ** 2, -1)
    noise = 10.0 * variance * np.sum(inv[:, :, :3] ** 2, -1)
    power = power.transpose(0, 1, 3, 2).reshape(n, w, 6)
    noise = np.tile(noise, (1, 1, 2))
    z = 0.5 * np.log(np.maximum(power - noise, 0.25) / REF ** 2)
    var = np.clip(0.0004 + noise / (10.0 * np.maximum(power - noise, 0.5)), 0.0002, 0.6)

    ref = calibration[2].astype(float)
    ref = np.concatenate([ref[:, :, [*idx, *(j + 3 for j in idx)]] for idx in permutations(range(3))])
    examples = ref[:, 3:14].reshape(len(ref), -1)
    mu = examples.mean(0)
    cov = 1.10 * np.cov(examples.T) + 0.0007 * np.eye(66)
    rest = np.r_[:3, 14:16]
    r, rvar = z[:, rest], var[:, rest]
    s = np.median(r, 1)
    for _ in range(3):
        wr = 1.0 / (rvar + 0.16 * (r - s[:, None]) ** 2)
        s = (r * wr).sum(1) / wr.sum(1)
    vs = 1.0 / wr.sum(1)
    scale = np.exp(0.5 * s[:, None])
    obs = ((z[:, 3:14] - s[:, None]) / scale).reshape(len(s), -1)
    v = (var[:, 3:14] / scale ** 2).reshape(len(s), -1)
    eye = np.eye(66)
    col = np.tile(np.eye(6), (11, 1))
    offset = (col * (vs / scale[:, 0] ** 2)[:, None]) @ col.T
    for _ in range(2):
        system = cov + offset + eye * v[..., None]
        alpha = np.linalg.solve(system, (obs - mu)[..., None])
        content = mu + (cov @ alpha)[..., 0]
        v = v + 0.05 * (obs - content) ** 2
    style = s + vs / scale[:, 0] * (col.T @ alpha)[..., 0]
    clean = np.broadcast_to(style[:, None], z.shape).copy()
    clean[:, 3:14] += content.reshape(len(s), 11, 6) * np.exp(0.5 * style[:, None])
    clean[:, 1:] += 0.085 * np.diff(clean, axis=1)
    logp = np.log(np.clip(1.0 / (0.007 + var * 0.09), 65.0, 150.0))
    return np.clip(clean[:, None], -5.0, 5.0).astype(np.float32), np.clip(style, -2.0, 2.0).astype(np.float32), logp.astype(np.float32)
