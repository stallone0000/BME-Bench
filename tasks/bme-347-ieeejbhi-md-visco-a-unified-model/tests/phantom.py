"""Beat-locked pulse, pressure and lead phantoms. No external data."""

import numpy as np

# motion probability, tilt, white noise, gap rate, gain volatility, lability,
# tone, inotropy, reflection shift and heart period offset
REGIMES = [
    (0.40, 0.20, 0.015, 0.12, 0.18, 0.13, 0.00, 0.10, 0.00, 0.00),
    (0.27, 0.45, 0.011, 0.15, 0.28, 0.18, 0.55, 0.25, -0.02, -0.04),
    (0.33, 0.22, 0.023, 0.15, 0.32, 0.14, -0.55, -0.45, 0.01, 0.02),
    (0.54, 0.25, 0.013, 0.20, 0.20, 0.17, 0.35, -0.40, 0.04, 0.08),
    (0.24, 0.30, 0.019, 0.31, 0.20, 0.12, -0.38, 0.45, -0.01, -0.08),
    (0.44, 0.35, 0.016, 0.11, 0.24, 0.25, 0.00, 0.05, 0.03, 0.00),
    (0.22, 0.48, 0.014, 0.23, 0.15, 0.13, 0.58, 0.52, -0.02, 0.03),
    (0.47, 0.24, 0.017, 0.16, 0.26, 0.16, -0.60, 0.08, 0.04, -0.05),
    (0.39, 0.33, 0.014, 0.20, 0.21, 0.21, 0.00, -0.55, -0.03, 0.06),
    (0.29, 0.26, 0.021, 0.18, 0.18, 0.19, 0.30, 0.50, 0.00, 0.09),
    (0.42, 0.29, 0.016, 0.17, 0.33, 0.15, -0.35, -0.13, -0.03, -0.07),
    (0.48, 0.35, 0.014, 0.14, 0.22, 0.20, 0.54, -0.25, 0.03, -0.06),
]


def unit(x):
    return (x - x.min(1, keepdims=True)) / np.ptp(x, axis=1, keepdims=True)


def episode(seed, regime, patient):
    rng = np.random.default_rng([seed, regime, patient])
    rand, un, gauss = rng.random, rng.uniform, rng.standard_normal
    motion, tilt, noise, gap, gain, lab, tone, drive, echo, rate = REGIMES[regime]
    m, n = 160, 80
    # Latent vascular tone, ventricular drive and heart period.
    z = np.empty((n, 3))
    z[0] = gauss(3) * 0.28
    for i in range(1, n):
        z[i] = z[i - 1] * 0.94 + lab * gauss(3)
    z[25:52, :2] += un(-0.83, 0.83, 2)
    z[:, 2] += 0.35 * np.sin(np.arange(n) * un(0.25, 0.65))
    z += [tone, drive, rate / 0.12]
    z = np.vstack([un(-1.2, 1.2, (m, 3)), np.clip(z, -1.14, 1.14)])
    a, b, h = z.T[:, :, None]
    rr = 0.96 + 0.12 * h
    db = un(66, 84) + un(10, 15) * a + un(-3, 3) * b - 3 * h
    sb = db + un(41, 55) + un(12, 17) * b + 4 * a + 2 * a * b
    t = (np.arange(96) - 36) * 0.008

    def bell(t, w):
        return np.exp(-0.5 * (t / w) ** 2)

    def pulse(t, w, k):
        v = np.maximum(t / w, 0)
        return v**k * np.exp(k * (1 - v))

    # Delayed peripheral volume wave with reflected component and late shoulder.
    width = un(0.132, 0.16) - un(0.016, 0.027) * a - un(0.009, 0.017) * b + 0.009 * h
    lag = un(0.27, 0.315) + echo - 0.028 * a + 0.021 * b + 0.014 * h
    reflect = un(0.28, 0.46) + 0.085 * a - 0.095 * b

    def optical(x):
        return (
            pulse(x, width, 3.7)
            + reflect * bell(x - lag, 0.059 + 0.006 * b)
            + (0.21 + 0.09 * a + 0.054 * b) * bell(x - 0.398 - 0.025 * h, 0.084)
        )

    ppg = unit(optical(t) + optical(t + rr))
    # Proximal pressure leads peripheral pulse. Dicrotic notch and runoff.
    lead = un(0.068, 0.095) - 0.014 * a - 0.009 * b

    def arterial(x):
        notch = 0.292 + 0.021 * h - 0.023 * b + 0.006 * a
        return (
            pulse(x, 0.091 - 0.012 * b - 0.006 * a, 2.6)
            + (0.43 + 0.12 * a - 0.025 * b) * pulse(x, 0.243 - 0.031 * a, 3)
            - 0.117 * bell(x - notch, 0.014)
            + 0.096 * bell(x - notch - 0.038, 0.032)
            + (0.35 + 0.04 * b) * pulse(x, 0.32, 1.6)
        )

    shape = unit(arterial(t + lead) + arterial(t + lead + rr))
    pressure = db + (sb - db) * shape
    # Electrical vector with rate-dependent repolarization, variable PAT.
    r = t + un(0.176, 0.209) - un(0.012, 0.020) * a - un(0.012, 0.021) * b + 0.008 * h
    ecg = unit(
        bell(r, 0.013 + 0.001 * b)
        - 0.16 * bell(r + 0.026, 0.009)
        - 0.29 * bell(r - 0.031, 0.012)
        + (0.26 + 0.04 * b) * bell(r - 0.30 - 0.030 * h, 0.056)
        + 0.11 * bell(r + 0.147, 0.026)
    )
    cal = ppg[:m] + 0.0015 * gauss((m, 96))
    bank = np.stack([ecg[:m], pressure[:m]], axis=1)
    # Sensor coupling drifts on a different clock from cardiovascular changes.
    clock = np.arange(n)[:, None]
    slow = np.sin(clock * un(0.13, 0.42) + un(0, 6))
    scale = (1 + gain * slow) * un(0.85, 1.15, (n, 1))
    y = ppg[m:] * scale + un(-0.4, 0.4, (n, 1))
    y += (tilt * (slow + 0.4 * gauss((n, 1)))) * t
    y += noise * gauss(y.shape) + 0.008 * np.sin(un(25, 70) * t + un(0, 6, (n, 1)))
    for i in range(n):
        if rand() < motion:
            y[i] += un(-0.56, 0.56) * bell(t - un(-0.12, 0.39), un(0.009, 0.077))
        if rand() < gap:
            j = rng.integers(7, 76)
            y[i, j : j + rng.integers(7, 32)] = np.nan
    for j in rng.integers(4, n - 4, 2):
        y[j : j + 2] = np.nan
    return (
        dict(observed=y, bank=bank, cal=cal, rr=rr[m:, 0], cal_rr=rr[:m, 0]),
        (ecg[m:], pressure[m:]),
    )
