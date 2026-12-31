"""Private, synthetic paired processing audit at the cached feature boundary."""

import numpy as np
from scipy.optimize import brentq

# panel version share, history & validation route logits, severity loading,
# dropout, coordinate loss, QC/patient faults, burst, noise, distortion, hazard slope
REGIMES = {
    "migration": (
        0.48,
        -1.3,
        1.6,
        0.5,
        0.20,
        0.09,
        0.045,
        0.045,
        0.04,
        0.10,
        0.50,
        0.94,
    ),
    "referral": (0.35, 1.1, -1.4, 1.5, 0.32, 0.11, 0.04, 0.04, 0.02, 0.095, 0.56, 0.96),
    "archive": (0.59, -0.6, 0.8, 0.9, 0.16, 0.08, 0.10, 0.025, 0.02, 0.10, 0.52, 0.83),
    "bursts": (0.47, 0.7, -0.9, 0.6, 0.19, 0.07, 0.02, 0.077, 0.21, 0.092, 0.49, 0.97),
    "coverage": (0.55, -1.0, 0.5, 1.1, 0.38, 0.19, 0.05, 0.05, 0.04, 0.10, 0.48, 0.88),
    "rebuild": (0.41, 1.3, -0.8, 0.8, 0.22, 0.12, 0.06, 0.05, 0.05, 0.135, 0.68, 1.18),
}
AXES = ("preserve", "repair", "order", "survival", "withdrawal")
POOLED = np.array([0.0706, 0.101, 0.1525, 0.0122, 0.0243])
LIMIT = np.array([0.0820, 0.122, 0.167, 0.01730, 0.0358])


def draw(name, seed, net):
    q, old, new, conf, absent, loss, qc, gross, burst, noise, mix, slope = REGIMES[name]
    rng = np.random.default_rng(seed)
    n = 3072
    normal = rng.standard_normal

    def binary(logit):
        return rng.random(logit.shape) < 1 / (1 + np.exp(-logit))

    f = normal((n, 9))
    for group, shift in [(slice(512, 1536), 0.35), (slice(1536, None), -0.32)]:
        rotation = np.eye(9) + normal((9, 9)) * 0.075
        f[group] = f[group] @ rotation
        f[group, 0] += shift
    version = binary(np.repeat([0.0, old, new], [512, 1024, 1536]) + conf * f[:, 0])
    version[:512] = rng.random(512) < q
    # Shared technical variation and stream-specific responses to export version.
    technical = normal((n, 2))
    technical[512:] *= np.where(version[512:, None], 1.32, 0.85)
    central, local = np.empty((2, n, 3, 16))
    fault = np.zeros_like(central, bool)
    for m in range(3):
        L = normal((5, 16))
        L[0] = 0.35 + 0.75 * np.abs(L[0])
        L /= np.linalg.norm(L, axis=0)
        z = f[:, [0, 1, 2, 3 + 2 * m, 4 + 2 * m]] @ L + 0.055 * normal((n, 16))
        central[:, m] = z
        base = 0.65 * normal(16)
        diff = 0.46 * normal(16)
        u = normal((2, 16)) * 0.24
        y = local[:, m]
        for k in range(2):
            group = version == k
            transform = np.eye(16) + mix * normal((16, 16)) / 4.0
            y[group] = z[group] @ transform + base + (2 * k - 1) * diff
        y += technical @ u + noise * (0.83 + 0.17 * m) * normal((n, 16))
        p = np.repeat([qc, gross * 0.83, gross * 1.17], [512, 1024, 1536])
        bad = rng.random((n, 16)) < p[:, None] * (0.8 + 0.2 * m)
        for row in np.flatnonzero(rng.random(n - 512) < burst) + 512:
            bad[row, rng.choice(16, 3, replace=False)] = True
        y[bad] += rng.choice([-1.0, 1.0], bad.sum()) * rng.uniform(1.2, 4.9, bad.sum())
        fault[:, m] = bad
        # Referral and severity affect support even within a processing version.
        miss = binary(
            np.log(loss / (1 - loss)) + 0.25 * f[:, 0, None] + 0.25 * normal((n, 16))
        )
        for row in np.flatnonzero(miss.sum(1) > 9):
            miss[row, rng.choice(16, 7, replace=False)] = False
        if m:
            miss[
                binary(
                    np.log(absent / (1 - absent))
                    + 0.75 * f[:, 0]
                    + 0.6 * (version - 0.5)
                    + 0.35 * (m - 1)
                )
            ] = True
        miss[:512] = False
        central[:, m][miss] = local[:, m][miss] = np.nan
    score = net.scores(central[512:1536])
    death = (rng.exponential(size=1024) / (0.012 * np.exp(slope * score))) ** (1 / 1.12)
    censor = np.minimum(72.0, rng.exponential(65.0, 1024))
    labels = np.column_stack((death <= censor, np.ceil(np.minimum(death, censor))))
    assert np.any((labels[:, 0] == 1) & (labels[:, 1] <= 12))
    return (
        central[:512],
        local[:512],
        local[512:],
        central[512:],
        fault[512:],
        labels,
        score,
    )


def reference(score, labels):
    event, month = labels.T
    t = month.astype(int)
    deaths = np.bincount(t, event, minlength=73)

    def risk(w):
        return np.bincount(t, w, minlength=73)[::-1].cumsum()[::-1]

    def derivative(b):
        w = np.exp(b * score)
        return deaths @ (risk(score * w) / np.maximum(risk(w), 1e-100)) - event @ score

    b = (
        0.25
        if derivative(0.25) >= 0
        else 2.0
        if derivative(2.0) <= 0
        else brentq(derivative, 0.25, 2.0)
    )
    H = np.cumsum(deaths / np.maximum(risk(np.exp(b * score)), 1e-100))
    return b, H[[12, 36, 60]]


def metrics(net, z, y, fault, labels, r, s, b, h):
    B, H = reference(r, labels)
    error = abs(z - y)
    ordinary = np.nanmean(error[~fault])
    repair = np.nanmean(error[fault])
    event, t = labels.T
    pair = (event[:, None] > 0) & (t[:, None] < t)

    def sign(a):
        return np.sign(a[:, None] - a)[pair]

    order = np.mean(((sign(s) - sign(r)) / 2) ** 2)
    z, y = z[1024:], y[1024:]
    have = np.isfinite(z).any(2)

    def replay(x):
        inputs = [x]
        for m in range(3):
            dropped = x.copy()
            dropped[:, m] = np.nan
            inputs.append(dropped)
        return net.scores(np.concatenate(inputs)).reshape(4, -1)

    R, S = replay(z), replay(y)
    delta = np.exp(-h * np.exp(b * S[0, :, None])) - np.exp(
        -H * np.exp(B * R[0, :, None])
    )
    survival = np.mean(abs(delta) + np.maximum(delta * [1, 0, -1], 0))
    change = abs(b * (S[0] - S[1:]) - B * (R[0] - R[1:]))
    withdrawal = np.mean(
        [v[have[:, m] & (have.sum(1) > 1)].mean() for m, v in enumerate(change)]
    )
    return np.array([ordinary, repair, order, survival, withdrawal])
