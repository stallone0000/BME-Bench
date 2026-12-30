"""Control 4: Strong competent classical baseline.

Implements EVERY acquisition & longitudinal component cleanly and bug-free:
- AR(1) whitening + per-trace offset/linear-drift/step nuisance projection + IRLS burst masking
- Exhaustive 6-way limb permutation (S_3) search
- Joint Gauss-Newton over r_95, per-beat jitter_8, chest strip (D, F), bias subtraction, and low-pass pole p
- Longitudinal Bayesian Kalman prior using previous r + 0.55^2 * load @ load.T + diag(sd^2)
- Propagates h across visits using nominal physiological parameters g=[1,1,1,1], tau=[5,3,12,7]
  (does NOT jointly identify subject-specific unknown g, tau or maintain joint 103x103 (r, log g, log tau) covariance).
"""
import itertools
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import lfilter
from utils.plant import FS, M

TAU_NOM = np.array([5.0, 3.0, 12.0, 7.0], dtype=np.float64)
TRI95 = np.tril_indices(95)


def mix(perm, bias):
    arms = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])[list(perm)]
    transform = arms[1:] - arms[0]
    out = M.copy()
    out[:6, :2] = M[:6, :2] @ transform
    out[6:, :2] = -bias @ transform
    return out


def propagate_nominal_h(h_init, duration, stress):
    h = h_init.copy()
    hs = np.empty((11, 4), dtype=np.float64)
    for i in range(11):
        a = np.exp(-duration[i] / TAU_NOM)
        h = a * h + (1.0 - a) * stress[i]
        hs[i] = h
    return hs


def load_prior(data):
    if data["previous"] is None:
        scale = np.r_[
            np.tile([0.16, 0.17, 1.0, 0.7, 0.35], 8),
            np.tile([0.025, 0.026, 0.17, 0.095, 0.13], 8),
            np.full(10, 0.18),
            np.full(5, 0.085),
        ]
        mean = np.r_[np.zeros(90), np.ones(5)]
        return mean, np.diag(scale ** -2), np.zeros(4, dtype=np.float64)
    buf = data["memory"]
    mean = buf[:95].copy()
    end = 95 + len(TRI95[0])
    cov = np.empty((95, 95), dtype=np.float64)
    cov[TRI95] = buf[95:end]
    cov.T[TRI95] = buf[95:end]
    h_prev = buf[end : end + 4].copy()
    load = 0.55 * data["load"]
    cov += load @ load.T + np.diag(data["sd"] ** 2)
    return mean, np.linalg.inv(cov), h_prev


def identify(data):
    if data["previous"] is None:
        return [mix(range(3), data["bias"])]
    mean, _, h_prev = load_prior(data)
    hs = propagate_nominal_h(h_prev, data["duration"], data["stress"])
    states = mean[None, :] + hs[:10] @ data["load"].T
    u = data["u"][:, None]
    w = data["width"] * states[:, 90:95]
    c = data["center"] + data["width"] * (states[:, 80:85] + u * states[:, 85:90])
    d = (data["phase"][:, :-1, None] - c[:, None] + np.pi) % (2.0 * np.pi) - np.pi
    peak = (states[:, :10] + u * states[:, 40:50]).reshape(10, 2, 5)
    force = -d * np.exp(-0.5 * (d / w[:, None]) ** 2) * 7.5 / (w[:, None] ** 2)
    src = lfilter([1.0 / FS], [1.0, 1.0 / FS - 1.0], np.pad(peak @ force.transpose(0, 2, 1), ((0, 0), (0, 0), (1, 0))))
    lp = lfilter([1.0 - data["dial"]], [1.0, -data["dial"]], src)
    pred = np.diff(lfilter([1.0, -1.0], [1.0, -data["hp"]], lp))[..., 65:135]
    obs = np.nan_to_num(np.diff(data["y"][:, :6]))[..., 55:145]
    obs = np.clip(obs, -0.08, 0.08)
    windows = np.lib.stride_tricks.sliding_window_view(obs, 70, axis=-1)
    scores = []
    valid = np.isfinite(data["y"][:, :6, 0])
    for perm in itertools.permutations(range(3)):
        trial = mix(perm, data["bias"])
        signal = trial[:6, :2] @ pred
        agree = (windows @ signal[:, :, :, None])[..., 0].sum(1)
        cost = 2.0 * agree.max(axis=1).sum() - (signal ** 2 * valid[..., None]).sum()
        scores.append((cost, trial))
    scores.sort(key=lambda pair: -pair[0])
    best = scores[0][0]
    return [m for sc, m in scores[:2] if sc >= best - 0.38 * abs(best)]


def pads(matrix, row, lead, belt, x):
    mixrows = matrix[lead].copy()
    chest = lead >= 6
    loc = lead[chest] - 6 + x[103] + x[104] * belt[row[chest]]
    offset = np.arange(6) - loc[:, None]
    weight = np.exp(-0.5 * (offset / 0.47) ** 2)
    weight /= weight.sum(1, keepdims=True)
    mixrows[chest, 2:] = weight
    slope = np.zeros_like(mixrows)
    slope[chest, 2:] = weight * (offset - (weight * offset).sum(1, keepdims=True)) / (0.47 ** 2)
    return mixrows, slope


def templates(data, states, jitter, pole):
    u = data["u"][:, None]
    v = data["width"]
    w = v * states[:, None, 90:95]
    mu = data["center"] + v * (states[:, 80:85] + u * states[:, 85:90]) + jitter[:, None]
    delta = (data["phase"][:, :-1, None] - mu[:, None] + np.pi) % (2.0 * np.pi) - np.pi
    z = (delta / w) ** 2
    bell = 7.5 * np.exp(-0.5 * z) / (w ** 2)
    drv = -delta * bell
    g = np.concatenate([drv, (1.0 - z) * bell, drv * (z - 2.0) / w], axis=2)
    pulse = lfilter([1.0 / FS], [1.0, 1.0 / FS - 1.0], np.pad(g, ((0, 0), (1, 0), (0, 0))), axis=1)
    signal = lfilter([1.0 - pole], [1.0, -pole], pulse, axis=1)
    pole_grad = lfilter([-1.0, 1.0], [1.0, -pole], signal[:, :, :5], axis=1) / (1.0 - pole)
    features = np.concatenate([signal, pole_grad], axis=-1)
    return lfilter([1.0, -1.0 - data["rho"], data["rho"]], [1.0, -data["hp"]], features, axis=1)


def nuisance_basis(n, rho):
    t = np.arange(300)
    q = np.zeros((n, 300, 3), dtype=np.float64)
    q[:, :, 0] = 1.0 - rho
    q[:, 0, 0] = np.sqrt(1.0 - rho * rho)
    q[:, 1:, 1] = (1.0 + (1.0 - rho) * (t[1:] - 1.0)) / 300.0
    return q


def _track(data, matrix):
    v, u, rho = data["width"], data["u"], data["rho"]
    row, lead = np.where(np.isfinite(data["y"][..., 0]))
    mean, precision, h_prev = load_prior(data)
    hs = propagate_nominal_h(h_prev, data["duration"], data["stress"])
    h_shift = hs @ data["load"].T  # (11, 95)

    clock = np.linalg.qr(np.stack([np.ones(10), u], 1), mode="complete")[0][:, 2:]
    y = data["y"][row, lead].copy()
    dy = np.diff(y, prepend=y[:, :1])
    sigma = data["sigma"][row, lead, None] * np.sqrt(1.0 - rho ** 2)
    y[:, 1:] -= rho * y[:, :-1]
    y[:, 0] *= np.sqrt(1.0 - rho ** 2)
    q_map = nuisance_basis(len(row), rho)

    # State vector x (106,): [r(95), jitter(8), D(1), F(1), p(1)]
    null = np.r_[mean, np.zeros(8), 0.0, 0.20, data["dial"]]
    slide_sd = 0.23 if data["epoch"] else 1e-6
    penalty = np.diag(np.r_[np.zeros(95), np.full(8, 1.0 / 0.05 ** 2), slide_sd ** -2, 0.08 ** -2, 0.08 ** -2])
    penalty[:95, :95] = precision
    x = null.copy()

    K = np.zeros((len(row), 16, len(x)), dtype=np.float64)
    t = np.arange(300)
    robust = 1.0 / (1.0 + (dy / 0.112) ** 6)
    valid = np.ones_like(y, dtype=bool)

    for step in range(12 if data["epoch"] == 0 else 9):
        states = x[:95][None, :] + h_shift[:10]
        f = templates(data, states, clock @ x[95:103], x[-1])
        mixrows, slope = pads(matrix, row, lead, data["belt"], x)
        K[:, :5, :40] = (mixrows[:, None, :, None] * np.eye(5)[None, :, None]).reshape(-1, 5, 40)
        K[:, :5, 40:80] = K[:, :5, :40] * u[row, None, None]
        amplitudes = (states[row, :40] + u[row, None] * states[row, 40:80]).reshape(-1, 8, 5)
        gains = (mixrows[:, None] @ amplitudes)[:, 0]
        K[:, :5, 103] = (slope[:, None] @ amplitudes)[:, 0]
        K[:, :5, 104] = K[:, :5, 103] * data["belt"][row, None]

        J = np.empty((len(row), 300, 16), dtype=np.float64)
        J[:, :, :15] = f[row, :, :15]
        J[:, :, 15] = (f[row, :, 15:] @ gains[..., None])[..., 0]
        K[:, 5:10, 80:85] = np.eye(5) * (gains * v)[:, :, None]
        K[:, 5:10, 85:90] = K[:, 5:10, 80:85] * u[row, None, None]
        K[:, 10:15, 90:95] = K[:, 5:10, 80:85]
        K[:, 5:10, 95:103] = gains[:, :, None] * clock[row, None, :]
        K[:, 15, -1] = 1.0

        res = y - (J[:, :, :5] @ gains[..., None])[..., 0]
        if step in (2, 4, 6):
            delta = res[:, 1:]
            centered = delta - delta.mean(axis=1, keepdims=True)
            extreme = np.abs(centered) > np.maximum(0.085, 9.0 * sigma)
            hit = extreme.any(1)
            onset = np.argmax(extreme, axis=1) + 1
            rel = t - onset[:, None]
            q_map[:, :, 2] = hit[:, None] * ((rel == 0) + (1.0 - rho) * (rel > 0))
            valid = ~(hit[:, None] & (rel >= -3) & (rel <= 14))

        W = robust * valid / (sigma ** 2)
        qt = q_map.transpose(0, 2, 1) * W[:, None]
        inv = np.linalg.inv(qt @ q_map + np.eye(3) * 1e-8)
        qj = qt @ J
        coeff = inv @ (qt @ res[..., None])
        residual = res - (q_map @ coeff)[..., 0]
        jt = J.transpose(0, 2, 1) * W[:, None]
        gram = jt @ J - qj.transpose(0, 2, 1) @ (inv @ qj)
        rhs = (jt @ residual[..., None]).reshape(-1)
        design = K.reshape(-1, len(x))
        normal = design.T @ (gram @ K).reshape(-1, len(x)) + penalty
        normal = 0.5 * (normal + normal.T)
        b = design.T @ rhs + penalty @ (null - x)
        if not data["epoch"] and step == 0:
            update = np.zeros_like(x)
            update[:80] = np.linalg.solve(normal[:80, :80], b[:80])
        else:
            damp = [250.0, 90.0, 25.0, 5.0, 1.0][min(step, 4)] if not data["epoch"] else 1.0
            update = np.linalg.solve(normal + (damp - 1.0) * penalty, b)
        update[80:95] = np.clip(update[80:95], -0.16, 0.16)
        x += update
        if not data["epoch"]:
            x[80:90] = np.clip(x[80:90], -0.28, 0.28)
            x[90:95] = np.clip(x[90:95], 0.89, 1.11)
        x[103:105] = np.clip(x[103:105], [-0.39, 0.09], [0.39, 0.32])
        x[90:95] = np.clip(x[90:95], 0.69, 1.36)
        x[-1] = np.clip(x[-1], max(0.22, data["dial"] - 0.115), min(0.72, data["dial"] + 0.115))
        deviation = np.abs(residual - (J @ (K @ update)[..., None])[..., 0]) / sigma
        if step < 4:
            robust = 1.0 / (1.0 + (deviation / 6.0) ** 2)
        else:
            cluster = maximum_filter1d(uniform_filter1d((deviation > 3.8) * 1.0, 7), 7) > 0.4
            robust = (~cluster) / (1.0 + (deviation / 5.0) ** 6)

    end = x[:95] + h_shift[-1]
    c = data["center"] + v * end[80:85]
    d = v * end[85:90]
    w = v * end[90:95]
    a, b_out = end[:80].reshape(2, 8, 5) * 7.5 / (w ** 2)
    cov = np.linalg.inv(normal)[:95, :95]
    memory = np.r_[x[:95], cov[TRI95], hs[-1]]
    score = np.minimum((residual / sigma) ** 2, 25.0).sum() + (x - null) @ penalty @ (x - null)
    return score, (c, d, w, a, b_out, memory)


def fit(data):
    options = identify(data)
    return min((_track(data, m) for m in options), key=lambda pair: pair[0])[1]
