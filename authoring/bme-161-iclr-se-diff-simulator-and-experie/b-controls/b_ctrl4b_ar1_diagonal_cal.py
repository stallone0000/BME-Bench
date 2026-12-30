"""Control 4B: Ultra-strong competent baseline (AR(1) whitened + jitter + pole + step-masked + permutation + diagonal Kalman).

Implements every single acquisition-chain mechanism accurately (all 6 S_3 limb permutations,
WCT bias, causal IIR low-pass pole p estimation, high-pass hp, AR(1) whitening, constant/ramp/step
nuisance projection, burst cluster masking, per-beat trigger jitter), and carries diagonal marginal
variance across visits using the exact marginal process variance diag(load @ load.T) + sd^2,
omitting ONLY the off-diagonal spatial/posterior cross-covariances.
"""
import itertools
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import lfilter
from utils.plant import FS, M, render


def _mix(perm, bias):
    arms = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])[list(perm)]
    transform = arms[1:] - arms[0]
    out = M.copy()
    out[:6, :2] = M[:6, :2] @ transform
    out[6:, :2] = -bias @ transform
    return out


def _identify(data, prev):
    if prev is None:
        return [_mix(range(3), data["bias"])]
    src = render(prev, data["u"], data["phase"])[:, :2]
    lp = lfilter([1.0 - data["dial"]], [1.0, -data["dial"]], src)
    pred = np.diff(lfilter([1.0, -1.0], [1.0, -data["hp"]], lp))[..., 65:135]
    obs = np.nan_to_num(np.diff(data["y"][:, :6]))[..., 55:145]
    obs = np.clip(obs, -0.08, 0.08)
    windows = np.lib.stride_tricks.sliding_window_view(obs, 70, axis=-1)
    scores = []
    for perm in itertools.permutations(range(3)):
        trial = _mix(perm, data["bias"])
        signal = trial[:6, :2] @ pred
        valid = np.isfinite(data["y"][:, :6, 0])
        agree = (windows @ signal[:, :, :, None])[..., 0].sum(1)
        cost = 2.0 * agree.max(axis=1).sum() - (signal ** 2 * valid[..., None]).sum()
        scores.append((cost, trial))
    scores.sort(key=lambda pair: -pair[0])
    best = scores[0][0]
    return [m for score, m in scores[:2] if score >= best - 0.38 * abs(best)]


def _diag_prior(data):
    prev = data["previous"]
    if prev is None:
        scale = np.r_[
            np.tile([0.16, 0.17, 1.0, 0.7, 0.35], 8),
            np.tile([0.025, 0.026, 0.17, 0.095, 0.13], 8),
            np.full(10, 0.18),
            np.full(5, 0.085),
        ]
        return np.r_[np.zeros(90), np.ones(5)], np.diag(scale ** -2)
    c, d, w, a, b = prev
    v = data["width"]
    center = np.r_[
        (a * w ** 2 / 7.5).ravel(),
        (b * w ** 2 / 7.5).ravel(),
        (c - data["center"]) / v,
        d / v,
        w / v,
    ]
    # Diagonal marginal covariance propagation ONLY (drops off-diagonal load @ load.T and posterior cross-terms)
    var_prev = data["memory"][:95]
    var_proc = np.sum(data["load"] ** 2, axis=1) + data["sd"] ** 2
    var_tot = np.maximum(var_prev + var_proc, 1e-12)
    return center, np.diag(1.0 / var_tot)


def _templates(data, x, jitter):
    u = data["u"][:, None]
    v = data["width"]
    w = v * x[90:95]
    mu = data["center"] + v * (x[80:85] + u * x[85:90]) + jitter[:, None]
    delta = (data["phase"][:, :-1, None] - mu[:, None] + np.pi) % (2.0 * np.pi) - np.pi
    z = (delta / w) ** 2
    bell = 7.5 * np.exp(-0.5 * z) / (w ** 2)
    drv = -delta * bell
    g = np.concatenate([drv, (1.0 - z) * bell, drv * (z - 2.0) / w], axis=2)
    pulse = lfilter([1.0 / FS], [1.0, 1.0 / FS - 1.0], np.pad(g, ((0, 0), (1, 0), (0, 0))), axis=1)
    pole = x[-1]
    signal = lfilter([1.0 - pole], [1.0, -pole], pulse, axis=1)
    pole_grad = lfilter([-1.0, 1.0], [1.0, -pole], signal[:, :, :5], axis=1) / (1.0 - pole)
    features = np.concatenate([signal, pole_grad], axis=-1)
    return lfilter([1.0, -1.0 - data["rho"], data["rho"]], [1.0, -data["hp"]], features, axis=1)


def _nuisance(n, rho):
    t = np.arange(300)
    q = np.zeros((n, 300, 3))
    q[:, :, 0] = 1.0 - rho
    q[:, 0, 0] = np.sqrt(1.0 - rho * rho)
    q[:, 1:, 1] = (1.0 + (1.0 - rho) * (t[1:] - 1.0)) / 300.0
    return q


def _track_diag(data, matrix):
    v, u, rho = data["width"], data["u"], data["rho"]
    row, lead = np.where(np.isfinite(data["y"][..., 0]))
    mixrows = matrix[lead]
    mean, precision = _diag_prior(data)
    clock = np.linalg.qr(np.stack([np.ones(10), u], 1), mode="complete")[0][:, 2:]
    y = data["y"][row, lead].copy()
    dy = np.diff(y, prepend=y[:, :1])
    sigma = data["sigma"][row, lead, None] * np.sqrt(1.0 - rho ** 2)
    y[:, 1:] -= rho * y[:, :-1]
    y[:, 0] *= np.sqrt(1.0 - rho ** 2)
    nuisance_map = _nuisance(len(y), rho)
    null = np.r_[mean, np.zeros(8), data["dial"]]
    penalty = np.diag(np.r_[np.zeros(95), np.full(8, 1.0 / 0.05 ** 2), 1.0 / 0.08 ** 2])
    penalty[:95, :95] = precision
    x = null.copy()
    K = np.zeros((len(row), 16, 104))
    K[:, :5, :40] = (mixrows[:, None, :, None] * np.eye(5)[None, :, None]).reshape(-1, 5, 40)
    K[:, :5, 40:80] = K[:, :5, :40] * u[row, None, None]
    t = np.arange(300)
    robust = 1.0 / (1.0 + (dy / 0.112) ** 6)
    valid = np.ones_like(y, dtype=bool)
    for step in range(11 if data["epoch"] == 0 else 8):
        f = _templates(data, x, clock @ x[95:103])
        gains = K[:, :5, :80] @ x[:80]
        J = np.empty((len(row), 300, 16))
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
            nuisance_map[:, :, 2] = hit[:, None] * ((rel == 0) + (1.0 - rho) * (rel > 0))
            valid = ~(hit[:, None] & (rel >= -3) & (rel <= 14))
        W = robust * valid / (sigma ** 2)
        q = nuisance_map
        qt = q.transpose(0, 2, 1) * W[:, None]
        inv = np.linalg.inv(qt @ q + np.eye(3) * 1e-8)
        qj = qt @ J
        coeff = inv @ (qt @ res[..., None])
        residual = res - (q @ coeff)[..., 0]
        jt = J.transpose(0, 2, 1) * W[:, None]
        gram = jt @ J - qj.transpose(0, 2, 1) @ (inv @ qj)
        rhs = (jt @ residual[..., None]).reshape(-1)
        design = K.reshape(-1, 104)
        normal = design.T @ (gram @ K).reshape(-1, 104) + penalty
        normal = 0.5 * (normal + normal.T)
        update = np.linalg.solve(normal, design.T @ rhs + penalty @ (null - x))
        update[80:95] = np.clip(update[80:95], -0.16, 0.16)
        x += update
        x[90:95] = np.clip(x[90:95], 0.69, 1.36)
        x[-1] = np.clip(x[-1], max(0.22, data["dial"] - 0.115), min(0.72, data["dial"] + 0.115))
        deviation = np.abs(residual - (J @ (K @ update)[..., None])[..., 0]) / sigma
        if step < 3:
            robust = 1.0 / (1.0 + (deviation / 6.0) ** 2)
        else:
            cluster = maximum_filter1d(uniform_filter1d((deviation > 3.8) * 1.0, 7), 7) > 0.4
            robust = (~cluster) / (1.0 + (deviation / 5.0) ** 6)
    c, d, w = data["center"] + v * x[80:85], v * x[85:90], v * x[90:95]
    a, b = x[:80].reshape(2, 8, 5) * 7.5 / (w ** 2)
    diag_var = np.diag(np.linalg.inv(normal)[:95, :95]).copy()
    score = np.minimum((residual / sigma) ** 2, 25.0).sum() + (x - null) @ penalty @ (x - null)
    return score, (c, d, w, a, b, diag_var)


def fit(data):
    options = _identify(data, data["previous"])
    return min((_track_diag(data, m) for m in options), key=lambda pair: pair[0])[1]
