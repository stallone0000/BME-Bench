cat > recovery.py <<'PY'
import numpy as np
from scipy.linalg import solveh_banded
from scipy.spatial.transform import Rotation
from scipy.special import expit

_I = np.eye(3)
_WEIGHTS = np.arange(13) - 6


def _skew(x):
    a, b, c = np.moveaxis(x, -1, 0)
    z = np.zeros_like(a)
    return np.stack((z, -c, b, c, z, -a, -b, a, z), -1).reshape(x.shape[:-1] + (3, 3))


def _rotation(x):
    return Rotation.from_rotvec(x.reshape(-1, 3)).as_matrix().reshape(x.shape[:-1] + (3, 3))


def _log(x):
    return Rotation.from_matrix(x.reshape(-1, 3, 3)).as_rotvec().reshape(x.shape[:-2] + (3,))


def _orthogonal(h):
    u, _, v = np.linalg.svd(h)
    u[..., :, -1] *= np.linalg.det(u @ v)[..., None]
    return u @ v


def _rigid_observations(local, data, present, noise, gains, rounds=4):
    """Fit independent rigid chains with a Gaussian inlier model."""
    gain = gains[:, None, None, None, :]
    target = data / gain
    variance = noise[..., None, None] ** 2
    weights = np.broadcast_to(present, data.shape[:-1]).astype(float).copy()
    for j in range(rounds + 1):
        n = weights.sum(-1).clip(1e-10)
        mean_local = (weights[..., None] * local).sum(-2) / n[..., None]
        mean_target = (weights[..., None] * target).sum(-2) / n[..., None]
        local_centered = local - mean_local[..., None, :]
        target_centered = target - mean_target[..., None, :]
        cross = (weights[..., None] * target_centered).swapaxes(-1, -2) @ local_centered
        rot = _orthogonal(cross)
        center = mean_target - (rot @ mean_local[..., None])[..., 0]
        pred_centered = local_centered @ rot.swapaxes(-1, -2)
        error = (target_centered - pred_centered) * gain
        if j != rounds:
            mahal = np.sum(error**2, -1) / variance
            broad = 2.8**2 / variance + 1
            odds = 3.8 + 1.5 * np.log(broad)
            weights = present * expit(odds - 0.5 * mahal * (1 - 1 / broad))
    return center, rot, weights, pred_centered, error


def _gain_blocks(h, rhs):
    """Find piecewise constant calibration by penalized least squares."""
    f = len(h)
    if f < 9:
        total = h.sum(0) + 20 * _I
        return np.broadcast_to(np.linalg.solve(total, rhs.sum(0)), (f, 3)).copy()
    hc = np.concatenate((np.zeros((1, 3, 3)), np.cumsum(h, axis=0)))
    rc = np.concatenate((np.zeros((1, 3)), np.cumsum(rhs, axis=0)))
    costs = np.full(f + 1, np.inf)
    costs[0] = -15
    last = np.zeros(f + 1, dtype=int)
    estimates = np.zeros((f + 1, 3))
    for end in range(4, f + 1):
        hs = hc[end] - hc[:end - 3] + 10 * _I
        rs = rc[end] - rc[:end - 3]
        fit = np.linalg.solve(hs, rs[..., None])[..., 0].clip(-0.18, 0.18)
        score = costs[:end - 3] + 15 - np.sum(fit * (2 * rs - (hs @ fit[..., None])[..., 0]), -1)
        start = np.argmin(score)
        costs[end], last[end], estimates[end] = score[start], start, fit[start]
    gain = np.empty((f, 3))
    end = f
    while end:
        start = last[end]
        gain[start:end] = estimates[end]
        end = start
    return gain


def _calibrate(local, data, present, noise):
    f = len(data)
    gains = np.ones((f, 3))
    for step in range(4):
        center, rot, weight, lever, error = _rigid_observations(
            local, data, present, noise, gains, rounds=4 if step == 0 else 2
        )
        if step == 3:
            break
        w = np.sqrt(weight) / noise[..., None, None]
        shape = (lever[..., None] * _I * w[..., None, None]).reshape(f, 2, 4, 39, 3)
        tilt = (-_skew(lever) * gains[:, None, None, None, :, None]
                * w[..., None, None]).reshape(f, 2, 4, 39, 3)
        e = (error * w[..., None]).reshape(f, 2, 4, 39, 1)
        jt = tilt.swapaxes(-1, -2)
        jtshape = jt @ shape
        adjusted = shape - tilt @ np.linalg.solve(jt @ tilt + 1e-6 * _I, jtshape)
        h = (adjusted.swapaxes(-1, -2) @ adjusted).sum(axis=(1, 2))
        rhs = (adjusted.swapaxes(-1, -2) @ e).sum(axis=(1, 2))[..., 0]
        rhs += (h @ (gains - 1)[..., None])[..., 0]
        gains = 1 + _gain_blocks(h, rhs)
    n = weight.sum(-1)
    wc = np.maximum(n - 0.7, 0) / noise[..., None] ** 2
    wr = weight / noise[..., None, None] ** 2
    scatter = np.einsum('...n,...ni,...nj->...ij', wr, lever, lever)
    inertia = np.trace(scatter, axis1=-2, axis2=-1)[..., None, None] * _I - scatter
    inertia *= np.mean(gains**2, axis=1)[:, None, None, None, None]
    return center, rot, wc, inertia, gains


class _Bundle:
    def __init__(self, ref, bank):
        self.local = ref - ref.mean(axis=1, keepdims=True)
        axis = _WEIGHTS @ self.local
        self.axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
        self.center = bank.mean(axis=-2)
        b = bank - self.center[..., None, :]
        orientation = _orthogonal(b.swapaxes(-1, -2) @ self.local)
        self.base = _orthogonal(orientation.mean(axis=0))
        angles = _log(orientation @ self.base.swapaxes(-1, -2))
        self.metric = 4.
        z = np.concatenate((self.center, self.metric * angles), axis=-1).reshape(len(b), -1)
        self.mean = z.mean(0)
        centered = z - self.mean
        _, _, basis = np.linalg.svd(centered, full_matrices=False)
        basis = basis[:3].T
        scale = np.maximum((centered @ basis).std(0), 0.05)
        self.linear = basis * scale
        q = centered @ basis / scale
        self.terms = np.triu_indices(3)
        features = q[:, self.terms[0]] * q[:, self.terms[1]]
        self.feature_mean = features.mean(0)
        features -= self.feature_mean
        residual = centered - q @ self.linear.T
        self.curvature = np.linalg.solve(features.T @ features + 12 * np.eye(6),
                                         features.T @ residual)
        self.scale = scale

    def shape(self, state, pitch):
        q, slide = state[:, :3], state[:, 3:]
        a, b = self.terms
        qc = q.clip(-3.5, 3.5)
        f = qc[:, a] * qc[:, b] - self.feature_mean
        z = (self.mean + q @ self.linear.T + f @ self.curvature).reshape(-1, 4, 6)
        d = (np.eye(3)[a] * qc[:, b, None] + np.eye(3)[b] * qc[:, a, None])
        d = (self.linear + (self.curvature.T @ d) * (abs(q) < 3.5)[:, None, :])
        d = d.reshape(-1, 4, 6, 3)
        angles = z[..., 3:] / self.metric
        rot = _rotation(angles) @ self.base
        axis = (rot @ self.axis[..., None])[..., 0]
        screw = axis * slide[..., None]
        center = z[..., :3] + screw
        center -= center.mean(axis=1, keepdims=True)
        rot = rot @ _rotation((pitch * slide)[..., None] * self.axis)

        # Left Jacobian of the rotation-vector parameterization.
        theta = np.linalg.norm(angles, axis=-1)[..., None, None]
        cross = _skew(angles)
        aa = 0.5 * np.sinc(theta / (2 * np.pi))**2
        bb = np.where(theta > 0.01, (theta - np.sin(theta)) / np.maximum(theta, 1e-12)**3,
                      1/6 - theta**2 / 120)
        angular = (_I + aa * cross + bb * (cross @ cross)) @ (d[..., 3:, :] / self.metric)
        linear = d[..., :3, :] - _skew(screw) @ angular
        linear = np.concatenate((linear, axis[..., None] * np.eye(4)[None, :, None, :]), axis=-1)
        linear -= linear.mean(axis=1, keepdims=True)
        angular = np.concatenate((angular, (axis * pitch[..., None])[..., None] *
                                   np.eye(4)[None, :, None, :]), axis=-1)
        return center, rot, linear, angular
PY
