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


def _offset_model(residual, axis, precision, spread):
    """Marginalize clean, axial-offset and general registration components."""
    var = 1 / precision.clip(1e-12) + spread**2
    along = (residual * axis).sum(-1)
    square = (residual**2).sum(-1)
    transverse = np.maximum(square - along**2, 0)
    axial_var = var + 0.45**2
    general_var = var + 2.2**2
    logits = np.stack((
        -0.5 * (square / var) - 1.5 * np.log(var),
        -2.75 - 0.5 * square / general_var - 1.5 * np.log(general_var),
        -3.0 - 0.5 * (transverse / var + (along - 2.75)**2 / axial_var)
        - np.log(var) - 0.5 * np.log(axial_var),
        -3.0 - 0.5 * (transverse / var + (along + 2.75)**2 / axial_var)
        - np.log(var) - 0.5 * np.log(axial_var),
    ), axis=-1)
    top = logits.max(-1)
    prob = np.exp(logits - top[..., None])
    mass = prob.sum(-1)
    p0, pg, pp, pn = np.moveaxis(prob / mass[..., None], -1, 0)
    base = (p0 + pp + pn) / var + pg / general_var
    anisotropy = (pp + pn) * (1 / axial_var - 1 / var)
    bias = 2.75 * (pp - pn) / axial_var
    return base, anisotropy, bias, -top - np.log(mass)


def _profile(mean, weight, rotation_weight, center, orient, linear, angular,
             pose, translation, fault_scale, iteration, axis):
    """Eliminate the record's six frame coordinates from its normal system."""
    n = len(pose)
    d = linear.shape[-1]
    pos = center @ pose[:, None].swapaxes(-1, -2)
    rc = mean - translation[:, None, None, :] - pos
    rr = _log(orient[0] @ (pose[:, None, None] @ orient[1]).swapaxes(-1, -2))
    common = (rc * weight[..., None]).sum(1) / weight.sum(1)[..., None].clip(1e-12)
    precision = weight.sum(1)
    frac = weight / precision[:, None].clip(1e-12)
    direction = (pose[:, None] @ axis[..., None])[..., 0]
    base, axial, bias, _ = _offset_model(common, direction, precision, fault_scale)

    jc_frame = np.concatenate((-_skew(pos), np.broadcast_to(_I, pos.shape[:-1] + (3, 3))), -1)
    jr_frame = np.concatenate((np.broadcast_to(_I, jc_frame.shape[:-1] + (3,)),
                               np.zeros_like(jc_frame[..., :3])), -1)
    state_jac = np.eye(2).reshape(1, 2, 1, 1, 2, 1)
    jc_state = (pose[:, None, None] @ linear)[..., None, :] * state_jac
    jr_state = (pose[:, None, None] @ angular)[..., None, :] * state_jac
    jc = np.concatenate((jc_frame, jc_state.reshape(n, 2, 4, 3, 2*d), rc[..., None]), -1)
    jr = np.concatenate((jr_frame, jr_state.reshape(n, 2, 4, 3, 2*d), rr[..., None]), -1)
    average = (frac[..., None, None] * jc).sum(1)
    difference = jc[:, 1] - jc[:, 0]
    total = 7 + 2 * d
    metric = base[..., None, None] * _I + (axial[..., None] * direction)[..., None] * direction[..., None, :]
    weighted = metric @ average
    weighted[..., -1] -= bias[..., None] * direction
    a = average.reshape(n, 12, total)
    wa = weighted.reshape(n, 12, total)
    b = (difference * np.sqrt(weight[:, 0] * frac[:, 1])[..., None, None]).reshape(n, 12, total)
    wjr = (rotation_weight @ jr).reshape(n, 24, total)
    jr = jr.reshape(n, 24, total)
    h = a.transpose(0, 2, 1) @ wa + b.transpose(0, 2, 1) @ b + jr.transpose(0, 2, 1) @ wjr
    hpp = h[:, :6, :6] + (0.001 if iteration else 0.01) * np.eye(6)
    back = np.linalg.solve(hpp, h[:, :6, 6:])
    cross = h[:, 6:, :6] @ back
    reduced = h[:, 6:, 6:] - cross
    return reduced, back


def _band_step(h, state, prior, goal, ar, process):
    """Solve the two-frame likelihood and second-order dynamical prior."""
    n, d = state.shape
    diag = np.zeros((n, d, d))
    diag[:-1] += h[:, :d, :d]
    diag[1:] += h[:, d:2*d, d:2*d]
    rhs = np.zeros_like(state)
    rhs[:-1] += h[:, :d, -1]
    rhs[1:] += h[:, d:2*d, -1]
    i = np.arange(d)
    diag[:, i, i] += prior
    rhs += prior * (goal - state)
    first = h[:, d:2*d, :d].copy()
    second = np.zeros((n-2, d))
    if n > 2:
        delta = state[2:, :3] + ar[0]*state[1:-1, :3] + ar[1]*state[:-2, :3]
        for j, coef in enumerate((ar[1], ar[0], 1)):
            diag[j:n-2+j, i[:3], i[:3]] += coef**2 * process
            rhs[j:n-2+j, :3] -= coef * process * delta
        first[:-1, i[:3], i[:3]] += ar[1]*ar[0]*process
        first[1:, i[:3], i[:3]] += ar[0]*process
        second[:, :3] = ar[1]*process
        if d >= 7:
            # Consecutive samples with the same selected state share amplitude.
            match = (goal[1:, 3:7] == goal[:-1, 3:7]) & (goal[1:, 3:7] != 0)
            smooth = np.where(match, 6., 0.)
            first[:, i[3:7], i[3:7]] -= smooth
            diag[1:, i[3:7], i[3:7]] += smooth
            diag[:-1, i[3:7], i[3:7]] += smooth
            diff = smooth * (state[1:, 3:7] - state[:-1, 3:7])
            rhs[1:, 3:7] -= diff
            rhs[:-1, 3:7] += diff
    band = np.zeros((2*d+1, n*d))
    for j in range(d):
        band[j, (np.arange(n)[:, None]*d + i[:d-j]).ravel()] = np.diagonal(
            diag, offset=-j, axis1=-2, axis2=-1).ravel()
    for j in range(-(d-1), d):
        start = max(0, -j)
        cols = np.arange(d) + start
        cols = cols[cols < min(d, d-j)]
        band[d+j, (np.arange(n-1)[:, None]*d + cols).ravel()] = np.diagonal(
            first, offset=-j, axis1=-2, axis2=-1).ravel()
    band[2*d, :len(second)*d] = second.ravel()
    return solveh_banded(band, rhs.ravel(), lower=True, check_finite=False).reshape(n, d)


def _initial_frame(bundle, mean, rot, wc):
    f = len(mean)
    cen, orientation, _, _ = bundle.shape(np.zeros((1, 7)), np.full((1, 4), 0.14))
    template = bundle.local @ orientation[0].swapaxes(-1, -2)
    obs = bundle.local @ rot.swapaxes(-1, -2)
    weights = wc.copy()
    pose = np.broadcast_to(_I, (f, 3, 3)).copy()
    for _ in range(3):
        n = weights.sum(axis=(1, 2)).clip(1e-10)
        x = np.sum(weights[..., None] * cen[:, None], axis=(1, 2)) / n[:, None]
        y = np.sum(weights[..., None] * mean, axis=(1, 2)) / n[:, None]
        covariance = (weights[..., None, None] * (
            (mean - y[:, None, None])[..., None] * (cen[:, None] - x[:, None, None])[..., None, :]
            + obs.swapaxes(-1, -2) @ template / 13
        )).sum(axis=(1, 2))
        pose = _orthogonal(covariance)
        trans = y - (pose @ x[..., None])[..., 0]
        err = mean - trans[:, None, None] - cen @ pose.swapaxes(-1, -2)[:, None]
        weights = wc / np.maximum(1, np.linalg.norm(err, axis=-1) / 1.7)
    return pose, trans


def _switches(bundle, mean, observed, wc, wr, state, pose, translation, pitch):
    """Compare all paired states using the marginalized chain-offset model."""
    f = len(pose)
    candidates = np.concatenate((np.zeros((1, 4)), np.eye(4)*2.72, -np.eye(4)*2.72))
    rest = state.copy()
    rest[:, 3:] = 0.
    center, orient, _, _ = bundle.shape(rest, pitch)
    pos0 = center[:-1] @ pose.swapaxes(-1, -2)
    pos1 = center[1:] @ pose.swapaxes(-1, -2)
    rot0 = pose[:, None] @ orient[:-1]
    rot1 = pose[:, None] @ orient[1:]
    axis0 = (rot0 @ bundle.axis[..., None])[..., 0]
    axis1 = (rot1 @ bundle.axis[..., None])[..., 0]
    slide0 = axis0[:, None] * candidates[None, :, :, None]
    slide1 = axis1[:, None] * candidates[None, :, :, None]
    shift0 = slide0 - slide0.mean(axis=2, keepdims=True)
    shift1 = slide1 - slide1.mean(axis=2, keepdims=True)
    r0 = mean[:, 0] - translation[:, None] - pos0
    r1 = mean[:, 1] - translation[:, None] - pos1
    a0 = _log(observed[:, 0] @ rot0.swapaxes(-1, -2))
    a1 = _log(observed[:, 1] @ rot1.swapaxes(-1, -2))
    a0 = a0[:, None] - slide0 * pitch[:-1, None, :, None]
    a1 = a1[:, None] - slide1 * pitch[1:, None, :, None]
    r0 = r0[:, None] - shift0
    r1 = r1[:, None] - shift1
    wp = wc.sum(1)
    w0 = wc[:, 0] / wp.clip(1e-12)
    w1 = wc[:, 1] / wp.clip(1e-12)
    wd = wc[:, 0] * w1
    cost = np.empty((f, 9, 9))
    # Frame corrections are small because the frame was already fitted with
    # continuous screw coordinates. Profile a fresh correction for each pair.
    for start in range(0, f, 24):
        sl = slice(start, start+24)
        common = (r0[sl, :, None] * w0[sl, None, None, :, None] +
                  r1[sl, None, :] * w1[sl, None, None, :, None])
        difference = r1[sl, None, :] - r0[sl, :, None]
        jac0 = -_skew(pos0[sl])
        jac1 = -_skew(pos1[sl])
        jacd = (jac1-jac0)[:, None, None]
        jac = (w0[sl, :, None, None]*jac0 + w1[sl, :, None, None]*jac1)
        jac = np.concatenate((jac, np.broadcast_to(_I, jac.shape)), -1)[:, None, None]
        wt = wr[sl, :, None, :, :, :]
        az0 = a0[sl]
        az1 = a1[sl]
        hrot = wr[sl].sum(axis=(1, 2))[:, None, None] + 30 * _I
        brot = ((wt[:, 0] @ az0[..., None]).sum(2)[:, :, None] +
                (wt[:, 1] @ az1[..., None]).sum(2)[:, None, :])
        wdiff = wd[sl, None, None, :, None, None]
        hrot = hrot + (jacd.swapaxes(-1, -2) @ (wdiff * jacd)).sum(3)
        brot = brot + (jacd.swapaxes(-1, -2) @ (wdiff * difference[..., None])).sum(3)
        axis = (0.5 * (axis0[sl] + axis1[sl]))[:, None, None]
        axis /= np.linalg.norm(axis, axis=-1, keepdims=True).clip(1e-12)
        prec = wp[sl, None, None]
        correction = np.zeros(common.shape[:3] + (6, 1))
        for _ in range(4):
            adjusted = common - (jac @ correction[..., None, :, :])[..., 0]
            base, axial, bias, _ = _offset_model(adjusted, axis, prec, 0.15)
            metric = (base[..., None, None] * _I +
                      axial[..., None, None] * axis[..., None] * axis[..., None, :])
            wjac = jac.swapaxes(-1, -2) @ metric
            h = (wjac @ jac).sum(3) + np.diag([0., 0., 0., 1., 1., 1.])
            h[..., :3, :3] += hrot
            b = (wjac @ common[..., None] -
                 jac.swapaxes(-1, -2) @ (bias[..., None, None] * axis[..., None])).sum(3)
            b[..., :3, :] += brot
            correction = np.linalg.solve(h, b)
        adjusted = common - (jac @ correction[..., None, :, :])[..., 0]
        _, _, _, penalty = _offset_model(adjusted, axis, prec, 0.15)
        spin = correction[..., :3, 0]
        dev0 = az0[:, :, None] - spin[..., None, :]
        dev1 = az1[:, None, :] - spin[..., None, :]
        diff = difference - (jacd @ spin[..., None, :, None])[..., 0]
        cost[sl] = (penalty.sum(-1) + 0.5 * (
            np.sum(wdiff[..., 0] * diff**2, axis=(-1, -2)) +
            np.sum(dev0 * (wt[:, 0, None] @ dev0[..., None])[..., 0], axis=(-1, -2)) +
            np.sum(dev1 * (wt[:, 1, None] @ dev1[..., None])[..., 0], axis=(-1, -2)) +
            30 * np.sum(spin**2, axis=-1) + np.sum(correction[..., 3:, 0]**2, -1)))
    change = 5.8 * (1 - np.eye(9))
    change[1:, 1:] *= 2
    stay = np.r_[0., np.full(8, 1.15)]
    score = 3 * stay
    back = np.zeros((f, 9), dtype=int)
    for k in range(f):
        joint = score[:, None] + cost[k] + change
        back[k] = joint.argmin(axis=0)
        score = joint[back[k], np.arange(9)] + stay
        score -= score.min()
    labels = np.empty(f+1, dtype=int)
    labels[f] = score.argmin()
    for k in range(f-1, -1, -1):
        labels[k] = back[k, labels[k+1]]
    return candidates[labels]


def _dynamics(q, scale, old_ar, old_process):
    # Fit a stable AR(2) law, with enough regularization for a single run.
    if len(q) < 10:
        return old_ar, old_process
    x = np.stack((q[1:-1], q[:-2]), -1).reshape(-1, 2)
    y = q[2:].ravel()
    observed = -np.linalg.solve(x.T @ x + 3*np.eye(2), x.T @ y - 3*old_ar)
    second = np.clip(observed[1], -0.12, 0.97)
    first = np.clip(observed[0], -0.985-second, min(0.1, 0.985+second))
    ar = 0.7 * np.array([first, second]) + 0.3 * old_ar
    innovation = q[2:] + ar[0]*q[1:-1] + ar[1]*q[:-2]
    floor = np.minimum(0.21, 0.38 / scale)
    std = np.maximum(np.std(innovation, axis=0), floor)
    return ar, 1 / (std**2 * 1.15)


def _separate(points):
    """Resolve inter-chain clashes using only rigid translations."""
    active = np.arange(len(points))
    for _ in range(35):
        trial = points[active].copy()
        changed = np.zeros(len(active), dtype=bool)
        for a in range(4):
            for b in range(a+1, 4):
                vec = trial[:, a, :, None] - trial[:, b, None, :]
                square = np.sum(vec**2, axis=-1).reshape(-1, 169)
                index = square.argmin(axis=-1)
                rows = np.flatnonzero(square[np.arange(len(trial)), index] < 3.000001**2)
                if len(rows):
                    direction = vec[rows, index[rows] // 13, index[rows] % 13]
                    distance = np.linalg.norm(direction, axis=-1)
                    direction[distance < 1e-10] = (1., 0., 0.)
                    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
                    shift = 0.53 * (3.00002 - distance)
                    trial[rows, a] += (shift[:, None] * direction)[:, None]
                    trial[rows, b] -= (shift[:, None] * direction)[:, None]
                    changed[rows] = True
        points[active] = trial
        active = active[changed]
        if not len(active):
            break
    for k in active:
        x = points[k, :, :, 0]
        order = np.argsort(x.mean(axis=-1))
        shift = np.zeros(4)
        for a, b in zip(order[:-1], order[1:]):
            shift[b] = max(0., x[a].max() + shift[a] + 3.00001 - x[b].min())
        points[k, :, :, 0] += (shift - shift.mean())[:, None]
    return points


def _learn_pitch(bundle, state, goal, pose, observed, weights, pitch):
    _, orientation, _, _ = bundle.shape(state, pitch)
    prediction = pose[:, None, None] @ np.stack((orientation[:-1], orientation[1:]), axis=1)
    axis = (prediction @ bundle.axis[..., None])[..., 0]
    slide = np.stack((state[:-1, 3:], state[1:, 3:]), axis=1)
    j = axis * slide[..., None]
    innovation = _log(observed @ prediction.swapaxes(-1, -2))
    information = np.sum(j * (weights @ j[..., None])[..., 0], axis=-1)
    residual = np.sum(j * (weights @ innovation[..., None])[..., 0], axis=-1)
    den = np.zeros_like(pitch)
    num = np.zeros_like(pitch)
    den[:-1] += information[:, 0]
    den[1:] += information[:, 1]
    num[:-1] += residual[:, 0] + pitch[:-1] * information[:, 0]
    num[1:] += residual[:, 1] + pitch[1:] * information[:, 1]
    base = np.clip((num.sum() + 2250 * 0.14) / (den.sum() + 2250), 0.105, 0.18)
    for c in range(4):
        edges = np.r_[0, np.flatnonzero(np.diff(goal[:, c]) != 0) + 1, len(goal)]
        for start, stop in zip(edges[:-1], edges[1:]):
            if goal[start, c] != 0:
                pitch[start:stop, c] = np.clip(
                    (num[start:stop, c].sum() + 3300*base) /
                    (den[start:stop, c].sum() + 3300), 0.10, 0.185)


def reconstruct(ref, bank, y0, yt, t, sigma, mask):
    f = len(y0)
    ref = ref.reshape(4, 13, 3)
    bundle = _Bundle(ref, bank.reshape(-1, 4, 13, 3))
    visible = mask.reshape(f, 1, 4, 13)
    time = t.ravel()
    origin = np.sum(y0 * mask[..., None], axis=1) / mask.sum(axis=1, keepdims=True).clip(1)
    endpoint = y0 + (yt - y0) / t
    data = np.stack((y0 - origin[:, None], endpoint - origin[:, None]), axis=1)
    data = data.reshape(f, 2, 4, 13, 3)
    noise = np.stack((np.full(f, np.sqrt(0.5)), sigma*np.sqrt((1-time)/time)), axis=1)
    noise = noise.clip(0.035)
    mean, observed, wc, wr, gain = _calibrate(bundle.local, data, visible, noise)
    pose, translation = _initial_frame(bundle, mean, observed, wc)
    wc *= np.mean(gain**2, axis=1)[:, None, None]
    # Fold unresolved thermal perturbations into the observation precision.
    wc /= 1 + 0.075**2 * wc
    wr = np.linalg.solve(_I + 0.024**2 * wr, wr)
    state = np.zeros((f+1, 7))
    pitch = np.full((f+1, 4), 0.14)
    ar = np.array([-1.47, 0.57])
    process = 1 / np.minimum(0.42, 1.4 / bundle.scale)**2
    goal = np.zeros_like(state)
    prior = np.broadcast_to(np.r_[np.full(3, 0.35), np.full(4, 1.05)], state.shape).copy()
    translation_modes = np.eye(12).reshape(4, 3, 12)
    translation_modes -= translation_modes.mean(axis=0, keepdims=True)
    rotation_modes = np.eye(12).reshape(4, 3, 12)
    zeros = np.zeros_like(rotation_modes)
    for iteration in range(15):
        if iteration in (10, 13):
            _learn_pitch(bundle, state[:, :7], goal[:, 3:7], pose, observed, wr, pitch)
        if iteration == 14:
            state = np.pad(state, ((0, 0), (0, 24)))
            goal = np.pad(goal, ((0, 0), (0, 24)))
            prior = np.pad(prior, ((0, 0), (0, 24)))
            prior[:, 7:19] = 1 / 0.047**2
            prior[:, 19:] = 1 / 0.012**2
        center, orientation, linear, angular = bundle.shape(state[:, :7], pitch)
        if iteration >= 14:
            center += (translation_modes @ state[:, None, 7:19, None])[..., 0]
            orientation = _rotation(state[:, 19:].reshape(-1, 4, 3)) @ orientation
            linear = np.concatenate((linear, np.broadcast_to(
                np.concatenate((translation_modes, zeros), axis=-1), (f+1, 4, 3, 24))), axis=-1)
            angular = np.concatenate((angular, np.broadcast_to(
                np.concatenate((zeros, rotation_modes), axis=-1), (f+1, 4, 3, 24))), axis=-1)
        h, back = _profile(mean, wc, wr, np.stack((center[:-1], center[1:]), axis=1),
                           (observed, np.stack((orientation[:-1], orientation[1:]), axis=1)),
                           np.stack((linear[:-1], linear[1:]), axis=1),
                           np.stack((angular[:-1], angular[1:]), axis=1),
                           pose, translation, max(0.085, 0.37 * 0.68**iteration), iteration,
                           (orientation[:-1] @ bundle.axis[..., None])[..., 0])
        if iteration in (5, 10):
            ar, process = _dynamics(state[:, :3], bundle.scale, ar, process)
        if iteration == 7:
            goal[:, 3:] = _switches(bundle, mean, observed, wc, wr, state, pose, translation, pitch)
            prior[:, 3:] = np.where(goal[:, 3:] == 0, 3600., 4.1)
        dx = _band_step(h, state, prior, goal, ar, process)
        delta = np.concatenate((dx[:-1], dx[1:]), -1)
        frame_step = back[..., -1] - (back[..., :-1] @ delta[..., None])[..., 0]
        alpha = min(1., 0.20 / np.max(np.linalg.norm(frame_step[:, :3], axis=-1)).clip(1e-9))
        state += alpha * dx
        translation += alpha * frame_step[:, 3:]
        pose = _rotation(alpha * frame_step[:, :3]) @ pose

    state[:, 3:7] *= goal[:, 3:7] != 0
    center, orientation, _, _ = bundle.shape(state[:, :7], pitch)
    center += (translation_modes @ state[:, None, 7:19, None])[..., 0]
    orientation = _rotation(state[:, 19:].reshape(-1, 4, 3)) @ orientation
    points = bundle.local @ orientation[1:].swapaxes(-1, -2) + center[1:, :, None, :]
    points = _separate(points)
    shift = origin + gain * translation
    return (points @ pose[:, None].swapaxes(-1, -2) + shift[:, None, None]).reshape(f, 52, 3)
