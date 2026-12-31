cat >> recovery.py <<'PY'


def _profile(mean, weight, rotation_weight, center, orient, linear, angular,
             pose, translation, fault_scale, iteration):
    """Eliminate the record's six frame coordinates from its normal system."""
    n = len(pose)
    d = linear.shape[-1]
    pos = center @ pose[:, None].swapaxes(-1, -2)
    rc = mean - translation[:, None, None, :] - pos
    rr = _log(orient[0] @ (pose[:, None, None] @ orient[1]).swapaxes(-1, -2))
    common = (rc * weight[..., None]).sum(1) / weight.sum(1)[..., None].clip(1e-12)
    precision = weight.sum(1)
    # The common chain displacement is contaminated; the paired difference
    # still measures motion even when the common displacement is an outlier.
    variance = 1 / precision.clip(1e-12) + fault_scale**2
    squared = np.sum(common**2, axis=-1)
    ratio = 1 + 2.1**2 / variance
    clean = expit(2.1 + 1.5 * np.log(ratio) - 0.5 * squared / variance * (1 - 1 / ratio))
    common_factor = (clean + (1 - clean) / ratio) / (1 + precision * fault_scale**2)
    frac = weight / precision[:, None].clip(1e-12)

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
    a = (average * np.sqrt(precision * common_factor)[..., None, None]).reshape(n, 12, total)
    b = (difference * np.sqrt(weight[:, 0] * frac[:, 1])[..., None, None]).reshape(n, 12, total)
    inertia = rotation_weight
    wjr = (inertia @ jr).reshape(n, 24, total)
    jr = jr.reshape(n, 24, total)
    h = a.transpose(0, 2, 1) @ a + b.transpose(0, 2, 1) @ b + jr.transpose(0, 2, 1) @ wjr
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
        if d == 7:
            # Consecutive samples with the same selected state share amplitude.
            match = (goal[1:, 3:] == goal[:-1, 3:]) & (goal[1:, 3:] != 0)
            smooth = np.where(match, 6., 0.)
            first[:, i[3:], i[3:]] -= smooth
            diag[1:, i[3:], i[3:]] += smooth
            diag[:-1, i[3:], i[3:]] += smooth
            diff = smooth * (state[1:, 3:] - state[:-1, 3:])
            rhs[1:, 3:] -= diff
            rhs[:-1, 3:] += diff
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


def _initial_frame(bundle, mean, rot, wc, gains):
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


def _switches(h, state, amplitude):
    """Decode the chain and sign jointly, with one excursion per conformation."""
    f = len(h)
    d = state.shape[-1]
    candidates = np.concatenate((np.zeros((1, 4)), np.eye(4)*amplitude,
                                 -np.eye(4)*amplitude))
    # Retain the local correlation between the paired screw measurements.
    mode = np.r_[0:3, d:d+3]
    screw = np.r_[3:d, d+3:2*d]
    hm = h[:, mode][:, :, mode] + 80 * np.eye(6)
    mix = h[:, screw][:, :, mode]
    coupl = np.linalg.solve(hm, h[:, mode][:, :, np.r_[screw, 2*d]])
    j = h[:, screw][:, :, screw] - mix @ coupl[..., :-1]
    b = h[:, screw, -1] - (mix @ coupl[..., -1:])[..., 0]
    ds = candidates[None, :, :] - state[:-1, None, 3:]
    de = candidates[None, :, :] - state[1:, None, 3:]
    a = 0.5 * np.sum((ds @ j[:, :4, :4]) * ds, -1) - (ds @ b[:, :4, None])[..., 0]
    z = 0.5 * np.sum((de @ j[:, 4:, 4:]) * de, -1) - (de @ b[:, 4:, None])[..., 0]
    cost = a[:, :, None] + z[:, None, :] + ds @ j[:, :4, 4:] @ de.swapaxes(-1, -2)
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
PY
