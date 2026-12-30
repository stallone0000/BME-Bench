set -eu
# Step 10
cat > trajectory_fit.py <<'PY'
"""Robust reconstruction of a sequence of rigid helical assemblies."""

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded, solveh_banded
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


def cross_matrix(v):
    """Matrix taking a Cartesian vector w to v cross w."""
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    return np.stack((o, -z, y, z, o, -x, -y, x, o), axis=-1).reshape(
        v.shape[:-1] + (3, 3)
    )


def rotation_fit(a, b):
    u, _, vt = np.linalg.svd(a.swapaxes(-1, -2) @ b)
    u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def matrices(v):
    return Rotation.from_rotvec(v.reshape(-1, 3)).as_matrix().reshape(
        v.shape[:-1] + (3, 3)
    )


def polynomial(q):
    a, b, c = q.T
    return np.stack((np.ones_like(a), a, b, c, a*a, b*b, c*c, a*b, a*c, b*c,
                     a**3, b**3, c**3, a*a*b, a*a*c, b*b*a, b*b*c,
                     c*c*a, c*c*b, a*b*c), axis=1)


class Ensemble:
    def __init__(self, ref, bank):
        helices = ref.reshape(4, 13, 3)
        self.template = helices - helices.mean(axis=1, keepdims=True)
        samples = bank.reshape(-1, 4, 13, 3)
        centers = samples.mean(axis=2)
        centered = samples - centers[:, :, None]
        orient = rotation_fit(self.template, centered)
        # Express each rotation relative to the mean helix orientation.
        u, _, vt = np.linalg.svd(orient.mean(axis=0))
        u[..., :, -1] *= np.linalg.det(u @ vt)[..., None]
        self.template = self.template @ (u @ vt)
        orient = rotation_fit(self.template, centered)
        aligned = centered @ orient.swapaxes(-1, -2)
        template = aligned.mean(axis=0)
        distances = cdist(template[0], template[0])
        if (distances[np.triu_indices(13, 1)].min() > 3.01
                and np.linalg.norm(np.diff(template, axis=1), axis=-1).max() < 4.18):
            self.template = template
        self.origin = centers.mean(axis=0)
        rotvec = Rotation.from_matrix(orient.reshape(-1, 3, 3).transpose(0, 2, 1))
        features = np.concatenate((centers - self.origin,
                                   4 * rotvec.as_rotvec().reshape(-1, 4, 3)), axis=2)
        features = features.reshape(-1, 24)
        mean = features.mean(axis=0)
        _, s, axes = np.linalg.svd(features - mean, full_matrices=False)
        scale = np.maximum(s[:3] / np.sqrt(len(samples)), 0.15)
        q = ((features - mean) @ axes[:3].T) / scale
        basis = polynomial(q)
        gram = basis.T @ basis
        rhs = basis.T @ features
        if len(samples) < 25:
            penalty = np.r_[1e-9, np.full(3, 1e-5), np.full(16, 1e6)]
        else:
            penalty = np.r_[1e-9, np.full(3, .02), np.full(6, 1.0), np.full(10, 5.0)]
        inv = np.linalg.inv(gram + np.diag(penalty))
        self.beta = inv @ rhs
        leverage = ((basis @ inv) * basis).sum(axis=1)
        residual = (features - basis @ self.beta) / np.maximum(1 - leverage[:, None], .25)
        cov = residual.T @ residual / len(samples)
        # The null space contains the common rigid pose and the collective modes.
        cov += np.eye(24) * .012**2
        val, vec = np.linalg.eigh(cov)
        self.thermal = (vec * np.sqrt(val)).T
        self.dimension = 3 + len(val)

    def shape(self, x, derivative=True):
        q = x[:, :3]
        z = polynomial(q) @ self.beta + x[:, 3:] @ self.thermal
        z = z.reshape(-1, 4, 6)
        w = z[..., 3:] / 4
        rotation = matrices(w)
        arm = self.template @ rotation.swapaxes(-1, -2)
        result = arm + (z[..., :3] + self.origin)[:, :, None]
        if not derivative:
            return result.reshape(-1, 52, 3)

        # Polynomial derivatives via centered differences, exact to O(step**2).
        offsets = np.eye(3) * 1e-5
        plus = polynomial((q[:, None] + offsets).reshape(-1, 3))
        minus = polynomial((q[:, None] - offsets).reshape(-1, 3))
        dz = ((plus - minus) @ self.beta / 2e-5).reshape(-1, 3, 24)
        thermal = np.broadcast_to(self.thermal, (len(x),) + self.thermal.shape)
        dz = np.concatenate((dz, thermal), axis=1)
        dz = dz.reshape(len(x), x.shape[1], 4, 6).transpose(0, 2, 3, 1)
        angle = np.maximum(np.linalg.norm(w, axis=-1), 1e-6)[..., None, None]
        skew = cross_matrix(w)
        left = (np.eye(3) + (.5 * np.sinc(angle / (2*np.pi))**2) * skew
                + ((angle - np.sin(angle)) / angle**3) * (skew @ skew))
        jac = dz[:, :, None, :3] - cross_matrix(arm) @ (left @ dz[..., 3:, :] / 4)[:, :, None]
        return result.reshape(-1, 52, 3), jac.reshape(len(x), 52, 3, x.shape[1])


def banded(diagonal, first, second):
    """Pack the lower triangle of a block pentadiagonal matrix."""
    n, d, _ = diagonal.shape
    packed = np.zeros((min(2*d + 2, n*d), n*d))
    # The second off-diagonal connects only the first three coordinates.
    if n > 2 and d > 1:
        packed = np.zeros((min(2*d + min(d, 3), n*d), n*d))
    blocks = np.arange(n)[:, None] * d
    for j in range(d):
        idx = np.arange(j, d)
        packed[idx-j, blocks+j] = diagonal[:, idx, j]
    if n > 1:
        for j in range(d):
            packed[d+np.arange(d)-j, blocks[:-1]+j] = first[:, :, j]
    if n > 2:
        q = min(d, 3)
        for j in range(q):
            packed[2*d+np.arange(q)-j, blocks[:-2]+j] = second[:, :q, j]
    return packed


class Dynamics:
    def __init__(self):
        self.coefficients = np.stack((np.eye(3)*-.68, np.eye(3)*1.60))
        self.noise = np.eye(3)*.12**2
        self.scales = None

    def add(self, x, diagonal, first, second, rhs):
        n = len(x)
        prior = np.r_[np.full(3, .12), np.ones(x.shape[1]-3)]
        diagonal[:, np.arange(x.shape[1]), np.arange(x.shape[1])] += prior
        rhs -= x * prior
        if n < 3:
            return
        model = np.concatenate((-self.coefficients, np.eye(3)[None]), axis=0)
        precision = np.linalg.inv(self.noise)[None] * self.scales[:, None, None]
        residual = sum(x[i:i+n-2, :3] @ model[i].T for i in range(3))
        for i in range(3):
            j = slice(i, i+n-2)
            diagonal[j, :3, :3] += model[i].T @ precision @ model[i]
            rhs[j, :3] -= (model[i].T @ precision @ residual[..., None])[..., 0]
        first[:-1, :3, :3] += model[1].T @ precision @ model[0]
        first[1:, :3, :3] += model[2].T @ precision @ model[1]
        second[:, :3, :3] += model[2].T @ precision @ model[0]

    def learn(self, x, diagonal, first):
        n, d = x.shape
        if n < 15:
            return
        # Integrate the thermal variables in the Gaussian observation model
        # for the three collective coordinates.
        if d > 3:
            full = diagonal.copy()
            full[:, 3:, 3:] += np.eye(d-3)
            link = np.linalg.solve(full[:, 3:, 3:], full[:, 3:, :3])
            projection = np.concatenate((np.broadcast_to(np.eye(3), (n, 3, 3)), -link), axis=1)
            obs_diag = projection.transpose(0, 2, 1) @ full @ projection
            obs_first = projection[1:].transpose(0, 2, 1) @ first @ projection[:-1]
            # The independent thermal integration can overstate neighboring
            # correlations. Keep the projected information positive definite.
            obs_diag += np.eye(3) * .4
        else:
            obs_diag = diagonal.copy()
            obs_first = first.copy()
        q = x[:, :3].copy()
        if self.scales is None:
            self.scales = np.ones(n-2)
        identity = np.eye(n*3)
        obs_rhs = (obs_diag @ q[..., None])[..., 0]
        obs_rhs[1:] += (obs_first @ q[:-1, :, None])[..., 0]
        obs_rhs[:-1] += (obs_first.transpose(0, 2, 1) @ q[1:, :, None])[..., 0]
        windows = np.arange(n-2)[:, None, None] * 3 + np.arange(9)[None, :, None]
        regularizer = np.diag(np.r_[np.full(3, .60), np.full(3, .60)])
        nominal = np.r_[np.eye(3)*-.68, np.eye(3)*1.60]
        for _ in range(12):
            diag, lower = obs_diag.copy(), obs_first.copy()
            second = np.zeros((n-2, 3, 3))
            rhs = obs_rhs.copy()
            self.add(np.zeros_like(q), diag, lower, second, rhs)
            factor = cholesky_banded(banded(diag, lower, second), lower=True)
            cov = cho_solve_banded((factor, True), identity)
            q = cho_solve_banded((factor, True), rhs.ravel()).reshape(n, 3)
            join = q.ravel()[windows[..., 0]]
            moment = join[..., None] * join[:, None, :] + cov[windows, windows.transpose(0, 2, 1)]
            weighted = (moment * self.scales[:, None, None]).sum(axis=0)
            coeff = np.linalg.solve(weighted[:6, :6] + regularizer,
                                    weighted[:6, 6:] + regularizer @ nominal)
            # Bound the fitted discrete-time dynamics to avoid unstable extrapolation.
            companion = np.block([[np.zeros((3, 3)), np.eye(3)],
                                  [coeff[:3].T, coeff[3:].T]])
            radius = np.abs(np.linalg.eigvals(companion)).max()
            if radius > .995:
                coeff[:3] *= (.995 / radius)**2
                coeff[3:] *= .995 / radius
            self.coefficients = coeff.reshape(2, 3, 3).transpose(0, 2, 1)
            innovation = np.concatenate((-coeff, np.eye(3)), axis=0)
            error = innovation.T @ moment @ innovation
            covariance = (error * self.scales[:, None, None]).sum(axis=0) / (n-2)
            self.noise = .88 * covariance + .12 * np.diag(np.diag(covariance)) + np.eye(3)*.012**2
            energy = np.einsum('fij,ji->f', error, np.linalg.inv(self.noise))
            self.scales = np.clip(10 / (7 + energy), .23, 1.35)
PY
# Step 11
cat >> trajectory_fit.py <<'PY'


def center_by_helix(values, weights):
    values = values.reshape(values.shape[:2] + (4, 13, 3))
    weights = weights.reshape(weights.shape[:2] + (4, 13, 3))
    return (values * weights).sum(axis=-2) / np.maximum(weights.sum(axis=-2), 1e-9)


def helix_expand(x):
    return np.repeat(x, 13, axis=-2)


def measurement_weights(residual, deviation, seen, broad=False):
    standardized = residual / deviation
    if broad:
        radius = np.sqrt(np.mean(standardized**2, axis=-1, keepdims=True))
        return seen / deviation**2 * np.minimum(1, 2.6 / np.maximum(radius, 1e-6))
    squared = standardized**2
    # A contaminated normal mixture handles disturbances to an individual
    # component as well as disturbances that affect a complete site.
    ratio = np.maximum(6.0 / deviation, 2.5)
    log_site_odds = np.minimum(
        np.sum(.5 * squared * (1 - 1/ratio**2), axis=-1, keepdims=True)
        - 3*np.log(ratio) - 3.35, 60,
    )
    log_component_odds = np.minimum(.5*squared*(1-1/ratio**2) - np.log(ratio) - 4.8, 60)
    inlier = 1 / ((1 + np.exp(log_site_odds)) * (1 + np.exp(log_component_odds)))
    return seen / deviation**2 * (inlier + (1-inlier)/ratio**2)


def select_slips(residual, pose, deviation, seen, previous, uncertainty):
    # Preserve shared translations while downweighting isolated disturbances.
    weights = np.broadcast_to(seen / deviation**2, residual.shape)
    mean = center_by_helix(residual, weights)
    for _ in range(3):
        weights = measurement_weights(residual - helix_expand(mean), deviation, seen, broad=True)
        mean = center_by_helix(residual, weights)
    count = weights.reshape(len(weights), 2, 4, 13, 3).sum(axis=3)
    weights = weights / helix_expand(1 + uncertainty**2 * count)
    n = len(weights)
    p = pose.reshape(n, -1, 6)
    w = weights.reshape(n, -1)
    r = residual.reshape(n, -1)
    wp = p.transpose(0, 2, 1) * w[:, None]
    base = wp @ p + np.eye(6) * 1e-6
    rhs = (wp @ r[..., None])[..., 0]
    base_step = np.linalg.solve(base, rhs[..., None])
    cross = wp.reshape(n, 6, 2, 4, 13, 3).sum(axis=(2, 4)).transpose(0, 2, 1, 3)
    precision = weights.reshape(n, 2, 4, 13, 3).sum(axis=(1, 3))
    signal = (weights * residual).reshape(n, 2, 4, 13, 3).sum(axis=(1, 3))
    ct = cross.transpose(0, 1, 3, 2)
    schur = np.eye(3) * (precision[..., None, :] + .08) - ct @ np.linalg.solve(base[:, None], cross)
    offset = np.linalg.solve(schur, (signal[..., None] - ct @ base_step[:, None]))
    gain = ((signal[..., None] - ct @ base_step[:, None]) * offset).sum(axis=(2, 3))
    gain += 3 * (previous[:, None] == np.arange(4))
    gain[precision[..., 0] == 0] = 0
    best = gain.argmax(axis=1)
    best[gain[np.arange(n), best] < 18] = -1
    shift = offset[np.arange(n), best, :, 0]
    shift[best < 0] = 0
    return best, shift


def initial_pose(shape, observations, seen, deviation):
    count = seen.reshape(len(seen), 1, 4, 13, 1)
    obs = observations.reshape(len(seen), 2, 4, 13, 3)
    model = shape.reshape(1, 1, 4, 13, 3)
    weight = count / (deviation.reshape(len(seen), 2, 1, 1, 1)**2 + .20)
    denom = np.maximum(weight.sum(axis=-2, keepdims=True), 1e-9)
    mc = model - (model * weight).sum(axis=-2, keepdims=True) / denom
    oc = obs - (obs * weight).sum(axis=-2, keepdims=True) / denom
    a = np.broadcast_to(mc * weight, obs.shape).reshape(len(seen), -1, 3)
    b = oc.reshape(len(seen), -1, 3)
    rotation = rotation_fit(a, b).transpose(0, 2, 1)
    err = observations - (shape @ rotation.transpose(0, 2, 1))[:, None]
    mean = center_by_helix(err, np.broadcast_to(seen / deviation**2, err.shape))
    available = seen[:, 0, :, 0].reshape(len(seen), 4, 13).any(axis=2)
    shift = np.zeros((len(seen), 3))
    for k in range(len(seen)):
        if available[k].any():
            shift[k] = np.median(mean[k][:, available[k]].reshape(-1, 3), axis=0)
    return rotation, shift


def linearize(ensemble, x, rotation, shift, observations, deviation, seen, slip, offset, iteration):
    frames = len(rotation)
    d = x.shape[1]
    coords, jac = ensemble.shape(x)
    coords = np.stack((coords[:-1], coords[1:]), axis=1)
    world = coords @ rotation[:, None].transpose(0, 1, 3, 2)
    residual = observations - world - shift[:, None, None]
    pose = np.concatenate((-cross_matrix(world) / 10,
                           np.broadcast_to(np.eye(3), world.shape + (3,))), axis=-1)
    if iteration in (0, 2, 5, 9, 15):
        slip, offset = select_slips(residual, pose, deviation, seen, slip,
                                    .47 if iteration == 0 else .20)
    displaced = np.repeat(np.arange(4)[None, :] == slip[:, None], 13, axis=1)
    residual -= displaced[:, None, :, None] * offset[:, None, None]
    weights = measurement_weights(residual, deviation, seen, broad=iteration < 3)
    pose = np.concatenate((pose, pose[..., 3:6] * displaced[:, None, :, None, None]), axis=-1)
    jac = np.stack((jac[:-1], jac[1:]), axis=1)
    jac = (rotation[:, None, None] @ jac).reshape(frames, 2, 156, d)
    pose = pose.reshape(frames, 2, 156, 9)
    weights = weights.reshape(frames, 2, 156)
    residual = residual.reshape(frames, 2, 156, 1)
    pj = pose.transpose(0, 1, 3, 2) * weights[:, :, None]
    wj = jac.transpose(0, 1, 3, 2) * weights[:, :, None]
    nuisance = (pj @ pose).sum(axis=1)
    nuisance += np.diag([.0001]*6 + [.08]*3)
    nuisance_rhs = (pj @ residual).sum(axis=1)
    nuisance_rhs[:, 6:, 0] -= .08 * offset
    mixed = (pj @ jac).transpose(0, 2, 1, 3).reshape(frames, 9, 2*d)
    condensed = np.linalg.solve(nuisance, np.concatenate((mixed, nuisance_rhs), axis=2))
    back = condensed[:, :, :-1].reshape(frames, 9, 2, d)
    base = condensed[:, :, -1]
    mixed = mixed.reshape(frames, 9, 2, d).transpose(0, 2, 3, 1)
    local = wj @ jac - mixed @ back.transpose(0, 2, 1, 3)
    first = -mixed[:, 1] @ back[:, :, 0]
    local_rhs = (wj @ residual - mixed @ base[:, None, :, None])[..., 0]
    diagonal = np.zeros((frames+1, d, d))
    rhs = np.zeros((frames+1, d))
    diagonal[:-1] += local[:, 0]
    diagonal[1:] += local[:, 1]
    rhs[:-1] += local_rhs[:, 0]
    rhs[1:] += local_rhs[:, 1]
    return diagonal, first, rhs, back, base, slip, offset


def repair_contacts(frames):
    """Separate colliding chains by minimal pairwise centroid displacements."""
    frames = frames.copy().reshape(-1, 4, 13, 3)
    pairs = list(zip(*np.triu_indices(4, 1)))
    threshold = 3.00002
    distances = cdist(frames.reshape(-1, 52, 3)[0], frames.reshape(-1, 52, 3)[0])
    del distances
    for frame in frames:
        if all(cdist(frame[a], frame[b]).min() >= threshold for a, b in pairs):
            continue
        for _ in range(120):
            changed = False
            for a, b in pairs:
                distance = cdist(frame[a], frame[b])
                i, j = np.unravel_index(distance.argmin(), distance.shape)
                gap = distance[i, j]
                if gap < threshold:
                    direction = frame[a, i] - frame[b, j]
                    if gap < 1e-8:
                        direction = frame[a].mean(axis=0) - frame[b].mean(axis=0)
                        if np.linalg.norm(direction) < 1e-8:
                            direction = np.array([1., 0., 0.])
                    delta = direction * (.51 * (threshold - gap) / np.linalg.norm(direction))
                    frame[a] += delta
                    frame[b] -= delta
                    changed = True
            if not changed:
                break
        else:
            # Use an outward translation to resolve pathological intersections.
            centers = frame.mean(axis=1)
            axis = np.linalg.svd(centers-centers.mean(axis=0))[2][0]
            order = np.argsort(centers @ axis)
            for k in range(1, 4):
                a, b = order[k-1:k+1]
                gap = (frame[b] @ axis).min() - (frame[a] @ axis).max()
                frame[b] += max(0, threshold - gap) * axis
    return frames.reshape(-1, 52, 3)


def reconstruct(ref, bank, y0, yt, t, sigma, mask):
    with threadpool_limits(limits=2, user_api='blas'):
        return fit_trajectory(ref, bank, y0, yt, t, sigma, mask)


def fit_trajectory(ref, bank, y0, yt, t, sigma, mask):
    ensemble = Ensemble(ref, bank)
    n = len(y0) + 1
    x = np.zeros((n, ensemble.dimension))
    endpoint_readout = (yt - (1-t)*y0) / t
    observations = np.stack((y0, endpoint_readout), axis=1)
    deviation = np.stack((np.full_like(t, np.sqrt(.5)),
                          sigma * np.sqrt((1-t)/t)), axis=1)
    seen = mask[:, None, :, None]
    observations = np.where(seen, observations, 0)
    rotation, shift = initial_pose(ensemble.shape(x[:1], False)[0], observations, seen, deviation)
    dynamics = Dynamics()
    dynamics.scales = np.ones(max(n-2, 0))
    slip = np.full(n-1, -1)
    offset = np.zeros_like(shift)
    iterations = 19 if n >= 15 else 6
    for iteration in range(iterations):
        diag, first, rhs, back, base, slip, offset = linearize(
            ensemble, x, rotation, shift, observations, deviation, seen, slip, offset, iteration
        )
        if iteration in (6, 12) and n >= 15:
            # Recenter the likelihood at its local optimum before updating the
            # transition model, so the previous dynamics do not bias the fit.
            old_diag, old_first = diag.copy(), first.copy()
            second = np.zeros((n-2, x.shape[1], x.shape[1]))
            regularized = diag + np.eye(x.shape[1]) * np.r_[np.full(3, .3), np.ones(x.shape[1]-3)]
            innovation = rhs.copy()
            innovation[:, 3:] -= x[:, 3:]
            independent = solveh_banded(banded(regularized, first, second),
                                        innovation.ravel(), lower=True).reshape(x.shape)
            dynamics.learn(x + independent, old_diag, old_first)
        second = np.zeros((max(n-2, 0), x.shape[1], x.shape[1]))
        dynamics.add(x, diag, first, second, rhs)
        step = solveh_banded(banded(diag, first, second), rhs.ravel(), lower=True).reshape(x.shape)
        local = base - (back[:, :, 0] @ step[:-1, :, None]
                        + back[:, :, 1] @ step[1:, :, None])[..., 0]
        rate = min(1., .40 / max(np.linalg.norm(local[:, :3], axis=1).max()/10, .40),
                   2.5 / max(np.abs(step[:, :3]).max(), 2.5))
        x += rate * step
        rotation = matrices(rate * local[:, :3] / 10) @ rotation
        shift += rate * local[:, 3:6]
        offset += rate * local[:, 6:]
    canonical = repair_contacts(ensemble.shape(x[1:], False))
    return canonical @ rotation.transpose(0, 2, 1) + shift[:, None]
PY
python3 - <<'PY'
from pathlib import Path
p=Path('interpolant_matcher.py')
s=p.read_text()
p.write_text(s.replace('        raise NotImplementedError("missing conditional decoder")', '''        from trajectory_fit import reconstruct

        endpoint = reconstruct(ref, bank, y0, yt, t, sigma, mask)
        v = endpoint - y0
        den = self.expectation_on_den(yt, y0, y0 + v, t, sigma)
        return v, den'''))
PY
# Step 12
sed -i 's/return seen \/ deviation\*\*2 \* np.minimum(1, 2.6 \/ np.maximum(radius, 1e-6))/return np.broadcast_to(seen \/ deviation**2 * np.minimum(1, 2.6 \/ np.maximum(radius, 1e-6)), residual.shape)/' trajectory_fit.py
# Step 22
python3 - <<'PY'
from pathlib import Path
p=Path('trajectory_fit.py')
s=p.read_text().replace('        distances = cdist(template[0], template[0])\n        if (distances[np.triu_indices(13, 1)].min() > 3.01\n                and np.linalg.norm(np.diff(template, axis=1), axis=-1).max() < 4.18):\n            self.template = template','''        i, j = np.triu_indices(13, 1)
        spacing = np.linalg.norm(template[:, i] - template[:, j], axis=-1)
        bonds = np.linalg.norm(np.diff(template, axis=1), axis=-1)
        valid = (spacing.min(axis=1) > 3.00001) & (bonds.max(axis=1) < 4.18999)
        self.template[valid] = template[valid]''')
s=s.replace('    packed = np.zeros((min(2*d + 2, n*d), n*d))\n    # The second off-diagonal connects only the first three coordinates.\n    if n > 2 and d > 1:\n        packed = np.zeros((min(2*d + min(d, 3), n*d), n*d))','''    # The second off-diagonal connects only the collective coordinates.
    packed = np.zeros((min(2*d + min(d, 3), n*d), n*d))''')
s=s.replace('    distances = cdist(frames.reshape(-1, 52, 3)[0], frames.reshape(-1, 52, 3)[0])\n    del distances\n','')
s=s.replace('                if gap < threshold:', '                if gap < 3.000001:')
s=s.replace('    canonical = repair_contacts(ensemble.shape(x[1:], False))','''    # With two visible chains, assigning the slip to the other chain and
    # reversing its sign gives the same likelihood after a common translation.
    visible = mask.reshape(-1, 4, 13).any(axis=2).sum(axis=1)
    ambiguous = (visible == 2) & (slip >= 0)
    shift[ambiguous] += .5 * offset[ambiguous]
    canonical = repair_contacts(ensemble.shape(x[1:], False))''')
p.write_text(s)
PY
# Step 23
python3 - <<'PY'
from pathlib import Path
p=Path('trajectory_fit.py')
s=p.read_text()
left=s.index('    # A contaminated normal mixture')
right=s.index('\n\ndef select_slips',left)
s=s[:left]+'''    # A broad Student contaminant bounds the influence of very large
    # readout errors, including bridge errors amplified by small t.
    ratio = np.maximum(3.8 / deviation, 2.5)
    broad_sq = squared / ratio**2
    site_sq = broad_sq.sum(axis=-1, keepdims=True)
    log_site_odds = np.minimum(.5 * squared.sum(axis=-1, keepdims=True)
                               - 3*np.log(ratio) - 3*np.log1p(site_sq/3) - 3.35, 60)
    log_component_odds = np.minimum(.5*squared - np.log(ratio) - 2*np.log1p(broad_sq/3)
                                    - 4.8, 60)
    site = 1 / (1 + np.exp(-log_site_odds))
    component = 1 / (1 + np.exp(-log_component_odds))
    precision = ((1 - site) * ((1 - component) + component * 4/(3*ratio**2 + squared))
                 + site * 6/(ratio**2 * (3 + site_sq)))
    return seen / deviation**2 * precision
''' + s[right:]
p.write_text(s)
PY
# Step 24
python3 - <<'PY'
from pathlib import Path
p=Path('trajectory_fit.py')
s=p.read_text().replace('def banded(diagonal, first, second):','def banded(diagonal, first, second=None):').replace('    if n > 2:\n        q = min(d, 3)','    if n > 2 and second is not None:\n        q = min(d, 3)')
a=s.index('    def learn(')
b=s.index('        windows =',a)
s=s[:a]+'''    def learn(self, x, diagonal, first, gradient):
        n, d = x.shape
        if n < 15:
            return
        # Eliminate the thermal coordinates from the linearized likelihood.
        # Their standard normal prior contributes identity precision.
        absolute_rhs = gradient + (diagonal @ x[..., None])[..., 0]
        absolute_rhs[1:] += (first @ x[:-1, :, None])[..., 0]
        absolute_rhs[:-1] += (first.transpose(0, 2, 1) @ x[1:, :, None])[..., 0]
        thermal_diag = diagonal[:, 3:, 3:] + np.eye(d-3)
        thermal_factor = cholesky_banded(banded(thermal_diag, first[:, 3:, 3:]), lower=True)
        indices = np.arange(n)
        mixed = np.zeros((n, d-3, n, 3))
        mixed[indices, :, indices, :] = diagonal[:, 3:, :3]
        mixed[indices[1:], :, indices[:-1], :] = first[:, 3:, :3]
        mixed[indices[:-1], :, indices[1:], :] = first[:, :3, 3:].transpose(0, 2, 1)
        mixed = mixed.reshape(n*(d-3), n*3)
        thermal_info = np.c_[mixed, absolute_rhs[:, 3:].ravel()]
        eliminated = mixed.T @ cho_solve_banded((thermal_factor, True), thermal_info)
        obs = -eliminated[:, :-1]
        obs_rhs = absolute_rhs[:, :3] - eliminated[:, -1].reshape(n, 3)
        obs = obs.reshape(n, 3, n, 3)
        obs[indices, :, indices, :] += diagonal[:, :3, :3]
        obs[indices[1:], :, indices[:-1], :] += first[:, :3, :3]
        obs[indices[:-1], :, indices[1:], :] += first[:, :3, :3].transpose(0, 2, 1)
        identity = np.eye(n*3)
        # Keep the short-range terms of the thermal Schur complement. Thermal
        # correlations here decay rapidly because observations have fresh noise.
        packed = np.zeros((24, n*3))
        full = obs.reshape(n*3, n*3)
        for lag in range(len(packed)):
            packed[lag, :n*3-lag] = np.diag(full, -lag)
''' + s[b:]
a=s.index('            diag, lower = obs_diag')
b=s.index('            cov =',a)
s=s[:a]+'''            diag = np.zeros((n, 3, 3))
            lower = np.zeros((n-1, 3, 3))
            second = np.zeros((n-2, 3, 3))
            rhs = obs_rhs.copy()
            self.add(np.zeros((n, 3)), diag, lower, second, rhs)
            precision = packed.copy()
            precision[:9] += banded(diag, lower, second)
            factor = cholesky_banded(precision, lower=True)
''' + s[b:]
a=s.index('            # Recenter the likelihood')
b=s.index('        second = np.zeros((max',a)
s=s[:a]+'''            dynamics.learn(x, diag, first, rhs)
'''+s[b:]
p.write_text(s)
PY
# Step 26
python3 - <<'PY'
from pathlib import Path
p=Path('trajectory_fit.py')
s=p.read_text().replace('cholesky_banded, cho_solve_banded, solveh_banded','cholesky_banded, cho_factor, cho_solve, cho_solve_banded, solveh_banded')
s=s.replace('from scipy.spatial.transform import Rotation','from scipy.optimize import LinearConstraint, minimize\nfrom scipy.spatial.transform import Rotation')
s=s.replace('        self.template[valid] = template[valid]','''        self.template[valid] = template[valid]
        for c in range(4):
            spacing = np.linalg.norm(self.template[c, i] - self.template[c, j], axis=-1)
            bond = np.linalg.norm(np.diff(self.template[c], axis=0), axis=-1)
            lower = 3.00001 / max(spacing.min(), 1e-12)
            upper = 4.18999 / max(bond.max(), 1e-12)
            if lower <= upper:
                self.template[c] *= np.clip(1., lower, upper)
            else:
                a = np.arange(13)
                ideal = np.column_stack((2.28*np.cos(1.745*a),
                                         2.28*np.sin(1.745*a), 1.51*a))
                ideal -= ideal.mean(axis=0)
                self.template[c] = ideal @ rotation_fit(ideal, self.template[c])''')
a=s.index('        # Keep the short-range terms')
b=s.index('        windows =',a)
s=s[:a]+'''        obs = obs.reshape(n*3, n*3)
        obs = (obs + obs.T) * .5
''' + s[b:]
a=s.index('            precision = packed.copy()')
b=s.index('            join =',a)
s=s[:a]+'''            precision = obs.copy().reshape(n, 3, n, 3)
            precision[indices, :, indices, :] += diag
            precision[indices[1:], :, indices[:-1], :] += lower
            precision[indices[:-1], :, indices[1:], :] += lower.transpose(0, 2, 1)
            precision[indices[2:], :, indices[:-2], :] += second
            precision[indices[:-2], :, indices[2:], :] += second.transpose(0, 2, 1)
            factor = cho_factor(precision.reshape(n*3, n*3), lower=True)
            cov = cho_solve(factor, identity)
            q = cho_solve(factor, rhs.ravel()).reshape(n, 3)
''' + s[b:]
a=s.index('def repair_contacts(')
b=s.index('\n\ndef reconstruct(',a)
s=s[:a]+'''def repair_contacts(frames):
    """Apply minimum-displacement rigid translations to separate overlaps."""
    frames = frames.copy().reshape(-1, 4, 13, 3)
    a, b = np.triu_indices(4, 1)
    target = 3.00002
    for frame in frames:
        original = frame.copy()
        displacement = np.zeros(12)
        for _ in range(8):
            difference = frame[a, :, None] - frame[b, None, :]
            distances = np.linalg.norm(difference, axis=-1)
            if distances.min() >= 3.000001:
                break
            # Linear lower bounds on pair distances from their current
            # separation vectors. Retain nearby constraints to prevent swaps.
            p, i, j = np.where(distances < target + .20)
            relative = difference[p, i, j]
            length = distances[p, i, j]
            direction = relative / np.maximum(length[:, None], 1e-10)
            direction[length < 1e-10] = np.array([1., 0., 0.])
            limits = np.zeros((len(p), 4, 3))
            limits[np.arange(len(p)), a[p]] = direction
            limits[np.arange(len(p)), b[p]] = -direction
            limits = limits.reshape(-1, 12)
            bound = target - length + limits @ displacement
            result = minimize(lambda u: .5 * (u @ u), displacement, jac=lambda u: u,
                              constraints=[LinearConstraint(limits, bound, np.inf)],
                              method='SLSQP', options={'ftol': 1e-10, 'maxiter': 25})
            if not result.success and np.min(limits @ result.x - bound) < -1e-6:
                break
            displacement = result.x
            frame[:] = original + displacement.reshape(4, 1, 3)
        if any(cdist(frame[i], frame[j]).min() < 3.000001 for i, j in zip(a, b)):
            # Disjoint projected intervals guarantee separation when the local
            # constraints are infeasible for deeply interpenetrating helices.
            centers = frame.mean(axis=1)
            axis = np.linalg.svd(centers-centers.mean(axis=0))[2][0]
            order = np.argsort(centers @ axis)
            for i, j in zip(order[:-1], order[1:]):
                gap = (frame[j] @ axis).min() - (frame[i] @ axis).max()
                frame[j] += max(0, target - gap) * axis
    return frames.reshape(-1, 52, 3)
''' + s[b:]
s=s.replace('    seen = mask[:, None, :, None]','    deviation = np.maximum(deviation, .015)\n    seen = mask[:, None, :, None]')
p.write_text(s)
PY
# Step 37
python3 - <<'PY'
from pathlib import Path
p=Path('trajectory_fit.py')
s=p.read_text().replace('        self.scales = None','        self.scales = None\n        self.drive = 0.')
s=s.replace('        residual = sum(x[i:i+n-2, :3] @ model[i].T for i in range(3))','        residual = sum(x[i:i+n-2, :3] @ model[i].T for i in range(3)) - self.drive')
a=s.index('        regularizer = np.diag')
b=s.index('        for _ in range(12):',a)
s=s[:a]+'''        time = np.linspace(0, 1, n-2)
        bumps = np.exp(-.5 * ((time[:, None] - np.linspace(0, 1, 6)) / .11)**2)
        bumps -= bumps.mean(axis=0)
        forcing = np.column_stack((np.ones(n-2), bumps))
        regularizer = np.diag(np.r_[np.full(6, .60), .7, np.full(6, 38.)])
        nominal = np.vstack((np.eye(3)*-.68, np.eye(3)*1.60, np.zeros((7, 3))))
''' + s[b:]
a=s.index('            weighted =')
b=s.index('            # Bound',a)
s=s[:a]+'''            weighted = (moment * self.scales[:, None, None]).sum(axis=0)
            weighted_forcing = self.scales[:, None] * forcing
            mixed_forcing = join.T @ weighted_forcing
            regressor = np.block([[weighted[:6, :6], mixed_forcing[:6]],
                                  [mixed_forcing[:6].T, forcing.T @ weighted_forcing]])
            response = np.vstack((weighted[:6, 6:], mixed_forcing[6:].T))
            fitted = np.linalg.solve(regressor + regularizer, response + regularizer @ nominal)
            coeff = fitted[:6]
            self.drive = forcing @ fitted[6:]
''' + s[b:]
s=s.replace('            error = innovation.T @ moment @ innovation','''            residual = join @ innovation
            error = (innovation.T @ moment @ innovation
                     - residual[..., None] * self.drive[:, None, :]
                     - self.drive[..., None] * residual[:, None, :]
                     + self.drive[..., None] * self.drive[:, None, :])''')
p.write_text(s)
PY
# Step 40
sed -i 's/\.47 if iteration == 0 else \.20/.47 if iteration == 0 else (.20 if iteration < 9 else .12)/' trajectory_fit.py
# Step 48
python3 - <<'PY'
from pathlib import Path
p=Path('trajectory_fit.py')
s=p.read_text()
a=s.index('    weight = count / (deviation.reshape',s.index('def initial_pose'))
b=s.index('    err = observations -',a)
s=s[:a]+'''    scale = deviation.reshape(len(seen), 2, 1, 1, 1)**2 + .35
    weight = count / scale
    for _ in range(4):
        denom = np.maximum(weight.sum(axis=-2, keepdims=True), 1e-9)
        mc = model - (model * weight).sum(axis=-2, keepdims=True) / denom
        oc = obs - (obs * weight).sum(axis=-2, keepdims=True) / denom
        a = (mc * weight).reshape(len(seen), -1, 3)
        b = oc.reshape(len(seen), -1, 3)
        rotation = rotation_fit(a, b).transpose(0, 2, 1)
        residual = oc - mc @ rotation[:, None, None].transpose(0, 1, 2, 4, 3)
        radius = np.linalg.norm(residual, axis=-1, keepdims=True) / np.sqrt(scale)
        weight = count / scale * np.minimum(1, 2.7 / np.maximum(radius, 1e-8))
''' + s[b:]
s=s.replace('''            order = np.argsort(centers @ axis)
            for i, j in zip(order[:-1], order[1:]):
                gap = (frame[j] @ axis).min() - (frame[i] @ axis).max()
                frame[j] += max(0, target - gap) * axis''','''            outward = centers - centers.mean(axis=0)
            for factor in (.04, .08, .15, .25, .40, .65, 1., 1.5, 2.5):
                candidate = frame + factor * outward[:, None]
                if all(cdist(candidate[i], candidate[j]).min() >= target for i, j in zip(a, b)):
                    frame[:] = candidate
                    break
            else:
                order = np.argsort(centers @ axis)
                for i, j in zip(order[:-1], order[1:]):
                    gap = (frame[j] @ axis).min() - (frame[i] @ axis).max()
                    frame[j] += max(0, target - gap) * axis''')
p.write_text(s)
PY
