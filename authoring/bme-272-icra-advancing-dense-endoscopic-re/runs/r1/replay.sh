cat > tracking.py <<'PY'
"""Joint rigid tracking with photometric and stereo calibration nuisance variables."""

from types import SimpleNamespace

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation
from threadpoolctl import threadpool_limits


def _rays(uv, K):
    return np.column_stack(((uv - K[:2, 2]) / K.diagonal()[:2], np.ones(len(uv))))


def _project(points, K):
    return points[:, :2] / np.maximum(points[:, 2:], 1e-6) * K.diagonal()[:2] + K[:2, 2]


def _inside(uv, shape):
    h, w = shape
    return ((uv[:, 0] >= 0) & (uv[:, 0] <= w - 1) &
            (uv[:, 1] >= 0) & (uv[:, 1] <= h - 1))


def _cubic_axis(x, size):
    """Cardinal cubic interpolation, with one-sided slopes at the image edge."""
    base = np.clip(np.floor(x).astype(int), 0, size - 2)
    t = x - base
    t2 = t * t
    t3 = t2 * t
    weights = np.column_stack((-.5*t + t2 - .5*t3, 1 - 2.5*t2 + 1.5*t3,
                               .5*t + 2*t2 - 1.5*t3, -.5*t2 + .5*t3))
    deriv = np.column_stack((-.5 + 2*t - 1.5*t2, -5*t + 4.5*t2,
                             .5 + 4*t - 4.5*t2, -t + 1.5*t2))
    low = base == 0
    high = base == size - 2
    for a in (weights, deriv):
        a[low, 1] += 2 * a[low, 0]
        a[low, 2] -= a[low, 0]
        a[low, 0] = 0
        a[high, 2] += 2 * a[high, 3]
        a[high, 1] -= a[high, 3]
        a[high, 3] = 0
    indices = np.clip(base[:, None] + np.arange(-1, 3), 0, size - 1)
    return indices, weights, deriv


def _stencil(uv, shape, gradients=True):
    h, w = shape
    x, a, da = _cubic_axis(uv[:, 0], w)
    y, b, db = _cubic_axis(uv[:, 1], h)
    ids = (y[:, :, None] * w + x[:, None, :]).reshape(-1, 16)
    weights = (b[:, :, None] * a[:, None, :]).reshape(-1, 16)
    if not gradients:
        return ids, weights
    dx = (b[:, :, None] * da[:, None, :]).reshape(-1, 16)
    dy = (db[:, :, None] * a[:, None, :]).reshape(-1, 16)
    return ids, weights, dx, dy


def _design(ids, values, size):
    return sparse.csr_matrix((values.ravel(), ids.ravel(),
                              np.arange(len(ids) + 1) * ids.shape[1]),
                             shape=(len(ids), size))


def _penalty(shape, order):
    """Sum squared finite differences of the given order, including mixed terms."""
    def diff(size, degree):
        coefficients = ([1], [-1, 1], [1, -2, 1], [-1, 3, -3, 1])[degree]
        return sparse.diags(coefficients, np.arange(degree + 1),
                            shape=(size - degree, size), format='csr')

    h, w = shape
    total = sparse.csr_matrix((h*w, h*w))
    for i, weight in enumerate(([1, 2, 1], [1, 3, 3, 1])[order - 2]):
        op = sparse.kron(diff(h, i), diff(w, order - i), format='csr')
        total += weight * (op.T @ op)
    return total.tocsc()


def _noise(residual, floor):
    return max(floor, 1.4826 * np.median(np.abs(residual - np.median(residual))))


def _initial_depth(raw, penalty):
    valid = (raw > 12) & (raw < 85)
    if not valid.any():
        return np.full(raw.size, 40.), .2
    nearest = ndimage.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    start = ndimage.median_filter(raw[tuple(nearest)], size=3).ravel()
    mask = valid.ravel()
    z = raw.ravel()
    depth = start
    for limit in (.65, .4, .3):
        weight = mask / (1 + ((z - depth) / limit)**4)
        system = penalty * 3 + sparse.diags(weight + 1e-5, format='csc')
        depth = splu(system).solve(weight * z + 1e-5 * start)
        depth = np.clip(depth, 18, 65)
    return depth, _noise((z - depth)[mask], .035)


def _robust_consensus(values, available, cutoff):
    """Fit diffuse RGB with a clipped influence for additive and other outliers."""
    masked = np.where(available[..., None], values, np.inf)
    ordered = np.sort(masked, axis=0)
    rank = np.maximum(0, (available.sum(axis=0) - 1) // 2)
    center = ordered[rank, np.arange(values.shape[1])]
    center = np.where(np.isfinite(center), center, values[0])
    for _ in range(3):
        distance = np.sqrt(np.mean((values - center)**2, axis=2))
        weight = available / (1 + (distance / cutoff)**4)
        center = (np.sum(weight[..., None] * values, axis=0) +
                  1e-10 * center) / (weight.sum(axis=0)[:, None] + 1e-10)
    return center, weight


def _photometry(model, poses, depth, exposure, cutoff):
    """Linearize RGB alignment and eliminate the diffuse color at each anchor ray."""
    n = len(depth)
    channels = 3
    frames = len(poses)
    width = model.block * (frames - 1)
    values = np.zeros((frames, n, channels))
    seen = np.zeros((frames, n), dtype=bool)
    values[0] = model.rgb[0]
    seen[0] = True
    depth_jac = np.zeros_like(values)
    rows = []
    world = model.rays * depth[:, None]
    for i in range(1, frames):
        rot, shift = poses[i, :3, :3], poses[i, :3, 3]
        p = world @ rot.T + shift
        uv = _project(p, model.K)
        keep = _inside(uv, model.shape) & (p[:, 2] > 0)
        ids, weight, dx, dy = _stencil(uv[keep], model.shape)
        samples = model.rgb[i, ids]
        gain, black = exposure[i]
        color = np.einsum('ij,ijc->ic', weight, samples)
        values[i, keep] = (color - black) / gain
        seen[i, keep] = True
        gradients = np.stack((np.einsum('ij,ijc->ic', dx, samples),
                              np.einsum('ij,ijc->ic', dy, samples)), axis=2)
        grad_xy = gradients * (model.focal / p[keep, 2:])[:, None, :]
        grad_z = -np.einsum('nci,ni->nc', grad_xy, p[keep, :2] / p[keep, 2:])
        grad = np.concatenate((grad_xy, grad_z[..., None]), axis=2) / gain
        dr = np.cross(p[keep, None, :], grad) / model.distance
        depth_jac[i, keep] = np.einsum('nci,ni->nc', grad, model.rays[keep] @ rot.T)
        jac = np.concatenate((grad, dr, -values[i, keep, :, None] / gain,
                              np.full((len(ids), 3, 1), -1 / gain)), axis=2)
        rows.append((keep, jac))

    center, weights = _robust_consensus(values, seen, cutoff)
    weights /= model.color_sigma**2
    total = np.maximum(weights.sum(axis=0), 1e-8)
    residual = values - center
    residual -= np.sum(weights[..., None] * residual, axis=0) / total[:, None]
    depth_jac -= np.sum(weights[..., None] * depth_jac, axis=0) / total[:, None]
    average_jac = np.zeros((n, 3, width))
    hessian = np.zeros((width, width))
    cross = np.zeros((n, width))
    rhs = np.zeros(width)
    for i, (keep, jac) in enumerate(rows, 1):
        sl = slice((i - 1) * model.block, (i - 1) * model.block + 8)
        weighted = weights[i, keep, None, None] * jac
        average_jac[keep, :, sl] = weighted
        hessian[sl, sl] = weighted.reshape(-1, 8).T @ jac.reshape(-1, 8)
        cross[keep, sl] = np.einsum('nci,nc->ni', weighted, depth_jac[i, keep])
        rhs[sl] = -weighted.reshape(-1, 8).T @ residual[i, keep].ravel()
    avg = average_jac.reshape(n*3, width)
    hessian -= avg.T @ (avg / np.repeat(total, 3)[:, None])
    return (np.sum(weights[..., None] * depth_jac**2, axis=(0, 2)),
            -np.sum(weights[..., None] * depth_jac * residual, axis=(0, 2)),
            hessian, cross, rhs)


def _depth_terms(model, poses, depth, calibration, cutoff):
    """Compare each measured 3D sample to the current anchor surface."""
    for i, (rays, measured, basis, indices) in enumerate(model.stereo):
        if not len(measured):
            continue
        if i == 0:
            residual = measured - depth[indices]
            design = _design(indices[:, None], -np.ones((len(indices), 1)), len(depth))
            jac = None
        else:
            z = 1 / np.maximum(1 / measured + basis @ calibration[i] / model.distance**2, 1 / 95.)
            cam = rays * z[:, None]
            R, t = poses[i, :3, :3], poses[i, :3, 3]
            p = (cam - t) @ R
            uv = _project(p, model.K)
            keep = _inside(uv, model.shape) & (p[:, 2] > 0)
            p, uv, cam = p[keep], uv[keep], cam[keep]
            ids, values, dx, dy = _stencil(uv, model.shape)
            local = depth[ids]
            residual = p[:, 2] - np.sum(values * local, axis=1)
            grad_xy = -np.column_stack((np.sum(dx * local, axis=1), np.sum(dy * local, axis=1)))
            grad_xy *= model.focal / p[:, 2:]
            grad_z = 1 - np.sum(grad_xy * p[:, :2] / p[:, 2:], axis=1)
            grad = np.column_stack((grad_xy, grad_z)) @ R.T
            dp = np.sum(grad * rays[keep], axis=1) * (-z[keep]**2 / model.distance**2)
            zeros = np.zeros((len(p), 2))
            jac = np.column_stack((-grad, -np.cross(cam, grad) / model.distance,
                                   zeros, dp[:, None] * basis[keep]))
            design = _design(ids, -values, len(depth))
        if len(residual):
            sigma = model.depth_sigma if i == 0 else _noise(residual, model.depth_sigma * .85)
            # Gross stereo failures get negligible leverage even in the first pass.
            weight = (1 + (residual / max(cutoff, 3*sigma))**4)**-1 / sigma**2
            yield i, design, jac, residual, weight


def _step(model, poses, depth, exposure, calibration, color_cutoff, depth_cutoff, smooth):
    diagonal, depth_rhs, normal, cross, rhs = _photometry(model, poses, depth, exposure, color_cutoff)
    penalty = model.penalty * (smooth / model.depth_sigma**2)
    system = penalty + sparse.diags(diagonal + .03, format='csc')
    depth_rhs -= penalty @ depth
    for i, design, jac, residual, weight in _depth_terms(model, poses, depth, calibration, depth_cutoff):
        weighted_design = design.multiply(weight[:, None]).tocsr()
        system += (design.T @ weighted_design).tocsc()
        depth_rhs -= weighted_design.T @ residual
        if i:
            block = slice((i - 1)*model.block, i*model.block)
            cross[:, block] += weighted_design.T @ jac
            weighted = jac.T * weight
            normal[block, block] += weighted @ jac
            rhs[block] -= weighted @ residual
    factor = splu(system)
    solved = factor.solve(np.column_stack((depth_rhs, cross)))
    reduced = normal - cross.T @ solved[:, 1:]
    reduced = (reduced + reduced.T) * .5
    reduced.flat[::len(rhs)+1] += .7 + 0.00003 * np.maximum(reduced.diagonal(), 0)
    # Weak shrinkage only for the quadratic calibration coefficients.
    reg = np.tile(np.r_[np.zeros(11), .35, .35, .35], len(poses) - 1)
    current = np.zeros((len(poses) - 1, model.block))
    current[:, 8:] = calibration[1:]
    reduced.flat[::len(rhs)+1] += reg
    step = np.linalg.solve(reduced, rhs - cross.T @ solved[:, 0] - reg * current.ravel())
    fields = step.reshape(-1, model.block)
    change = solved[:, 0] - solved[:, 1:] @ step
    damping = min(1., 1.5 / max(1e-9, np.max(np.linalg.norm(fields[:, :6], axis=1))),
                  .15 / max(1e-9, np.abs(fields[:, 6:8]).max()),
                  2. / max(1e-9, np.abs(change).max()))
    fields *= damping
    delta_R = Rotation.from_rotvec(fields[:, 3:6] / model.distance).as_matrix()
    poses[1:, :3, 3] = np.einsum('nij,nj->ni', delta_R, poses[1:, :3, 3]) + fields[:, :3]
    poses[1:, :3, :3] = delta_R @ poses[1:, :3, :3]
    exposure[1:] += fields[:, 6:8]
    exposure[1:, 0] = np.clip(exposure[1:, 0], .3, 3.)
    exposure[1:, 1] = np.clip(exposure[1:, 1], -.5, .5)
    calibration[1:] += fields[:, 8:]
    depth[:] = np.clip(depth + damping * change, 18, 65)


def _prepare(cloud, K):
    shape = cloud.shape[1:3]
    y, x = np.indices(shape)
    uv = np.column_stack((x.ravel(), y.ravel()))
    rays = _rays(uv, K)
    x = 2*x.ravel() / (shape[1] - 1) - 1
    y = 2*y.ravel() / (shape[0] - 1) - 1
    basis = np.column_stack((np.ones_like(x), x, y, x*x - 1/3, x*y, y*y - 1/3))
    raw = cloud[..., 2].astype(float)
    penalty = _penalty(shape, 3)
    depth, depth_sigma = _initial_depth(raw[0], penalty)
    stereo = []
    for frame in raw:
        good = (frame.ravel() > 12) & (frame.ravel() < 85)
        stereo.append((rays[good], frame.ravel()[good], basis[good], np.flatnonzero(good)))
    rgb = cloud[..., 3:].reshape(len(cloud), -1, 3).astype(float)
    # Estimate the photometric noise floor from fine spatial differences.
    fine = ndimage.gaussian_filter(cloud[0, ..., 3:], (.8, .8, 0)) - cloud[0, ..., 3:]
    color_sigma = np.clip(_noise(fine, .0045) * 1.6, .007, .025)
    model = SimpleNamespace(K=K, focal=K.diagonal()[:2], shape=shape, depth_sigma=depth_sigma,
                            color_sigma=color_sigma, penalty=penalty, stereo=stereo,
                            rgb=rgb, rays=rays, distance=np.median(depth), block=14)
    return model, depth


def track(cloud, normals, scale2, K, prior):
    """Return the refined world-to-camera trajectory and burst-local map state."""
    with threadpool_limits(limits=1, user_api='blas'):
        model, depth = _prepare(cloud, K)
        poses = np.tile(np.eye(4), (len(cloud), 1, 1))
        poses[1:, :3, :3] = Rotation.from_matrix(prior[1:, :3, :3]).as_matrix()
        poses[1:, :3, 3] = prior[1:, :3, 3]
        exposure = np.tile([1., 0.], (len(cloud), 1))
        calibration = np.zeros((len(cloud), 6))
        schedule = [(c, z, s) for c, z, s, count in
                    ((.15, 2., 6., 3), (.065, .85, 8., 3), (.034, .42, 10., 4),
                     (max(.018, 2.5 * model.color_sigma), .23, 12., 6))
                    for _ in range(count)]
        for color_cutoff, depth_cutoff, smooth in schedule:
            _step(model, poses, depth, exposure, calibration, color_cutoff, depth_cutoff, smooth)
        return poses, (model, depth, exposure, calibration)
PY
cat > mapping.py <<'PY'
"""Dense anchor-view reconstruction from the calibrated burst."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from tracking import (_design, _inside, _penalty, _project, _robust_consensus,
                      _stencil)


def _surface_coordinates(model, pose, depth):
    """Intersect each camera pixel ray with the reconstructed depth field."""
    rotation, translation = pose[:3, :3], pose[:3, 3]
    direction = model.rays @ rotation
    center = -translation @ rotation
    z = (model.distance - center[2]) / np.maximum(direction[:, 2], .1)
    h, w = model.shape
    for _ in range(7):
        points = center + direction * z[:, None]
        uv = _project(points, model.K)
        lookup = np.clip(uv, (0, 0), (w - 1, h - 1))
        ids, weights, dx, dy = _stencil(lookup, model.shape)
        values = depth[ids]
        residual = points[:, 2] - np.sum(weights * values, axis=1)
        grad = np.column_stack((np.sum(dx * values, axis=1), np.sum(dy * values, axis=1)))
        grad *= (lookup == uv)
        slope_uv = (direction[:, :2] -
                    points[:, :2] / points[:, 2:] * direction[:, 2:]) * model.focal / points[:, 2:]
        slope = direction[:, 2] - np.sum(grad * slope_uv, axis=1)
        slope = np.where(np.abs(slope) > .2, slope, .2)
        z = np.clip(z - np.clip(residual / slope, -10., 10.), 10., 90.)
    points = center + direction * z[:, None]
    return _project(points, model.K)


def _diffuse_color(model, poses, depth, exposure):
    """Fit a single diffuse image directly to the camera's native pixel samples."""
    n = len(depth)
    values = np.empty_like(model.rgb)
    available = np.zeros((len(poses), n), dtype=bool)
    values[0] = model.rgb[0]
    available[0] = True
    world = model.rays * depth[:, None]
    designs = [sparse.eye(n, format='csr')]
    samples = [model.rgb[0]]
    for i, pose in enumerate(poses[1:], 1):
        gain, black = exposure[i]
        rgb = (model.rgb[i] - black) / gain
        forward = _project(world @ pose[:3, :3].T + pose[:3, 3], model.K)
        keep = _inside(forward, model.shape)
        ids, weights = _stencil(forward[keep], model.shape, gradients=False)
        available[i] = keep
        values[i] = 0
        values[i, keep] = np.einsum('ij,ijc->ic', weights, rgb[ids])
        inverse = _surface_coordinates(model, pose, depth)
        keep = _inside(inverse, model.shape)
        ids, weights = _stencil(inverse[keep], model.shape, gradients=False)
        designs.append(_design(ids, weights, n))
        samples.append(rgb[keep])

    cutoff = max(.018, 2.5 * model.color_sigma)
    color, _ = _robust_consensus(values, available, cutoff)
    design = sparse.vstack(designs, format='csr')
    samples = np.concatenate(samples)
    penalty = _penalty(model.shape, 2) * .075 + sparse.eye(n, format='csc') * .0001
    for factor in (1.5, 1., .8, .8, .8):
        residual = samples - design @ color
        distance = np.sqrt(np.mean(residual**2, axis=1))
        weight = 1 / (1 + (distance / (factor * cutoff))**4)
        weighted = design.multiply(weight[:, None]).tocsr()
        system = (design.T @ weighted).tocsc() + penalty
        color = np.clip(splu(system).solve(weighted.T @ samples), 0., 1.)
    return color.reshape(*model.shape, 3)


def update(cloud, normals, scale2, K, poses, state):
    """Return the rigid trajectory and a complete metric-depth and diffuse map."""
    model, depth, exposure, _ = state
    with threadpool_limits(limits=1, user_api='blas'):
        poses = poses.copy()
        poses[:, :3, 3] = np.clip(poses[:, :3, 3], -10., 10.)
        rgb = _diffuse_color(model, poses, depth, exposure)
    return poses, depth.reshape(model.shape), rgb
PY
python3 - <<'PY'
p='tracking.py'
s=open(p).read().replace("shape=(size - degree, size), format='csr')","shape=(size - degree, size), format='csr', dtype=float)").replace('color_cutoff, depth_cutoff, smooth):\n    diagonal, depth_rhs, normal, cross, rhs = _photometry(model, poses, depth, exposure, color_cutoff)','color_cutoff, depth_cutoff, smooth, native=None):\n    if native is None:\n        diagonal, depth_rhs, normal, cross, rhs = _photometry(model, poses, depth, exposure, color_cutoff)\n    else:\n        normal, rhs, apply_color = native\n        diagonal = np.zeros_like(depth)\n        depth_rhs = np.zeros_like(depth)\n        cross = np.zeros((len(depth), len(rhs)))').replace('(.034, .42, 10., 4),\n                     (max(.018, 2.5 * model.color_sigma), .23, 12., 6)', '(.034, .42, 10., 3),\n                     (max(.018, 2.5 * model.color_sigma), .23, 12., 2)').replace('        weighted_design = design.multiply(weight[:, None]).tocsr()', '        weighted_design = design.multiply(weight[:, None]).tocsr()').replace('    depth[:] = np.clip(depth + damping * change, 18, 65)','    depth[:] = np.clip(depth + damping * change, 18, 65)\n    if native is not None:\n        apply_color(step, damping)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='mapping.py'
s=open(p).read().replace('from tracking import (_design, _inside, _penalty, _project, _robust_consensus,\n                      _stencil)','from tracking import (_design, _inside, _penalty, _project, _robust_consensus,\n                      _step, _stencil)')
s=s.replace('def _surface_coordinates(model, pose, depth):','def _surface_coordinates(model, pose, depth, details=False):').replace('for _ in range(7):','for _ in range(5):').replace('    return _project(points, model.K)','    uv = _project(points, model.K)\n    if details:\n        return uv, points, direction, z\n    return uv')
loc=s.index('\ndef update(')
s=s[:loc]+'''
def _native_photometry(model, poses, depth, exposure, color, penalty, cutoff):
    """Profile out diffuse color while aligning native camera samples."""
    n = len(depth)
    count = (len(poses) - 1) * model.block
    scale = max(.005, model.color_sigma * .62)
    normal = np.zeros((count, count))
    cross = np.zeros((3, n, count))
    rhs = np.zeros(count)
    color_rhs = -(penalty @ color)
    system = penalty.copy()
    for i, pose in enumerate(poses):
        gain, black = exposure[i]
        if i == 0:
            residual = color - model.rgb[0]
        else:
            uv, points, direction, z = _surface_coordinates(model, pose, depth, details=True)
            keep = _inside(uv, model.shape)
            points, direction = points[keep], direction[keep]
            ids, a, dx, dy = _stencil(uv[keep], model.shape)
            design = _design(ids, a, n)
            local = color[ids]
            observed = (model.rgb[i, keep] - black) / gain
            residual = np.einsum('ij,ijc->ic', a, local) - observed
            dxy = np.stack((np.einsum('ij,ijc->ic', dx, local),
                            np.einsum('ij,ijc->ic', dy, local)), axis=2)
            factor = model.focal / points[:, 2:]
            dxy *= factor[:, None, :]
            ratio = points[:, :2] / points[:, 2:]
            grad = np.concatenate((dxy, -np.einsum('nci,ni->nc', dxy, ratio)[..., None]), axis=2)
            local_depth = depth[ids]
            d_depth = -np.column_stack((np.sum(dx * local_depth, axis=1),
                                        np.sum(dy * local_depth, axis=1))) * factor
            surface = np.column_stack((d_depth, 1 - np.sum(d_depth * ratio, axis=1)))
            den = np.sum(surface * direction, axis=1)
            scale_ray = np.einsum('nci,ni->nc', grad, direction) / np.maximum(den[:, None], .18)
            grad = -(grad - scale_ray[..., None] * surface[:, None, :]) @ pose[:3, :3].T
            cam = model.rays[keep] * z[keep, None]
            dr = np.cross(cam[:, None, :], grad) / model.distance
            jac = np.concatenate((grad, dr, observed[..., None] / gain,
                                  np.full((len(cam), 3, 1), 1 / gain)), axis=2)
        distance = np.mean(residual**2, axis=1)
        weight = 1 / (1 + (distance / cutoff**2)**2)
        if i == 0:
            system += sparse.diags(weight, format='csc')
            color_rhs -= weight[:, None] * residual
            continue
        weighted_design = design.multiply(weight[:, None]).tocsr()
        system += (design.T @ weighted_design).tocsc()
        color_rhs -= weighted_design.T @ residual
        sl = slice((i-1)*model.block, (i-1)*model.block + 8)
        weighted_jac = weight[:, None, None] * jac
        normal[sl, sl] = weighted_jac.reshape(-1, 8).T @ jac.reshape(-1, 8)
        rhs[sl] = -weighted_jac.reshape(-1, 8).T @ residual.ravel()
        for channel in range(3):
            cross[channel, :, sl] = weighted_design.T @ jac[:, channel]

    # The three channels share interpolation and robustness weights.
    active = np.flatnonzero(np.any(cross, axis=(0, 1)))
    columns = cross[:, :, active]
    factor = splu(system)
    delta_color = factor.solve(color_rhs)
    solved = np.stack([factor.solve(col) for col in columns])
    normal[np.ix_(active, active)] -= np.einsum('cni,cnj->ij', columns, solved, optimize=True)
    rhs[active] -= np.einsum('cni,nc->i', columns, delta_color, optimize=True)

    def apply_color(step, damping):
        change = delta_color - np.einsum('cni,i->nc', solved, step[active])
        color[:] = np.clip(color + damping * change, 0, 1)

    return normal / scale**2, rhs / scale**2, apply_color

''' + s[loc:]
s=s.replace('model, depth, exposure, _ = state','model, depth, exposure, calibration = state').replace('        rgb = _diffuse_color(model, poses, depth, exposure)','''        rgb = _diffuse_color(model, poses, depth, exposure).reshape(-1, 3)
        penalty = _penalty(model.shape, 2) * .025 + sparse.eye(len(depth), format='csc') * .0001
        for i in range(7):
            cutoff = max(.010, model.color_sigma * (1.8 if i < 2 else 1.15))
            terms = _native_photometry(model, poses, depth, exposure, rgb, penalty, cutoff)
            _step(model, poses, depth, exposure, calibration, cutoff, .21, 12., native=terms)
        poses[:, :3, 3] = np.clip(poses[:, :3, 3], -10., 10.)
        rgb = rgb.reshape(*model.shape, 3)''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='tracking.py';s=open(p).read().replace('    fields *= damping','    fields = fields * damping').replace('((.15, 2., 6., 3), (.065, .85, 8., 3), (.034, .42, 10., 3),','((.15, 2., 6., 2), (.065, .85, 8., 3), (.034, .42, 10., 2),')
open(p,'w').write(s)
p='mapping.py';s=open(p).read().replace('for _ in range(5):','for _ in range(3):')
s=s.replace('    scale = max(.005, model.color_sigma * .62)','''    scale = max(.0045, model.color_sigma * .52)
    # RGB residuals share a luminance direction where additive glare concentrates.
    # Give chromatic variation more leverage in this refinement.
    metric = np.eye(3) - np.full((3, 3), .65 / 3)''')
s=s.replace('        distance = np.mean(residual**2, axis=1)\n        weight = 1 / (1 + (distance / cutoff**2)**2)','''        distance = np.mean(residual**2, axis=1)
        luminance = np.mean(residual, axis=1)
        positive_glare = (np.maximum(-luminance - .003, 0) / (cutoff * .8))**4
        weight = 1 / (1 + (distance / cutoff**2)**2 + positive_glare)''')
s=s.replace('        weighted_jac = weight[:, None, None] * jac','        weighted_jac = weight[:, None, None] * (metric @ jac)')
s=s.replace('    normal[np.ix_(active, active)] -= np.einsum(\'cni,cnj->ij\', columns, solved, optimize=True)\n    rhs[active] -= np.einsum(\'cni,nc->i\', columns, delta_color, optimize=True)', '''    metric_solved = (metric @ solved.reshape(3, -1)).reshape(solved.shape)
    normal[np.ix_(active, active)] -= np.einsum('cni,cnj->ij', columns, metric_solved, optimize=True)
    rhs[active] -= np.einsum('cni,nc->i', columns, delta_color @ metric, optimize=True)''')
s=s.replace('for i in range(7):','for i in range(6):').replace('max(.010, model.color_sigma * (1.8 if i < 2 else 1.15))','max(.009, model.color_sigma * (1.65 if i < 2 else 1.03))')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='tracking.py';s=open(p).read();s=s.replace('    center, weights = _robust_consensus(values, seen, cutoff)\n    weights /= model.color_sigma**2','''    center, weights = _robust_consensus(values, seen, cutoff)
    weights /= model.color_sigma**2
    # Square root of a color metric with reduced sensitivity to achromatic glints.
    metric_root = np.eye(3) - np.full((3, 3), .48 / 3)
    values = values @ metric_root
    center = center @ metric_root
    depth_jac = depth_jac @ metric_root''').replace('        weighted = weights[i, keep, None, None] * jac','        jac = metric_root @ jac\n        weighted = weights[i, keep, None, None] * jac')
open(p,'w').write(s)
PY
sed -i "s/splu(system)/splu(system, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0)/g" tracking.py mapping.py
sed -i 's/for i in range(6):/for i in range(11):/' mapping.py
cp mapping.py ./mapping_mmd.py
python3 - <<'PY'
s=open('mapping.py').read()
s=s.replace('scale = max(.0045, model.color_sigma * .52)','scale = max(.010, model.color_sigma * 1.3)')
s=s.replace('metric = np.eye(3) - np.full((3, 3), .65 / 3)','metric = np.eye(3) - np.full((3, 3), .35 / 3)')
s=s.replace('    positive_glare =', '    positive_glare =')
open('mapping.py','w').write(s)
PY
cp ./mapping_mmd.py mapping.py
sed -i 's/max(.0045, model.color_sigma \* .52)/max(.0024, model.color_sigma * .25)/' mapping.py
cp mapping.py ./mapping_photo.py
cp tracking.py ./tracking_photo.py
python3 - <<'PY'
p='tracking.py';s=open(p).read().replace('def _cubic_axis(x, size):','def _cubic_axis(x, size, spline=False):')
i=s.index('    low = base == 0')
s=s[:i]+'''    if spline:
        weights = np.column_stack(((1-t)**3, 4-6*t2+3*t3, 1+3*t+3*t2-3*t3, t3)) / 6
        deriv = np.column_stack((-3*(1-t)**2, -12*t+9*t2, 3+6*t-9*t2, 3*t2)) / 6
'''+s[i:]
s=s.replace('def _stencil(uv, shape, gradients=True):','def _stencil(uv, shape, gradients=True, spline=False):').replace('_cubic_axis(uv[:, 0], w)','_cubic_axis(uv[:, 0], w, spline)').replace('_cubic_axis(uv[:, 1], h)','_cubic_axis(uv[:, 1], h, spline)')
open(p,'w').write(s)
p='mapping.py';s=open(p).read().replace('color, penalty, cutoff):','color, anchor, penalty, cutoff):').replace('            residual = color - model.rgb[0]','            design = anchor\n            residual = anchor @ color - model.rgb[0]').replace('ids, a, dx, dy = _stencil(uv[keep], model.shape)','ids, a, dx, dy = _stencil(uv[keep], model.shape, spline=True)')
s=s.replace('        if i == 0:\n            system += sparse.diags(weight, format=\'csc\')\n            color_rhs -= weight[:, None] * residual\n            continue\n','')
s=s.replace('        color_rhs -= weighted_design.T @ residual\n        sl','        color_rhs -= weighted_design.T @ residual\n        if i == 0:\n            continue\n        sl')
s=s.replace('color + damping * change, 0, 1','color + damping * change, -.5, 1.5')
s=s.replace('        penalty = _penalty(model.shape, 2) * .025','''        y, x = np.indices(model.shape)
        uv = np.column_stack((x.ravel(), y.ravel()))
        ids, weights = _stencil(uv, model.shape, gradients=False, spline=True)
        anchor = _design(ids, weights, len(depth)).tocsc()
        rgb = splu(anchor, permc_spec='NATURAL', diag_pivot_thresh=0).solve(rgb)
        penalty = _penalty(model.shape, 2) * .012''').replace('depth, exposure, rgb, penalty, cutoff)','depth, exposure, rgb, anchor, penalty, cutoff)').replace('rgb = rgb.reshape(*model.shape, 3)','rgb = np.clip(anchor @ rgb, 0, 1).reshape(*model.shape, 3)')
open(p,'w').write(s)
PY
cp mapping.py ./mapping_spline.py
python3 - <<'PY'
p='mapping.py';s=open(p).read().replace('from scipy import sparse','from scipy import ndimage, sparse')
s=s.replace('metric = np.eye(3) - np.full((3, 3), .65 / 3)','metric = np.eye(3) - np.full((3, 3), .28 / 3)')
s=s.replace('        if i == 0:\n            design = anchor','        if i == 0:\n            keep = np.ones(n, dtype=bool)\n            design = anchor')
s=s.replace('        weight = 1 / (1 + (distance / cutoff**2)**2 + positive_glare)','''        brightness = np.zeros(n)
        brightness[keep] = luminance
        coherent_glare = -ndimage.gaussian_filter(brightness.reshape(model.shape), 1.15).ravel()[keep]
        coherent_glare = (np.maximum(coherent_glare - .0015, 0) / (.40 * cutoff))**4
        weight = 1 / (1 + (distance / cutoff**2)**2 + positive_glare + coherent_glare)''')
open(p,'w').write(s)
PY
cp tracking.py ./tracking_spline.py
cp mapping.py ./mapping_glare.py
python3 - <<'PY'
p='tracking.py';s=open(p).read().replace('np.r_[np.zeros(11), .35, .35, .35]','np.r_[np.zeros(11), .35, .35, .35, 45.]')
s=s.replace('    stereo = []\n    for frame in raw:', '    stereo = []\n    distance = np.median(depth)\n    for frame in raw:')
s=s.replace('        stereo.append((rays[good], frame.ravel()[good], basis[good], np.flatnonzero(good)))','''        measured = frame.ravel()[good]
        scale_basis = (distance / measured - 1) * distance / 4
        stereo.append((rays[good], measured, np.column_stack((basis[good], scale_basis)),
                       np.flatnonzero(good)))''')
s=s.replace('distance=np.median(depth), block=14','distance=distance, block=15').replace('calibration = np.zeros((len(cloud), 6))','calibration = np.zeros((len(cloud), 7))')
open(p,'w').write(s)
PY
cp ./tracking_spline.py tracking.py
cp tracking.py ./tracking_before_forward.py
sed -i 's/weights \/= model.color_sigma\*\*2/weights \/= (.55 * model.color_sigma)**2/' tracking.py
python3 - <<'PY'
p='mapping.py';s=open(p).read().replace('    for _ in range(3):','    for _ in range(5):',1)
s=s.replace('        grad = np.column_stack((np.sum(dx * values, axis=1), np.sum(dy * values, axis=1)))','        if np.max(np.abs(residual)) < 1e-4:\n            break\n        grad = np.column_stack((np.sum(dx * values, axis=1), np.sum(dy * values, axis=1)))',1)
s=s.replace('            local_depth = depth[ids]\n            d_depth = -np.column_stack((np.sum(dx * local_depth, axis=1),\n                                        np.sum(dy * local_depth, axis=1))) * factor','''            _, _, depth_dx, depth_dy = _stencil(uv[keep], model.shape)
            local_depth = depth[ids]
            d_depth = -np.column_stack((np.sum(depth_dx * local_depth, axis=1),
                                        np.sum(depth_dy * local_depth, axis=1))) * factor''')
open(p,'w').write(s)
PY
cp mapping.py ./mapping_tested.py
sed -i 's/(.40 \* cutoff)/(.004)/;s/max(.009, model.color_sigma \* (1.65 if i < 2 else 1.03))/max(.013, model.color_sigma * (1.8 if i < 2 else 1.4))/' mapping.py
python3 - <<'PY'
p='mapping.py';s=open(p).read()
s=s.replace('def _diffuse_color(model, poses, depth, exposure):','def _initialize_diffuse(model, poses, depth, exposure):').replace('        rgb = _diffuse_color(model, poses, depth, exposure).reshape(-1, 3)','        rgb = _initialize_diffuse(model, poses, depth, exposure).reshape(-1, 3)')
s=s.replace('        color = np.clip(splu(system, permc_spec=\'MMD_AT_PLUS_A\', diag_pivot_thresh=0).solve(weighted.T @ samples), 0., 1.)','''        factorization = splu(system, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0)
        color = np.clip(factorization.solve(weighted.T @ samples), 0., 1.)''')
s=s.replace('            scale_ray = np.einsum', '            # Slide along the camera ray so pose perturbations stay on the surface.\n            scale_ray = np.einsum')
s=s.replace('(.004))**4',' .004)**4').replace('0) /  .004','0) / .004')
s=s.replace('    model, depth, exposure, calibration = state\n    with', '''    model, tracked_depth, tracked_exposure, tracked_calibration = state
    depth = tracked_depth.copy()
    exposure = tracked_exposure.copy()
    calibration = tracked_calibration.copy()
    with''')
open(p,'w').write(s)
p='tracking.py';s=open(p).read()
s=s.replace('    factor = splu(system, permc_spec=\'MMD_AT_PLUS_A\', diag_pivot_thresh=0)\n    solved', '    # Eliminate the dense surface before solving for the camera parameters.\n    factor = splu(system, permc_spec=\'MMD_AT_PLUS_A\', diag_pivot_thresh=0)\n    solved')
s=s.replace('        schedule = [(c, z, s) for c, z, s, count in\n                    ((.15, 2., 6., 2), (.065, .85, 8., 3), (.034, .42, 10., 2),\n                     (max(.018, 2.5 * model.color_sigma), .23, 12., 2))\n                    for _ in range(count)]\n        for color_cutoff, depth_cutoff, smooth in schedule:\n            _step(model, poses, depth, exposure, calibration, color_cutoff, depth_cutoff, smooth)','''        schedule = ((2, .15, 2., 6.), (3, .065, .85, 8.), (2, .034, .42, 10.),
                    (2, max(.018, 2.5 * model.color_sigma), .23, 12.))
        for iterations, color_cutoff, depth_cutoff, smooth in schedule:
            for _ in range(iterations):
                _step(model, poses, depth, exposure, calibration,
                      color_cutoff, depth_cutoff, smooth)''')
open(p,'w').write(s)
PY
