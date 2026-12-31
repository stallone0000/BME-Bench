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


def _cubic_axis(x, size, spline=False):
    """Cardinal cubic interpolation, with one-sided slopes at the image edge."""
    base = np.clip(np.floor(x).astype(int), 0, size - 2)
    t = x - base
    t2 = t * t
    t3 = t2 * t
    weights = np.column_stack((-.5*t + t2 - .5*t3, 1 - 2.5*t2 + 1.5*t3,
                               .5*t + 2*t2 - 1.5*t3, -.5*t2 + .5*t3))
    deriv = np.column_stack((-.5 + 2*t - 1.5*t2, -5*t + 4.5*t2,
                             .5 + 4*t - 4.5*t2, -t + 1.5*t2))
    if spline:
        weights = np.column_stack(((1-t)**3, 4-6*t2+3*t3, 1+3*t+3*t2-3*t3, t3)) / 6
        deriv = np.column_stack((-3*(1-t)**2, -12*t+9*t2, 3+6*t-9*t2, 3*t2)) / 6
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


def _stencil(uv, shape, gradients=True, spline=False):
    h, w = shape
    x, a, da = _cubic_axis(uv[:, 0], w, spline)
    y, b, db = _cubic_axis(uv[:, 1], h, spline)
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
                            shape=(size - degree, size), format='csr', dtype=float)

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
        depth = splu(system, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0).solve(weight * z + 1e-5 * start)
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
    weights /= (.55 * model.color_sigma)**2
    # Square root of a color metric with reduced sensitivity to achromatic glints.
    metric_root = np.eye(3) - np.full((3, 3), .48 / 3)
    values = values @ metric_root
    center = center @ metric_root
    depth_jac = depth_jac @ metric_root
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
        jac = metric_root @ jac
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


def _step(model, poses, depth, exposure, calibration, color_cutoff, depth_cutoff, smooth, native=None):
    if native is None:
        diagonal, depth_rhs, normal, cross, rhs = _photometry(model, poses, depth, exposure, color_cutoff)
    else:
        normal, rhs, apply_color = native
        diagonal = np.zeros_like(depth)
        depth_rhs = np.zeros_like(depth)
        cross = np.zeros((len(depth), len(rhs)))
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
    # Eliminate the dense surface before solving for the camera parameters.
    factor = splu(system, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0)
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
    fields = fields * damping
    delta_R = Rotation.from_rotvec(fields[:, 3:6] / model.distance).as_matrix()
    poses[1:, :3, 3] = np.einsum('nij,nj->ni', delta_R, poses[1:, :3, 3]) + fields[:, :3]
    poses[1:, :3, :3] = delta_R @ poses[1:, :3, :3]
    exposure[1:] += fields[:, 6:8]
    exposure[1:, 0] = np.clip(exposure[1:, 0], .3, 3.)
    exposure[1:, 1] = np.clip(exposure[1:, 1], -.5, .5)
    calibration[1:] += fields[:, 8:]
    depth[:] = np.clip(depth + damping * change, 18, 65)
    if native is not None:
        apply_color(step, damping)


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
        schedule = ((2, .15, 2., 6.), (3, .065, .85, 8.), (2, .034, .42, 10.),
                    (2, max(.018, 2.5 * model.color_sigma), .23, 12.))
        for iterations, color_cutoff, depth_cutoff, smooth in schedule:
            for _ in range(iterations):
                _step(model, poses, depth, exposure, calibration,
                      color_cutoff, depth_cutoff, smooth)
        return poses, (model, depth, exposure, calibration)
