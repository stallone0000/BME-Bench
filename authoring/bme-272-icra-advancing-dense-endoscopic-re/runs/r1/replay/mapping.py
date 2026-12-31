"""Dense anchor-view reconstruction from the calibrated burst."""

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

from tracking import (_design, _inside, _penalty, _project, _robust_consensus,
                      _step, _stencil)


def _surface_coordinates(model, pose, depth, details=False):
    """Intersect each camera pixel ray with the reconstructed depth field."""
    rotation, translation = pose[:3, :3], pose[:3, 3]
    direction = model.rays @ rotation
    center = -translation @ rotation
    z = (model.distance - center[2]) / np.maximum(direction[:, 2], .1)
    h, w = model.shape
    for _ in range(5):
        points = center + direction * z[:, None]
        uv = _project(points, model.K)
        lookup = np.clip(uv, (0, 0), (w - 1, h - 1))
        ids, weights, dx, dy = _stencil(lookup, model.shape)
        values = depth[ids]
        residual = points[:, 2] - np.sum(weights * values, axis=1)
        if np.max(np.abs(residual)) < 1e-4:
            break
        grad = np.column_stack((np.sum(dx * values, axis=1), np.sum(dy * values, axis=1)))
        grad *= (lookup == uv)
        slope_uv = (direction[:, :2] -
                    points[:, :2] / points[:, 2:] * direction[:, 2:]) * model.focal / points[:, 2:]
        slope = direction[:, 2] - np.sum(grad * slope_uv, axis=1)
        slope = np.where(np.abs(slope) > .2, slope, .2)
        z = np.clip(z - np.clip(residual / slope, -10., 10.), 10., 90.)
    points = center + direction * z[:, None]
    uv = _project(points, model.K)
    if details:
        return uv, points, direction, z
    return uv


def _initialize_diffuse(model, poses, depth, exposure):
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
        factorization = splu(system, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0)
        color = np.clip(factorization.solve(weighted.T @ samples), 0., 1.)
    return color.reshape(*model.shape, 3)


def _native_photometry(model, poses, depth, exposure, color, anchor, penalty, cutoff):
    """Profile out diffuse color while aligning native camera samples."""
    n = len(depth)
    count = (len(poses) - 1) * model.block
    scale = max(.0024, model.color_sigma * .25)
    # RGB residuals share a luminance direction where additive glare concentrates.
    # Give chromatic variation more leverage in this refinement.
    metric = np.eye(3) - np.full((3, 3), .28 / 3)
    normal = np.zeros((count, count))
    cross = np.zeros((3, n, count))
    rhs = np.zeros(count)
    color_rhs = -(penalty @ color)
    system = penalty.copy()
    for i, pose in enumerate(poses):
        gain, black = exposure[i]
        if i == 0:
            keep = np.ones(n, dtype=bool)
            design = anchor
            residual = anchor @ color - model.rgb[0]
        else:
            uv, points, direction, z = _surface_coordinates(model, pose, depth, details=True)
            keep = _inside(uv, model.shape)
            points, direction = points[keep], direction[keep]
            ids, a, dx, dy = _stencil(uv[keep], model.shape, spline=True)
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
            _, _, depth_dx, depth_dy = _stencil(uv[keep], model.shape)
            local_depth = depth[ids]
            d_depth = -np.column_stack((np.sum(depth_dx * local_depth, axis=1),
                                        np.sum(depth_dy * local_depth, axis=1))) * factor
            surface = np.column_stack((d_depth, 1 - np.sum(d_depth * ratio, axis=1)))
            den = np.sum(surface * direction, axis=1)
            # Slide along the camera ray so pose perturbations stay on the surface.
            scale_ray = np.einsum('nci,ni->nc', grad, direction) / np.maximum(den[:, None], .18)
            grad = -(grad - scale_ray[..., None] * surface[:, None, :]) @ pose[:3, :3].T
            cam = model.rays[keep] * z[keep, None]
            dr = np.cross(cam[:, None, :], grad) / model.distance
            jac = np.concatenate((grad, dr, observed[..., None] / gain,
                                  np.full((len(cam), 3, 1), 1 / gain)), axis=2)
        distance = np.mean(residual**2, axis=1)
        luminance = np.mean(residual, axis=1)
        positive_glare = (np.maximum(-luminance - .003, 0) / (cutoff * .8))**4
        brightness = np.zeros(n)
        brightness[keep] = luminance
        coherent_glare = -ndimage.gaussian_filter(brightness.reshape(model.shape), 1.15).ravel()[keep]
        coherent_glare = (np.maximum(coherent_glare - .0015, 0) / .004)**4
        weight = 1 / (1 + (distance / cutoff**2)**2 + positive_glare + coherent_glare)
        weighted_design = design.multiply(weight[:, None]).tocsr()
        system += (design.T @ weighted_design).tocsc()
        color_rhs -= weighted_design.T @ residual
        if i == 0:
            continue
        sl = slice((i-1)*model.block, (i-1)*model.block + 8)
        weighted_jac = weight[:, None, None] * (metric @ jac)
        normal[sl, sl] = weighted_jac.reshape(-1, 8).T @ jac.reshape(-1, 8)
        rhs[sl] = -weighted_jac.reshape(-1, 8).T @ residual.ravel()
        for channel in range(3):
            cross[channel, :, sl] = weighted_design.T @ jac[:, channel]

    # The three channels share interpolation and robustness weights.
    active = np.flatnonzero(np.any(cross, axis=(0, 1)))
    columns = cross[:, :, active]
    factor = splu(system, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0)
    delta_color = factor.solve(color_rhs)
    solved = np.stack([factor.solve(col) for col in columns])
    metric_solved = (metric @ solved.reshape(3, -1)).reshape(solved.shape)
    normal[np.ix_(active, active)] -= np.einsum('cni,cnj->ij', columns, metric_solved, optimize=True)
    rhs[active] -= np.einsum('cni,nc->i', columns, delta_color @ metric, optimize=True)

    def apply_color(step, damping):
        change = delta_color - np.einsum('cni,i->nc', solved, step[active])
        color[:] = np.clip(color + damping * change, -.5, 1.5)

    return normal / scale**2, rhs / scale**2, apply_color


def update(cloud, normals, scale2, K, poses, state):
    """Return the rigid trajectory and a complete metric-depth and diffuse map."""
    model, tracked_depth, tracked_exposure, tracked_calibration = state
    depth = tracked_depth.copy()
    exposure = tracked_exposure.copy()
    calibration = tracked_calibration.copy()
    with threadpool_limits(limits=1, user_api='blas'):
        poses = poses.copy()
        poses[:, :3, 3] = np.clip(poses[:, :3, 3], -10., 10.)
        rgb = _initialize_diffuse(model, poses, depth, exposure).reshape(-1, 3)
        y, x = np.indices(model.shape)
        uv = np.column_stack((x.ravel(), y.ravel()))
        ids, weights = _stencil(uv, model.shape, gradients=False, spline=True)
        anchor = _design(ids, weights, len(depth)).tocsc()
        rgb = splu(anchor, permc_spec='NATURAL', diag_pivot_thresh=0).solve(rgb)
        penalty = _penalty(model.shape, 2) * .012 + sparse.eye(len(depth), format='csc') * .0001
        for i in range(11):
            cutoff = max(.013, model.color_sigma * (1.8 if i < 2 else 1.4))
            terms = _native_photometry(model, poses, depth, exposure, rgb, anchor, penalty, cutoff)
            _step(model, poses, depth, exposure, calibration, cutoff, .21, 12., native=terms)
        poses[:, :3, 3] = np.clip(poses[:, :3, 3], -10., 10.)
        rgb = np.clip(anchor @ rgb, 0, 1).reshape(*model.shape, 3)
    return poses, depth.reshape(model.shape), rgb
