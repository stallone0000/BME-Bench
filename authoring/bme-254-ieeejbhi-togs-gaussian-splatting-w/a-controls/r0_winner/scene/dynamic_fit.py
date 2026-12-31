"""Bounded joint reconstruction over the acquisition times."""

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpbsv, dposv
from threadpoolctl import threadpool_limits

from gaussian_renderer.acquisition import estimate_background, frame_equations, initial_shift

from .bolus import passage_prior


def difference_penalty(length, slope, curvature):
    identity = np.eye(length)
    first = np.diff(identity, axis=0)
    second = np.diff(first, axis=0)
    return slope*(first.T @ first)+curvature*(second.T @ second)


def prior_matrix(branch, knots, frames):
    n = len(branch)
    b = branch[-1]+1
    size = n*knots+b+2*frames
    prior = np.zeros((size, size))
    spatial = np.zeros((n, n))
    for segment in range(b):
        indices = np.flatnonzero(branch == segment)
        spatial[np.ix_(indices, indices)] = difference_penalty(len(indices), .025, .75)
    prior[:n*knots, :n*knots] = (
        np.kron(difference_penalty(knots, .002, .014), np.eye(n))
        + np.kron(np.eye(knots), spatial)
    )
    prior[n*knots:n*knots+b, n*knots:n*knots+b] = .006*np.eye(b)
    prior[-2*frames:, -2*frames:] = np.kron(
        difference_penalty(frames, .0008, 0.0)+.00015*np.eye(frames), np.eye(2)
    )
    return prior


def add_frame(hessian, gradient, normal, score, n, k, weights, width_start, shift_start):
    """Lift an exposure normal equation through the two active knot weights."""
    b = normal.shape[0]-n-2
    geometry = np.r_[width_start:width_start+b, shift_start:shift_start+2]
    blocks = [(slice(n*(k+j), n*(k+j+1)), weight)
              for j, weight in enumerate(weights) if weight != 0]
    hessian[np.ix_(geometry, geometry)] += normal[n:, n:]
    gradient[geometry] += score[n:]
    for rows, w in blocks:
        gradient[rows] += w*score[:n]
        hessian[rows, geometry] += w*normal[:n, n:]
        hessian[geometry, rows] += w*normal[n:, :n]
        for cols, v in blocks:
            hessian[rows, cols] += w*v*normal[:n, :n]


@njit
def packed_lower_band(hessian, indices, bandwidth):
    packed = np.zeros((bandwidth+1, len(indices))).T
    for j, col in enumerate(indices):
        for i in range(j, min(j+bandwidth+1, len(indices))):
            row = indices[i]
            if row-col > bandwidth:
                break
            packed[j, i-j] = hessian[row, col]
    return packed.T


def bounded_step(hessian, gradient, current, lower, upper, locked, bandwidth=None):
    """Solve a local box-constrained quadratic by active-set refinement."""
    at_lower = current <= lower + 1e-10
    at_upper = current >= upper - 1e-10
    fixed = locked | (at_lower & (gradient <= 0)) | (at_upper & (gradient >= 0))
    step = np.zeros_like(current)
    for iteration in range(3):
        free = np.flatnonzero(~fixed)
        if free.size:
            rhs = gradient[free]
            bound = np.flatnonzero(fixed & (step != 0))
            if len(bound):
                rhs -= hessian[np.ix_(free, bound)] @ step[bound]
            if bandwidth is None:
                submatrix = hessian[np.ix_(free, free)]
                _, solution, _ = dposv(submatrix, rhs, lower=True, overwrite_a=True,
                                       overwrite_b=True)
            else:
                packed = packed_lower_band(hessian, free, bandwidth)
                _, solution, _ = dpbsv(packed, rhs[:, None], lower=True,
                                       overwrite_ab=True, overwrite_b=True)
                solution = solution[:, 0]
            step[free] = solution
        next_step = np.clip(step, lower-current, upper-current)
        if iteration == 2:
            return next_step
        hit = (next_step != step)
        if not np.any(hit):
            if iteration == 0 and np.any(fixed & ~locked):
                reduced = gradient-hessian@step
                released = fixed & ~locked & ((at_lower & (reduced > .0001))
                                               | (at_upper & (reduced < -.0001)))
                if np.any(released):
                    fixed[released] = False
                    continue
            return step
        fixed |= hit
        step = next_step
    return step


def reconstruct(scan, state):
    with threadpool_limits(limits=1, user_api='blas'):
        return fit_scene(scan, state)


def fit_scene(scan, state):
    image = scan['image']
    frames, side, _ = image.shape
    n = len(scan['xyz'])
    branch = scan['branch']
    b = int(branch[-1])+1
    knots = len(scan['knots'])
    width_start = n*knots
    shift_start = width_start+b
    if not np.any(image):
        return np.zeros((n, knots)), np.ones(b), np.zeros((frames, 2))

    observation = np.empty((frames, side*side))
    noise = np.empty(frames)
    shifts = np.empty((frames, 2))
    for f in range(frames):
        bg, noise[f] = estimate_background(image[f], state.background_basis, state.footprint[f])
        observation[f] = image[f].ravel()-bg
        shifts[f] = initial_shift(observation[f].reshape(side, side), state.footprint[f], noise[f])

    current = np.r_[np.zeros(width_start), np.ones(b), shifts.ravel()]
    center = np.r_[np.zeros(width_start), np.ones(b), np.zeros(2*frames)]
    lower = np.r_[np.zeros(width_start), np.full(b, .6), np.full(2*frames, -2.)]
    upper = np.r_[np.full(width_start, .8), np.full(b, 1.4), np.full(2*frames, 2.)]
    prior = prior_matrix(branch, knots, frames)
    stat_weight = np.clip((.011/noise)**2, .18, 7.0)
    baseline = scan['base']

    prior_parameters = [None]*b
    spatial_profile = .020*np.eye(n)
    for segment in range(b):
        rows = np.flatnonzero(branch == segment)
        spatial_profile[np.ix_(rows, rows)] += difference_penalty(len(rows), .012, .32)
    basis = state.background_basis
    field_ridge = 2.0*np.eye(basis.shape[1])
    for iteration in range(12):
        p = current[:width_start].reshape(knots, n)
        radius = current[width_start:shift_start]
        shifts = current[shift_start:].reshape(frames, 2)
        hessian = prior.copy()
        gradient = -(prior @ (current-center))
        profile = np.zeros((b+2*frames, b+2*frames))
        profile_score = np.zeros(b+2*frames)
        for f, (index, left, right) in enumerate(state.interpolation):
            k = int(index)
            opacity = baseline+left*p[k]+right*p[k+1]
            normal, score, prediction = frame_equations(
                state.uv[f], state.axial[f], state.radial[f], branch, radius, shifts[f],
                opacity, observation[f], noise[f], max(2.8, 11.0-1.6*iteration),
                stat_weight[f], side,
            )
            add_frame(hessian, gradient, normal, score, n, k, (left, right),
                      width_start, shift_start+2*f)
            if iteration >= 3:
                # Profile out instantaneous opacity changes when calibrating geometry.
                # This prevents a restrictive temporal prior from biasing widths.
                x = normal[:n, n:]
                factor = cho_factor(normal[:n, :n]+spatial_profile, check_finite=False)
                elimination = cho_solve(factor, x, check_finite=False)
                geometry = np.r_[0:b, b+2*f:b+2*f+2]
                profile[np.ix_(geometry, geometry)] += normal[n:, n:] - x.T@elimination
                profile_score[geometry] += score[n:] - elimination.T@score[:n]
            if iteration in (3, 6, 9):
                residual = observation[f]-prediction
                influence = np.minimum(1.0, 2.5*noise[f]/np.maximum(np.abs(residual), 1e-12))
                influence *= 1.0-.78*np.minimum(state.footprint[f].ravel()/.35, 1.0)
                field = cho_solve(cho_factor(basis.T@(influence[:, None]*basis)+field_ridge,
                                             check_finite=False),
                                  basis.T@(influence*residual), check_finite=False)
                observation[f] -= .85*(basis@field)

        if iteration >= 4:
            if iteration in (4, 6, 8, 10):
                reference, strength = passage_prior(
                    branch, scan['knots'], p.ravel(),
                    hessian[:width_start, :width_start]-prior[:width_start, :width_start],
                    (gradient+prior@(current-center))[:width_start], prior_parameters,
                )
            gradient[:width_start] -= strength*(p.ravel()-reference)
            hessian.flat[:width_start*(len(current)+1):len(current)+1] += strength

        shrinkage = .0025 if iteration < 4 else .0020 + .0045*np.exp(-p.ravel()/.028)
        gradient[:width_start] -= shrinkage
        damping = np.full(len(current), .065 if iteration < 4 else .012)
        damping[width_start:shift_start] = .09 if iteration < 5 else .022
        damping[shift_start:] = .022 if iteration < 5 else .002
        hessian.flat[::len(current)+1] += damping

        locked = np.zeros(len(current), bool)
        if iteration == 0:
            locked[width_start:] = True
        if iteration >= 3:
            geometry_prior = prior[width_start:, width_start:]
            profile += geometry_prior
            profile_score -= geometry_prior@(current-center)[width_start:]
            profile.flat[::len(profile)+1] += damping[width_start:]
            geometry_step = bounded_step(
                profile, profile_score, current[width_start:], lower[width_start:],
                upper[width_start:], locked[width_start:],
            )
            geometry_step = np.clip(geometry_step, np.r_[np.full(b, -.17), np.full(2*frames, -.75)],
                                    np.r_[np.full(b, .17), np.full(2*frames, .75)])
            gradient[:width_start] -= hessian[:width_start, width_start:]@geometry_step
            locked[width_start:] = True
        step = bounded_step(hessian, gradient, current, lower, upper, locked,
                            bandwidth=2*n if iteration not in (1, 2) else None)
        if iteration >= 3:
            step[width_start:] = geometry_step
        speed = max(np.max(np.abs(step[:width_start]))/.21,
                    np.max(np.abs(step[width_start:shift_start]))/.20,
                    np.max(np.abs(step[shift_start:]))/.88, 1.)
        current = np.clip(current+step/speed, lower, upper)
        if iteration >= 7 and np.max(np.abs(step)) < .0007:
            break

    return (current[:width_start].reshape(knots, n).T.copy(),
            current[width_start:shift_start].copy(),
            current[shift_start:].reshape(frames, 2).copy())
