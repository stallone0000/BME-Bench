cat > gaussian_renderer/acquisition.py <<'PY'
"""Numerical forward model and subtraction-background estimation."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import ndimage
from scipy.linalg import solve
from scipy.optimize import least_squares


@dataclass
class Acquisition:
    uv: np.ndarray
    axial: np.ndarray
    radial: np.ndarray
    interpolation: np.ndarray
    footprint: np.ndarray
    background_basis: np.ndarray


@njit
def frame_geometry(uv, axial, radial, branch, radius, shift, side):
    """Tabulate the Gaussian and its geometric derivatives on detector pixels."""
    n = len(uv)
    counts = np.zeros(side * side, np.int64)
    indices = np.empty((side * side, n), np.int32)
    values = np.empty((side * side, n, 4))
    for i in range(n):
        r = radius[branch[i]]
        a = axial[i, 0, 0] + r*r*radial[i, 0, 0]
        b = axial[i, 0, 1] + r*r*radial[i, 0, 1]
        c = axial[i, 1, 1] + r*r*radial[i, 1, 1]
        inv_det = 1.0 / (a*c-b*b)
        x0 = uv[i, 0] + shift[0]
        y0 = uv[i, 1] + shift[1]
        rx = 5.0 * np.sqrt(a)
        ry = 5.0 * np.sqrt(c)
        for y in range(max(0, int(np.ceil(y0-ry))), min(side, int(y0+ry)+1)):
            dy = y-y0
            for x in range(max(0, int(np.ceil(x0-rx))), min(side, int(x0+rx)+1)):
                dx = x-x0
                u = (c*dx-b*dy)*inv_det
                v = (a*dy-b*dx)*inv_det
                q = dx*u+dy*v
                if q > 25.0:
                    continue
                g = np.exp(-0.5*q)
                pixel = y*side+x
                slot = counts[pixel]
                counts[pixel] += 1
                indices[pixel, slot] = i
                values[pixel, slot, 0] = g
                values[pixel, slot, 1] = g * r * (
                    radial[i, 0, 0]*u*u + 2.0*radial[i, 0, 1]*u*v + radial[i, 1, 1]*v*v
                )
                values[pixel, slot, 2] = g*u
                values[pixel, slot, 3] = g*v
    return counts, indices, values


@njit
def scaffold_image(uv, axial, radial, branch, side):
    counts, indices, values = frame_geometry(
        uv, axial, radial, branch, np.ones(branch[-1]+1), np.zeros(2), side
    )
    footprint = np.zeros(side*side)
    for pixel in range(side*side):
        for slot in range(counts[pixel]):
            footprint[pixel] = max(footprint[pixel], values[pixel, slot, 0])
    return footprint.reshape(side, side)


@njit
def frame_equations(uv, axial, radial, branch, radius, shift, opacity,
                    observation, noise, robust_scale, statistical_weight, side):
    counts, indices, values = frame_geometry(uv, axial, radial, branch, radius, shift, side)
    n = len(branch)
    m = n + len(radius) + 2
    normal = np.zeros((m, m))
    gradient = np.zeros(m)
    prediction = np.zeros(side*side)
    jac = np.empty(m)
    cols = np.empty(m, np.int64)
    branch_slot = np.full(len(radius), -1, np.int64)
    objective = 0.0
    for pixel in range(side*side):
        count = counts[pixel]
        if count == 0:
            continue
        transmittance = 1.0
        for slot in range(count):
            i = indices[pixel, slot]
            transmittance *= 1.0 - values[pixel, slot, 0]*opacity[i]
        prediction[pixel] = 1.0-transmittance
        residual = observation[pixel]-prediction[pixel]
        threshold = noise * robust_scale
        robust_weight = min(1.0, threshold / max(abs(residual), 1e-12))
        weight = statistical_weight * robust_weight
        objective += statistical_weight * (residual**2 if abs(residual) <= threshold
                                            else threshold*(2*abs(residual)-threshold))
        used = count
        shift_x = 0.0
        shift_y = 0.0
        for slot in range(count):
            i = indices[pixel, slot]
            g = values[pixel, slot, 0]
            # At unit coverage, the product of all other factors still exists.
            factor = 1.0-opacity[i]*g
            if abs(factor) > 1e-12:
                other = transmittance/factor
            else:
                other = 1.0
                for j in range(count):
                    if j != slot:
                        other *= 1.0-opacity[indices[pixel, j]]*values[pixel, j, 0]
            cols[slot] = i
            jac[slot] = other*g
            geometry_weight = other*opacity[i]
            b = branch[i]
            if branch_slot[b] == -1:
                branch_slot[b] = used
                cols[used] = n+b
                jac[used] = 0.0
                used += 1
            jac[branch_slot[b]] += geometry_weight*values[pixel, slot, 1]
            shift_x += geometry_weight*values[pixel, slot, 2]
            shift_y += geometry_weight*values[pixel, slot, 3]
        for slot in range(count, used):
            branch_slot[cols[slot]-n] = -1
        cols[used] = m-2
        cols[used+1] = m-1
        jac[used] = shift_x
        jac[used+1] = shift_y
        used += 2
        for j in range(used):
            col = cols[j]
            weighted_derivative = weight*jac[j]
            gradient[col] += weighted_derivative*residual
            for i in range(j+1):
                normal[col, cols[i]] += weighted_derivative*jac[i]
    # Branch columns are added in primitive order, so all column indices
    # at a pixel are in ascending order.
    for j in range(m):
        for i in range(j):
            normal[i, j] = normal[j, i]
    return normal, gradient, prediction, objective


def background_basis(side):
    """Smooth detector fields over the full detector."""
    coordinate = (np.arange(side) + 0.5) / side
    modes = np.cos(np.pi * coordinate[:, None] * np.arange(7))
    return np.column_stack([
        np.outer(modes[:, y], modes[:, x]).ravel()
        for y in range(7) for x in range(7) if x*x + y*y <= 42
    ])


def initial_shift(image, footprint, noise):
    """Coarse translation from high-pass vessel evidence."""
    signal = image-ndimage.gaussian_filter(image, 2.0)
    signal = np.arcsinh(signal / max(2*noise, 0.012))
    template = footprint - ndimage.gaussian_filter(footprint, 2.0)
    scores = np.empty((5, 5))
    for row in range(-2, 3):
        for col in range(-2, 3):
            aligned = np.roll(template, (row, col), axis=(0, 1))
            scores[row+2, col+2] = np.sum(signal*aligned)
    row, col = np.unravel_index(np.argmax(scores), scores.shape)
    return np.array([col-2, row-2], dtype=np.float64)


@njit
def line_candidates(x, y, residual, weight, cosines, sines, bins, offset):
    """Signed line integrals of the residual, with a variance normalization."""
    best_score = 0.0
    best_angle = 0
    best_bin = 0
    for angle in range(len(cosines)):
        accum = np.zeros(bins)
        norm = np.zeros(bins)
        for j in range(len(x)):
            coord = x[j]*cosines[angle]+y[j]*sines[angle]+offset
            midpoint = int(np.floor(coord+0.5))
            for i in range(midpoint-2, midpoint+3):
                d = (i-coord)/1.0
                g = np.exp(-0.5*d*d)
                accum[i] += g * weight[j] * residual[j]
                norm[i] += g*g * weight[j]
        for i in range(bins):
            if norm[i] < 12.0:
                continue
            score = abs(accum[i])/np.sqrt(norm[i])
            if score > best_score:
                best_score = score
                best_angle = angle
                best_bin = i
    return best_score, best_angle, best_bin-offset


def estimate_background(image, basis, footprint, detect_lines=True):
    side = image.shape[0]
    yy, xx = np.indices(image.shape, dtype=np.float64) - (side-1)/2
    # Ignore the vessel core even when the initial translation is unknown.
    exclusion = ndimage.maximum_filter(footprint, size=7)
    mask = exclusion.ravel() < 0.20
    if np.count_nonzero(mask) < max(2*basis.shape[1], image.size//5):
        mask = exclusion.ravel() <= np.quantile(exclusion, 0.35)
    x, y = xx.ravel()[mask], yy.ravel()[mask]
    raw = image.ravel()[mask]
    design = basis[mask]
    ridge = 0.7*np.eye(basis.shape[1])
    ridge[0, 0] = 1e-6
    smooth = image - ndimage.median_filter(image, size=3)
    highpass = smooth.ravel()[mask]
    sigma = max(0.0015, 1.4826*np.median(np.abs(highpass-np.median(highpass))))
    lines = np.zeros(image.size)
    weight = np.ones_like(raw)
    for _ in range(4):
        coeff = solve(design.T @ (weight[:, None]*design)+ridge,
                      design.T @ (weight*raw), assume_a='pos', check_finite=False)
        residual = raw-design@coeff
        weight = np.minimum(1.0, 2.4*sigma/np.maximum(np.abs(residual), 1e-12))

    if detect_lines and len(raw) >= 180:
        angles = np.arange(90)*np.pi/90
        cosines, sines = np.cos(angles), np.sin(angles)
        offset = int(np.ceil(side/np.sqrt(2)))+4
        for _ in range(4):
            score, angle_index, intercept = line_candidates(
                x, y, residual, np.ones_like(raw), cosines, sines, 2*offset+1, offset
            )
            if score < 6.0*sigma:
                break
            angle = angles[angle_index]
            distance = x*np.cos(angle)+y*np.sin(angle)-intercept
            template = np.exp(-0.5*distance**2)
            amplitude = np.dot(residual, template)/np.dot(template, template)

            def error(params):
                theta, center, log_width, strength = params
                distance = x*np.cos(theta)+y*np.sin(theta)-center
                return strength*np.exp(-0.5*(distance/np.exp(log_width))**2)-residual

            result = least_squares(
                error, [angle, intercept, 0.0, amplitude],
                bounds=([angle-.09, intercept-2.0, np.log(.45), -np.inf],
                        [angle+.09, intercept+2.0, np.log(3.0), np.inf]),
                loss='soft_l1', f_scale=2*sigma, max_nfev=12,
            )
            theta, center, log_width, strength = result.x
            distance = xx.ravel()*np.cos(theta)+yy.ravel()*np.sin(theta)-center
            lines += strength*np.exp(-0.5*(distance/np.exp(log_width))**2)
            target = raw-lines[mask]
            for _ in range(2):
                weight = np.minimum(1.0, 2.8*sigma/np.maximum(np.abs(target-design@coeff), 1e-12))
                coeff = solve(design.T@(weight[:, None]*design)+ridge,
                              design.T@(weight*target), assume_a='pos', check_finite=False)
            residual = target-design@coeff
    noise = max(0.0015, 1.4826*np.median(np.abs(residual-np.median(residual))))
    return basis@coeff+lines, noise
PY
python3 - <<'PY'
p='gaussian_renderer/__init__.py'
s=open(p).read().replace('    raise NotImplementedError','''    from .acquisition import Acquisition, background_basis, scaffold_image

    side = scan['image'].shape[-1]
    knots = scan['knots']
    time = scan['time']
    index = np.clip(np.searchsorted(knots, time, side='right') - 1, 0, len(knots)-2)
    fraction = (time-knots[index])/(knots[index+1]-knots[index])
    interpolation = np.column_stack((index, 1.0-fraction, fraction))
    footprint = np.stack([
        scaffold_image(centers, along, across, scan['branch'], side)
        for centers, along, across in zip(uv, axial, radial)
    ])
    return Acquisition(uv, axial, radial, interpolation, footprint, background_basis(side))''')
open(p,'w').write(s)
PY
cat > scene/dynamic_fit.py <<'PY'
"""Bounded joint reconstruction over the acquisition times."""

import numpy as np
from scipy.linalg import solve

from gaussian_renderer.acquisition import estimate_background, frame_equations, initial_shift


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
        spatial[np.ix_(indices, indices)] = difference_penalty(len(indices), .045, 1.65)
    prior[:n*knots, :n*knots] = (
        np.kron(difference_penalty(knots, .008, .085), np.eye(n))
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


def bounded_step(hessian, gradient, current, lower, upper, locked):
    """Solve a local box-constrained quadratic by active-set refinement."""
    at_lower = current <= lower + 1e-10
    at_upper = current >= upper - 1e-10
    fixed = locked | (at_lower & (gradient <= 0)) | (at_upper & (gradient >= 0))
    step = np.zeros_like(current)
    for iteration in range(3):
        free = np.flatnonzero(~fixed)
        if free.size:
            submatrix = hessian[np.ix_(free, free)]
            rhs = gradient[free]
            bound = np.flatnonzero(fixed & (step != 0))
            if len(bound):
                rhs -= hessian[np.ix_(free, bound)] @ step[bound]
            step[free] = solve(submatrix, rhs, assume_a='pos', check_finite=False)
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
    center = np.r_[np.zeros(width_start), np.ones(b+2*frames)]
    center[shift_start:] = 0.0
    lower = np.r_[np.zeros(width_start), np.full(b, .6), np.full(2*frames, -2.)]
    upper = np.r_[np.full(width_start, .8), np.full(b, 1.4), np.full(2*frames, 2.)]
    prior = prior_matrix(branch, knots, frames)
    stat_weight = np.clip((.011/noise)**2, .18, 7.0)
    baseline = scan['base']

    for iteration in range(13):
        p = current[:width_start].reshape(knots, n)
        radius = current[width_start:shift_start]
        shifts = current[shift_start:].reshape(frames, 2)
        hessian = prior.copy()
        gradient = -(prior @ (current-center))
        for f, (index, left, right) in enumerate(state.interpolation):
            k = int(index)
            opacity = baseline+left*p[k]+right*p[k+1]
            normal, score, _, _ = frame_equations(
                state.uv[f], state.axial[f], state.radial[f], branch, radius, shifts[f],
                opacity, observation[f], noise[f], max(2.8, 11.0-1.6*iteration),
                stat_weight[f], side,
            )
            add_frame(hessian, gradient, normal, score, n, k, (left, right),
                      width_start, shift_start+2*f)

        shrinkage = .0025 if iteration < 4 else .0020 + .0045*np.exp(-p.ravel()/.028)
        gradient[:width_start] -= shrinkage
        damping = np.full(len(current), .065 if iteration < 4 else .012)
        damping[width_start:shift_start] = .09 if iteration < 5 else .022
        damping[shift_start:] = .022 if iteration < 5 else .002
        hessian.flat[::len(current)+1] += damping

        locked = np.zeros(len(current), bool)
        if iteration == 0:
            locked[width_start:] = True
        step = bounded_step(hessian, gradient, current, lower, upper, locked)
        speed = np.array([max(np.max(np.abs(step[:width_start]))/.19,
                              np.max(np.abs(step[width_start:shift_start]))/.19,
                              np.max(np.abs(step[shift_start:]))/.85, 1.)])
        current = np.clip(current+step/speed[0], lower, upper)
        if iteration >= 7 and np.max(np.abs(step)) < .0007:
            break

    return (current[:width_start].reshape(knots, n).T.copy(),
            current[width_start:shift_start].copy(),
            current[shift_start:].reshape(frames, 2).copy())
PY
python3 - <<'PY'
p='scene/gaussian_model.py'
s=open(p).read().replace('    def fit(self, state):','    def fit(self, state):').replace('        raise NotImplementedError','''        from .dynamic_fit import reconstruct

        opacity, radius, shift = reconstruct(self.scan, state)
        self._time_opacity = opacity
        return opacity, radius, shift''')
open(p,'w').write(s)
PY
cat > scene/bolus.py <<'PY'
"""A soft passage prior for under-observed opacity knots."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares
from scipy.special import expit


def pulse_and_jacobian(parameters, time, position):
    # Smoothly varying amplitude, arrival time, dispersion and asymmetric
    # washout, plus a weaker return with a separate dispersion.
    x = position[None, :]
    t = time[:, None]
    a, a1, a2, center, delay, width, spread, skew, late, late1, lag, late_width = parameters
    amplitude = np.exp(a+a1*x+a2*x*x)
    arrival = center+delay*x
    sigma = np.exp(width+spread*x)
    z = (t-arrival)/sigma
    transition = np.tanh(z)
    u = z*np.exp(-skew*transition)
    primary = amplitude*np.exp(-.5*u*u)
    grad_z = -primary*u*u*(1-skew*z*(1-transition**2))
    return_amp = np.exp(late+late1*x)
    return_sigma = np.exp(late_width)
    v = (t-arrival-lag)/return_sigma
    secondary = return_amp*np.exp(-.5*v*v)
    late_center = secondary*v/return_sigma
    center_grad = -grad_z*(np.exp(-skew*transition)/np.exp(-skew*transition))/sigma + late_center
    width_grad = -grad_z*z
    jac = np.stack([
        primary, primary*x, primary*x*x, center_grad, center_grad*x,
        width_grad, width_grad*x, primary*u*u*transition,
        secondary, secondary*x, late_center, secondary*v*v,
    ], axis=-1)
    return (primary+secondary).ravel(), jac.reshape(-1, len(parameters))


LOWER = np.array([-4., -1.4, -.9, -.09, -.12, -3.55, -.65, -.48, -8., -1.5, .21, -3.2])
UPPER = np.array([-.12, 1.4, .9, .85, .23, -1.55, .65, .75, -1.35, 1.5, .72, -1.15])
STRENGTH = np.array([0., .025, .06, 0., .035, .01, .055, .11, .007, .055, .022, .016])


def passage_prior(branch, time, p, hessian, gradient, prior_parameters):
    n = len(branch)
    knot_count = len(time)
    reference = np.empty_like(p)
    strength = np.empty_like(p)
    for b in range(branch[-1]+1):
        rows = np.flatnonzero(branch == b)
        position = np.linspace(-.5, .5, len(rows))
        indices = (np.arange(knot_count)[:, None]*n+rows).ravel()
        values = p[indices]
        data_hessian = hessian[np.ix_(indices, indices)].copy()
        data_hessian.flat[::len(indices)+1] += .025
        factor = cholesky(data_hessian, check_finite=False)
        target = factor@values + solve_triangular(
            factor.T, gradient[indices], lower=True, check_finite=False
        )
        start = prior_parameters[b]
        if start is None:
            curve = values.reshape(knot_count, len(rows)).mean(axis=1)
            peak = np.argmax(curve)
            start = np.array([np.log(max(.03, curve[peak])), -.2, 0.,
                              time[peak], .08, np.log(.09), 0., .12,
                              np.log(max(.005, curve[-2])), 0., .40, np.log(.12)])
        start = np.clip(start, LOWER+1.e-7, UPPER-1.e-7)
        typical = start.copy()
        typical[[1, 2, 4, 6, 7, 9, 10, 11]] = [-.2, 0., .07, 0., .12, 0., .40, np.log(.12)]

        def fun(params):
            model, _ = pulse_and_jacobian(params, time, position)
            return np.r_[factor@model-target, STRENGTH*(params-typical)]

        def jac(params):
            _, derivative = pulse_and_jacobian(params, time, position)
            return np.vstack((factor@derivative, np.diag(STRENGTH)))

        fit = least_squares(fun, start, jac=jac, bounds=(LOWER, UPPER),
                            max_nfev=13, ftol=.002)
        prior_parameters[b] = fit.x
        model, _ = pulse_and_jacobian(fit.x, time, position)
        reference[indices] = model
        # A discrepancy with a well-observed fit gives that segment more
        # freedom to depart from the shared passage profile.
        mismatch = np.sqrt(np.mean((factor@(model-values))**2))
        blend = .38 / (1+(mismatch/.085)**2)
        strength[indices] = blend*(1+.8*np.exp(-model/.025))
    return reference, strength
PY
python3 - <<'PY'
p='scene/bolus.py'
s=open(p).read().replace('from scipy.special import expit\n','').replace('-grad_z*(np.exp(-skew*transition)/np.exp(-skew*transition))/sigma','-grad_z/sigma')
open(p,'w').write(s)
p='scene/dynamic_fit.py'
s=open(p).read().replace('from scipy.linalg import solve','from scipy.linalg.lapack import dposv\nfrom threadpoolctl import threadpool_limits\n\nfrom .bolus import passage_prior')
s=s.replace('.045, 1.65','.025, .75').replace('.008, .085','.003, .027')
s=s.replace('step[free] = solve(submatrix, rhs, assume_a=\'pos\', check_finite=False)', '_, solution, _ = dposv(submatrix, rhs, lower=True, overwrite_a=True, overwrite_b=True)\n            step[free] = solution')
s=s.replace('def reconstruct(scan, state):','def reconstruct(scan, state):\n    with threadpool_limits(limits=1, user_api=\'blas\'):\n        return fit_scene(scan, state)\n\n\ndef fit_scene(scan, state):')
s=s.replace('    for iteration in range(13):','    prior_parameters = [None]*b\n    for iteration in range(12):')
s=s.replace('        shrinkage =', '''        if iteration >= 4:
            if iteration in (4, 6, 8, 10):
                reference, strength = passage_prior(
                    branch, scan['knots'], p.ravel(),
                    hessian[:width_start, :width_start]-prior[:width_start, :width_start],
                    (gradient+prior@(current-center))[:width_start], prior_parameters,
                )
            gradient[:width_start] -= strength*(p.ravel()-reference)
            hessian.flat[:width_start*(len(current)+1):len(current)+1] += strength

        shrinkage =''')
s=s.replace('        speed = np.array([max(np.max(np.abs(step[:width_start]))/.19,\n                              np.max(np.abs(step[width_start:shift_start]))/.19,\n                              np.max(np.abs(step[shift_start:]))/.85, 1.)])\n        current = np.clip(current+step/speed[0], lower, upper)', '''        speed = max(np.max(np.abs(step[:width_start]))/.21,
                    np.max(np.abs(step[width_start:shift_start]))/.20,
                    np.max(np.abs(step[shift_start:]))/.88, 1.)
        current = np.clip(current+step/speed, lower, upper)''')
open(p,'w').write(s)
PY
sed -i "s/blend = .38/blend = 1.30/; s/mismatch\/.085/mismatch\/.067/" scene/bolus.py
sed -i "s/\.003, \.027/.002, .014/" scene/dynamic_fit.py
sed -i 's/blend = 1.30/blend = .48/; s/mismatch\/.067/mismatch\/.085/' scene/bolus.py
python3 - <<'PY'
p='scene/dynamic_fit.py'
s=open(p).read().replace('from scipy.linalg.lapack import dposv','from scipy.linalg import cho_factor, cho_solve\nfrom scipy.linalg.lapack import dposv')
s=s.replace('    step = np.zeros_like(current)\n    for iteration', '    step = np.zeros_like(current)\n    for iteration')
s=s.replace('    prior_parameters = [None]*b','''    prior_parameters = [None]*b
    spatial_profile = .020*np.eye(n)
    for segment in range(b):
        rows = np.flatnonzero(branch == segment)
        spatial_profile[np.ix_(rows, rows)] += difference_penalty(len(rows), .012, .32)
    basis = state.background_basis
    field_ridge = 2.0*np.eye(basis.shape[1])''')
s=s.replace('        for f, (index, left, right) in enumerate(state.interpolation):','''        profile = np.zeros((b+2*frames, b+2*frames))
        profile_score = np.zeros(b+2*frames)
        for f, (index, left, right) in enumerate(state.interpolation):''')
s=s.replace('            normal, score, _, _ = frame_equations(', '            normal, score, prediction, _ = frame_equations(')
s=s.replace('                      width_start, shift_start+2*f)\n', '''                      width_start, shift_start+2*f)
            if iteration >= 3:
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
''')
s=s.replace('        step = bounded_step(hessian, gradient, current, lower, upper, locked)','''        if iteration >= 3:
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
        step = bounded_step(hessian, gradient, current, lower, upper, locked)
        if iteration >= 3:
            step[width_start:] = geometry_step''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='scene/bolus.py'
s=open(p).read().replace('from scipy.linalg import cholesky, solve_triangular','from scipy.linalg import cholesky, solve_triangular\nfrom scipy.linalg.lapack import dposv')
start=s.index('    reference = np.empty_like(p)')
s=s[:start]+'''    count = branch[-1]+1
    coordinates = []
    for b in range(count):
        rows = np.flatnonzero(branch == b)
        positions = np.linspace(-.5, .5, len(rows))
        indices = (np.arange(knot_count)[:, None]*n+rows).ravel()
        coordinates.append((indices, positions))

    if prior_parameters[0] is None:
        for b, (indices, positions) in enumerate(coordinates):
            values = p[indices]
            data_hessian = hessian[np.ix_(indices, indices)].copy()
            data_hessian.flat[::len(indices)+1] += .04
            factor = cholesky(data_hessian, check_finite=False)
            target = factor@values + solve_triangular(
                factor.T, gradient[indices], lower=True, check_finite=False
            )
            curve = values.reshape(knot_count, len(positions)).mean(axis=1)
            peak = np.argmax(curve)
            start = np.array([np.log(max(.03, curve[peak])), -.2, 0.,
                              time[peak], .08, np.log(.09), 0., .12,
                              np.log(max(.005, curve[-2])), 0., .40, np.log(.12)])
            start = np.clip(start, LOWER+1.e-7, UPPER-1.e-7)

            def fun(params):
                model, _ = pulse_and_jacobian(params, time, positions)
                return np.r_[factor@model-target, STRENGTH*(params-start)]

            def jac(params):
                _, derivative = pulse_and_jacobian(params, time, positions)
                return np.vstack((factor@derivative, np.diag(STRENGTH)))

            fit = least_squares(fun, start, jac=jac, bounds=(LOWER, UPPER),
                                max_nfev=18, ftol=.001)
            prior_parameters[b] = fit.x

    parameters = np.array(prior_parameters).ravel()
    width = len(LOWER)
    lower = np.tile(LOWER, count)
    upper = np.tile(UPPER, count)
    typical = parameters.reshape(count, width).copy()
    typical[:, [1, 2, 4, 6, 7, 9, 10, 11]] = [-.2, 0., .07, 0., .12, 0., .40, np.log(.12)]
    regularization = np.tile(STRENGTH**2, count)
    typical = typical.ravel()

    def evaluate(params, derivative=False):
        model = np.empty_like(p)
        jacobian = np.zeros((len(p), len(params))) if derivative else None
        for b, (indices, positions) in enumerate(coordinates):
            cols = slice(b*width, (b+1)*width)
            model[indices], local = pulse_and_jacobian(params[cols], time, positions)
            if derivative:
                jacobian[indices, cols] = local
        return model, jacobian

    for iteration in range(5):
        model, jacobian = evaluate(parameters, True)
        delta = model-p
        local_gradient = gradient-hessian@delta
        score = jacobian.T@local_gradient - regularization*(parameters-typical)
        free = ~(((parameters <= lower+1e-8) & (score < 0))
                 | ((parameters >= upper-1e-8) & (score > 0)))
        j = jacobian[:, free]
        projected = j.T@(hessian@j)
        projected.flat[::len(projected)+1] += regularization[free]+.015
        _, change, _ = dposv(projected, score[free], lower=True,
                             overwrite_a=True, overwrite_b=True)
        step = np.zeros_like(parameters)
        step[free] = change
        step /= max(1., np.max(np.abs(step))/.33)
        objective = -delta@(gradient+local_gradient) + np.sum(
            regularization*(parameters-typical)**2
        )
        for fraction in (1., .5, .25, .125):
            proposal = np.clip(parameters+fraction*step, lower, upper)
            candidate, _ = evaluate(proposal)
            diff = candidate-p
            candidate_objective = diff@(hessian@diff-2*gradient) + np.sum(
                regularization*(proposal-typical)**2
            )
            if candidate_objective < objective:
                parameters = proposal
                break
        if np.max(np.abs(step)) < .004:
            break

    prior_parameters[:] = list(parameters.reshape(count, width))
    reference, _ = evaluate(parameters)
    strength = np.empty_like(p)
    for indices, _ in coordinates:
        diff = reference[indices]-p[indices]
        energy = diff@hessian[np.ix_(indices, indices)]@diff
        mismatch = np.sqrt(max(energy, 0.0)/len(indices))
        blend = .60 / (1+(mismatch/.080)**2)
        strength[indices] = blend*(1+.8*np.exp(-reference[indices]/.025))
    return reference, strength
'''
open(p,'w').write(s)
PY
sed -i 's/grad_z = -primary\*u\*u\*(1-skew\*z\*(1-transition\*\*2))/grad_z = -primary*u*np.exp(-skew*transition)*(1-skew*z*(1-transition**2))/' scene/bolus.py
python3 - <<'PY'
p='gaussian_renderer/acquisition.py'
s=open(p).read().replace('@njit\ndef line_candidates','@njit(fastmath=True)\ndef line_candidates').replace('    best_score = 0.0\n    best_angle', '    kernel = np.exp(-0.5*(np.arange(321)/128.)**2)\n    best_score = 0.0\n    best_angle').replace('                d = (i-coord)/1.0\n                g = np.exp(-0.5*d*d)', '                g = kernel[int(abs(i-coord)*128.0+0.5)]')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='scene/dynamic_fit.py'
s=open(p).read().replace('from scipy.linalg.lapack import dposv','from scipy.linalg.lapack import dpbsv, dposv\nfrom numba import njit')
s=s.replace('def bounded_step(hessian, gradient, current, lower, upper, locked):','''@njit
def packed_lower_band(hessian, indices, bandwidth):
    packed = np.zeros((bandwidth+1, len(indices))).T
    for j, col in enumerate(indices):
        for i in range(j, min(j+bandwidth+1, len(indices))):
            row = indices[i]
            if row-col > bandwidth:
                break
            packed[j, i-j] = hessian[row, col]
    return packed.T


def bounded_step(hessian, gradient, current, lower, upper, locked, bandwidth=None):''')
s=s.replace('            submatrix = hessian[np.ix_(free, free)]\n','')
s=s.replace('            _, solution, _ = dposv(submatrix, rhs, lower=True, overwrite_a=True, overwrite_b=True)','''            if bandwidth is None:
                submatrix = hessian[np.ix_(free, free)]
                _, solution, _ = dposv(submatrix, rhs, lower=True, overwrite_a=True,
                                       overwrite_b=True)
            else:
                packed = packed_lower_band(hessian, free, bandwidth)
                _, solution, _ = dpbsv(packed, rhs[:, None], lower=True,
                                       overwrite_ab=True, overwrite_b=True)
                solution = solution[:, 0]''')
s=s.replace('        step = bounded_step(hessian, gradient, current, lower, upper, locked)','''        step = bounded_step(hessian, gradient, current, lower, upper, locked,
                            bandwidth=2*n if iteration >= 3 else None)''')
open(p,'w').write(s)
p='gaussian_renderer/acquisition.py'
s=open(p).read().replace('    objective = 0.0\n','').replace('        objective += statistical_weight * (residual**2 if abs(residual) <= threshold\n                                            else threshold*(2*abs(residual)-threshold))\n','').replace('return normal, gradient, prediction, objective','return normal, gradient, prediction')
open(p,'w').write(s)
p='scene/dynamic_fit.py'
s=open(p).read().replace('normal, score, prediction, _ =','normal, score, prediction =')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='scene/bolus.py'
s=open(p).read().replace('import numpy as np','import numpy as np\nfrom numba import njit')
point=s.index('def passage_prior(')
s=s[:point]+'''@njit
def project_hessian(hessian, jacobian, branch, branch_count):
    """Apply the opacity normal matrix to the branch-local pulse derivatives."""
    n = len(branch)
    rows, width = jacobian.shape
    intermediate = np.zeros((rows, branch_count*width))
    for i in range(rows):
        knot = i//n
        for j in range(max(0, (knot-1)*n), min(rows, (knot+2)*n)):
            value = hessian[i, j]
            if value != 0.0:
                start = branch[j % n]*width
                for w in range(width):
                    intermediate[i, start+w] += value*jacobian[j, w]
    projected = np.zeros((branch_count*width, branch_count*width))
    for i in range(rows):
        start = branch[i % n]*width
        for w in range(width):
            for j in range(branch_count*width):
                projected[start+w, j] += jacobian[i, w]*intermediate[i, j]
    return projected


'''+s[point:]
s=s.replace('jacobian = np.zeros((len(p), len(params))) if derivative else None','jacobian = np.empty((len(p), width)) if derivative else None').replace('jacobian[indices, cols] = local','jacobian[indices] = local')
s=s.replace('        score = jacobian.T@local_gradient - regularization*(parameters-typical)','''        score = -regularization*(parameters-typical)
        for b, (indices, _) in enumerate(coordinates):
            score[b*width:(b+1)*width] += jacobian[indices].T@local_gradient[indices]''')
s=s.replace('        j = jacobian[:, free]\n        projected = j.T@(hessian@j)','        projected = project_hessian(hessian, jacobian, branch, count)[np.ix_(free, free)]')
open(p,'w').write(s)
PY
rg --files || find . -type f | sort
python3 - <<'PY'
p='gaussian_renderer/acquisition.py'
s=open(p).read().replace('def line_candidates(x, y, residual, weight, cosines, sines, bins, offset):','def line_candidates(x, y, residual, cosines, sines, bins, offset):').replace('g * weight[j] * residual[j]','g * residual[j]').replace('g*g * weight[j]','g*g').replace('def estimate_background(image, basis, footprint, detect_lines=True):','def estimate_background(image, basis, footprint):').replace('    if detect_lines and len(raw) >= 180:','    if len(raw) >= 180:').replace('x, y, residual, np.ones_like(raw), cosines, sines, 2*offset+1, offset','x, y, residual, cosines, sines, 2*offset+1, offset')
s=s.replace('    scores = np.empty((5, 5))\n    for row', '    scores = np.empty((5, 5))\n    padded = np.pad(template, 2)\n    side = image.shape[0]\n    for row').replace('            aligned = np.roll(template, (row, col), axis=(0, 1))','            y, x = 2-row, 2-col\n            aligned = padded[y:y+side, x:x+side]')
open(p,'w').write(s)
p='scene/dynamic_fit.py'
s=open(p).read().replace('from scipy.linalg import cho_factor, cho_solve\nfrom scipy.linalg.lapack import dpbsv, dposv\nfrom numba import njit','from numba import njit\nfrom scipy.linalg import cho_factor, cho_solve\nfrom scipy.linalg.lapack import dpbsv, dposv').replace('from .bolus import passage_prior\n\nfrom gaussian_renderer.acquisition import estimate_background, frame_equations, initial_shift','from gaussian_renderer.acquisition import estimate_background, frame_equations, initial_shift\n\nfrom .bolus import passage_prior')
s=s.replace('    center = np.r_[np.zeros(width_start), np.ones(b+2*frames)]\n    center[shift_start:] = 0.0','    center = np.r_[np.zeros(width_start), np.ones(b), np.zeros(2*frames)]')
s=s.replace('            if iteration >= 3:\n                x = normal[:n, n:]','''            if iteration >= 3:
                # Profile out instantaneous opacity changes when calibrating geometry.
                # This prevents a restrictive temporal prior from biasing widths.
                x = normal[:n, n:]''')
s=s.replace('bandwidth=2*n if iteration >= 3 else None','bandwidth=2*n if iteration not in (1, 2) else None')
open(p,'w').write(s)
PY
