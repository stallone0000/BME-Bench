"""A soft passage prior for under-observed opacity knots."""

import numpy as np
from numba import njit
from scipy.linalg import cholesky, solve_triangular
from scipy.linalg.lapack import dposv
from scipy.optimize import least_squares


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
    grad_z = -primary*u*np.exp(-skew*transition)*(1-skew*z*(1-transition**2))
    return_amp = np.exp(late+late1*x)
    return_sigma = np.exp(late_width)
    v = (t-arrival-lag)/return_sigma
    secondary = return_amp*np.exp(-.5*v*v)
    late_center = secondary*v/return_sigma
    center_grad = -grad_z/sigma + late_center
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


@njit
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


def passage_prior(branch, time, p, hessian, gradient, prior_parameters):
    n = len(branch)
    knot_count = len(time)
    count = branch[-1]+1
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
        jacobian = np.empty((len(p), width)) if derivative else None
        for b, (indices, positions) in enumerate(coordinates):
            cols = slice(b*width, (b+1)*width)
            model[indices], local = pulse_and_jacobian(params[cols], time, positions)
            if derivative:
                jacobian[indices] = local
        return model, jacobian

    for iteration in range(5):
        model, jacobian = evaluate(parameters, True)
        delta = model-p
        local_gradient = gradient-hessian@delta
        score = -regularization*(parameters-typical)
        for b, (indices, _) in enumerate(coordinates):
            score[b*width:(b+1)*width] += jacobian[indices].T@local_gradient[indices]
        free = ~(((parameters <= lower+1e-8) & (score < 0))
                 | ((parameters >= upper-1e-8) & (score > 0)))
        projected = project_hessian(hessian, jacobian, branch, count)[np.ix_(free, free)]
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
