from math import comb
from scipy.linalg import solveh_banded
from scipy.ndimage import uniform_filter1d
from threadpoolctl import threadpool_limits

n = len(eeg)
if not n:
    return np.empty((0, 12)), np.empty((0, 2))

def basis(state):
    harmonics = np.arange(1, 4)
    phase = state[:, (0, 2), None] * harmonics
    unit = np.stack((np.cos(phase), np.sin(phase)), axis=-1)
    amplitude = state[:, (1, 3), None, None]
    coefficients = amplitude * unit
    tangent = amplitude * harmonics[None, None, :, None] * np.stack(
        (-unit[..., 1], unit[..., 0]), axis=-1
    )
    return coefficients.reshape(n, 12), unit.reshape(n, 2, 6), tangent.reshape(n, 2, 6)

def smooth_system(info, rhs, point, scale, cutoff, adapt=None, ridge=0.0, gap_prior=None):
    # Store the block-diagonal observation and finite-difference prior
    # directly in LAPACK's lower band format.
    width = rhs.shape[1]
    order = min(4, n - 1)
    band = np.zeros((max(width, order * width + 1), n * width))
    for j in range(width):
        band[j].reshape(n, width)[:, :width-j] = info[:, j + np.arange(width-j), np.arange(width-j)]
    band[0] += np.tile(scale * (ridge + 1e-8), n)
    force = rhs.copy()
    priors = [(order, cutoff, adapt)]
    if gap_prior is not None and n > 2:
        priors.append((2, 1.45, gap_prior))
    for order, frequency, local_weight in priors:
        if order == 0:
            continue
        stencil = np.array([(-1)**(order-j) * comb(order, j) for j in range(order+1)])
        count = n - order
        penalty = np.broadcast_to(scale / (2 * np.sin(np.pi * frequency / 100))**(2*order),
                                  (count, width))
        if local_weight is not None:
            penalty = penalty * local_weight
        increments = np.diff(point, n=order, axis=0) * penalty
        for j, left in enumerate(stencil):
            force[j:j+count] -= left * increments
            for k in range(j, order + 1):
                band[(k-j)*width].reshape(n, width)[j:j+count] += left * stencil[k] * penalty
    return solveh_banded(band, force.ravel(), lower=True, check_finite=False).reshape(n, width)

valid = np.isfinite(eeg)
y = np.where(valid, eeg / sigma, 0.0)
motor = lead / sigma[:, None]
motion = gradient / sigma[None, :, None]

with threadpool_limits(limits=1, user_api='blas'):
    u, s, _ = np.linalg.svd(nuisance / sigma[:, None], full_matrices=False)
    background = u[:, s > s[0] * 1e-10]
    rank = background.shape[1]
    residual_scale = np.sqrt(np.maximum(0.25, 1 - np.sum(background**2, axis=1)))
    background = np.broadcast_to(background, (n, 59, rank))
    observed = valid.astype(float)

    def profile(design, error, weights):
        # Eliminate the per-frame nuisance amplitudes by a Schur complement.
        joint = np.concatenate((background, design, error[..., None]), axis=2)
        normal = joint.transpose(0, 2, 1) @ (weights[..., None] * joint)
        nuisance_info = normal[:, :rank, :rank] + 1e-7 * np.eye(rank)
        projection = np.linalg.solve(nuisance_info, normal[:, :rank, rank:])
        reduced = normal[:, rank:, rank:] - normal[:, rank:, :rank] @ projection
        residual = error - (background @ projection[..., -1:])[..., 0]
        return reduced[:, :-1, :-1], reduced[:, :-1, -1], residual

    def sensor_weights(residual, persistent):
        normalized = np.where(valid, residual / residual_scale, 0)
        # Bounded influence for individual transients and reduced
        # precision for electrodes with sustained signed residuals.
        instant = np.minimum(1, 2.6 / np.maximum(np.abs(normalized), 1e-12))
        if not persistent:
            return valid * instant
        reliability = np.ones_like(normalized)
        for size in (11, 35, 85):
            coverage = uniform_filter1d(observed, size, axis=0, mode='constant') * size
            signed = uniform_filter1d(np.clip(normalized, -4, 4), size, axis=0, mode='constant') * size
            significance = np.abs(signed) / np.sqrt(np.maximum(coverage, 1))
            excess = np.maximum(significance - 2.4, 0) / 1.8
            reliability = np.minimum(reliability, 1 / (1 + excess**2))
        return valid * instant * reliability * np.minimum(1, 4.5 / np.maximum(np.abs(normalized), 1e-12))**2

    design = np.broadcast_to(motor, (n, 59, 12))
    linear = np.zeros((n, 12))
    weights = observed
    scale = np.maximum(np.sum(motor**2, axis=0), 1e-6)
    for _ in range(5):
        info, rhs, residual = profile(design, y - linear @ motor.T, weights)
        linear += smooth_system(info, rhs - 0.008 * scale * linear,
                                linear, scale, 7.0, ridge=0.008)
        weights = sensor_weights(residual, False)

    # A cadence-constrained circular path gives a continuous phase
    # initialization even where there was no usable frame.
    grid = np.arange(320) * (2 * np.pi / 320)
    harmonic_grid = grid[:, None] * np.arange(1, 4)
    templates = np.stack((np.cos(harmonic_grid), np.sin(harmonic_grid)), axis=-1).reshape(-1, 6)
    steps = np.arange(1, 7)
    origins = (np.arange(len(grid))[None, :] - steps[:, None]) % len(grid)
    state = np.zeros((n, 6))
    for side in range(2):
        block = linear[:, 6*side:6*side+6]
        amplitude = block @ templates.T / 3
        emission = np.clip(amplitude, -1.5, 1.5)
        history = np.zeros((n, len(grid)), dtype=np.int8)
        cost = emission[0]
        for i in range(1, n):
            candidates = cost[origins] - 0.002 * (steps[:, None] - 3.4)**2
            best = np.argmax(candidates, axis=0)
            history[i] = best
            cost = candidates[best, np.arange(len(grid))] + emission[i]
        path = np.empty(n, dtype=int)
        path[-1] = np.argmax(cost)
        for i in range(n-1, 0, -1):
            path[i-1] = origins[history[i, path[i]], path[i]]
        state[:, 2*side] = np.unwrap(grid[path])
        state[:, 2*side+1] = np.clip(amplitude[np.arange(n), path], 0.5, 1.35)
    state[:, 2] += 2 * np.pi * np.round((np.pi - np.median(state[:, 2] - state[:, 0])) / (2 * np.pi))

    def model(point):
        z, unit, tangent = basis(point)
        displaced = motor + np.einsum('ti,ijk->tjk', point[:, 4:], motion)
        maps = displaced.reshape(n, 59, 2, 6)
        derivatives = np.empty((n, 59, 6))
        derivatives[:, :, :4:2] = np.einsum('tcsk,tsk->tcs', maps, tangent)
        derivatives[:, :, 1:4:2] = np.einsum('tcsk,tsk->tcs', maps, unit)
        derivatives[:, :, 4:] = np.einsum('tq,icq->tci', z, motion)
        return derivatives, y - np.einsum('tcq,tq->tc', displaced, z)

    weights = observed
    cutoff = np.array([2.32, 2.12, 2.32, 2.12, 1.92, 1.92])
    limits = np.array([0.18, 0.30, 0.18, 0.30, 0.85, 0.85])
    adapt = None
    average_sites = uniform_filter1d(valid.sum(axis=1).astype(float), 25, mode='nearest')
    coverage = average_sites / max(1, np.quantile(average_sites, 0.75))
    gap_strength = np.clip((0.76 - coverage) / 0.5, 0, 1)
    # Low-coverage intervals need additional control of curvature.
    gap_prior = gap_strength[1:-1, None] * np.array([0.15, 0.2, 0.15, 0.2, 1.0, 1.0])
    for iteration in range(22):
        design, error = model(state)
        info, rhs, residual = profile(design, error, weights)
        weights = sensor_weights(residual, iteration >= 4)
        info, rhs, residual = profile(design, error, weights)
        scale = np.maximum(np.median(np.diagonal(info, axis1=1, axis2=2), axis=0), 1e-6)
        if iteration == 8:
            # Compare pilot curvature to the noise passed by its smoother.
            fourth = np.diff(state, n=4, axis=0)
            difference = (2 * np.sin(np.linspace(0, np.pi / 2, 2048)))[:, None]**8
            passband = (2 * np.sin(np.pi * cutoff / 100))**8
            noise = np.mean(difference / (1 + difference / passband)**2, axis=0) / scale
            target = np.array([1.71, 1.59, 1.71, 1.59, 1.53, 1.53])
            typical = np.array([640, 160, 640, 160, 1.7, 1.7])
            cutoff = target * np.clip((scale / typical)**0.07, 0.84, 1.17)
            if len(fourth):
                energy = uniform_filter1d(fourth**2, 31, axis=0, mode='nearest')
                baseline = np.maximum(noise, np.median(energy, axis=0))
                relative = energy / np.maximum(baseline, 1e-22)
                adapt = 1 / np.clip(relative / 3, 1, 8)
                edge_fade = np.minimum(1.0, np.minimum(np.arange(len(fourth)), np.arange(len(fourth))[::-1]) / 30)
                supported = np.clip((coverage[2:-2] - 0.65) / 0.25, 0, 1)
                adapt = 1 + (edge_fade * supported)[:, None] * (adapt - 1)
        # Soft bounds stabilize nonlinear iterations in dropouts.
        gap = state[:, 2] - state[:, 0] - np.pi
        correction = gap - np.clip(gap, -0.5, 0.5)
        coupling = np.sqrt(scale[0] * scale[2]) * (np.abs(correction) > 0)
        rhs[:, 0] += coupling * correction
        rhs[:, 2] -= coupling * correction
        info[:, 0, 0] += coupling
        info[:, 2, 2] += coupling
        info[:, 0, 2] -= coupling
        info[:, 2, 0] -= coupling
        delta = smooth_system(info, rhs, state, scale, cutoff, adapt,
                              ridge=0.06 if iteration < 5 else 0.003, gap_prior=gap_prior)
        step = min(1.0, 1 / max(1.0, np.quantile(np.abs(delta) / limits, 0.99)))
        state += np.clip(step * delta, -2 * limits, 2 * limits)
        state[:, (1, 3)] = np.clip(state[:, (1, 3)], 0.42, 1.43)
        state[:, 4:] = np.clip(state[:, 4:], -5, 5)

    state[:, (1, 3)] = np.clip(state[:, (1, 3)], 0.5, 1.35)
    z, _, _ = basis(state)
    return z, state[:, 4:].copy()
