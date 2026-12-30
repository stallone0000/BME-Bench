"""Magnitude-only calibration of one phantom."""
import numpy as np
from scipy.linalg import helmert
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr

SECTORS = 16
CONTRAST = helmert(SECTORS).T
SLOTS = np.arange(7)
SLOT_TIME = SLOTS - 3
CLEAN = (SLOTS[:, None] + np.arange(2, 7)) % 7
IMPULSES = (SLOTS[:, None] + np.arange(2)) % 7
SLOT_BY_SLIP = (SLOTS[:, None] + SLOTS) % 7
QUAD_NODES, QUAD_WEIGHTS = np.polynomial.legendre.leggauss(14)


def sector_response(frequency, delay, log_tx):
    """Complex transmission versus frequency in MHz and delay in microseconds."""
    return np.exp(frequency[:, None] * (log_tx / 0.4 + 2j * np.pi * delay))


def magnitude(rows, gain, derivative=False):
    contributions = rows * gain
    total = contributions.sum(axis=-1)
    pressure = np.abs(total)
    if not derivative:
        return pressure
    reference = total.conj() / np.maximum(pressure, 1e-15)
    rotated = contributions * reference[..., None]
    return pressure, rotated


def impulse_density(residual, sigma, lower):
    """Gaussian-convolved signed uniform interval mass and prediction derivative."""
    radius = np.abs(residual)
    low = (lower - radius) / sigma
    high = (0.14 - radius) / sigma
    # Use the reflected CDF difference when both endpoints are positive.
    mass = np.where(low > 0, ndtr(-low) - ndtr(-high), ndtr(high) - ndtr(low))
    derivative = (np.exp(-0.5 * high**2) - np.exp(-0.5 * low**2))
    derivative *= np.sign(residual) / (np.sqrt(2 * np.pi) * sigma)

    # The opposite-sign interval matters when its tail reaches zero.
    opposite_low = (-0.14 - radius) / sigma
    opposite_high = (-lower - radius) / sigma
    mass += ndtr(opposite_high) - ndtr(opposite_low)
    derivative += (np.exp(-0.5 * opposite_high**2) - np.exp(-0.5 * opposite_low**2)
                   ) * np.sign(residual) / (np.sqrt(2 * np.pi) * sigma)
    return mass, derivative


def pilot_likelihood(residual, sigma, outlier_rate):
    gaussian = (1 - outlier_rate) * np.exp(-0.5 * (residual / sigma)**2)
    impulse, slope = impulse_density(residual, sigma, 0.04)
    scale = outlier_rate * np.sqrt(2 * np.pi) * sigma / 0.20
    density = np.maximum(gaussian + scale * impulse, 1e-250)
    score = (gaussian * residual / sigma**2 + scale * slope) / density
    return -np.log(density), score


def pilot_initialization(rows, readings, sigma, log_limit):
    """Recover a complex gain up to its arbitrary common phase in one band."""
    rms = np.maximum(np.sqrt(np.mean(np.abs(rows)**2, axis=0)), 1e-12)
    normalized = rows / rms
    # Bounded intensity weights limit the effect of corrupted bright readings.
    scale = max(np.median(np.abs(readings)), sigma, 1e-8)
    intensity = np.clip(readings, 0, 2.8 * scale)**2
    weight = intensity - intensity.mean()
    cov = (normalized.conj().T * weight) @ normalized
    _, eigenvectors = np.linalg.eigh(cov)

    best = (np.inf, None)
    for direction in (eigenvectors[:, -1], eigenvectors[:, -2], np.ones(SECTORS)):
        phase = np.angle(direction)
        log_amp = np.zeros(SECTORS)
        for iteration in range(38):
            gain = np.exp(log_amp + 1j * phase)
            pressure, rotated = magnitude(rows, gain, True)
            residual = readings - pressure
            # Start with a convex loss in residual space before rejecting impulses.
            transition = max(2.6 * sigma, 0.009, 0.035 * 0.83**iteration)
            weight = 1 / np.maximum(1, np.abs(residual) / transition)
            jacobian = np.column_stack((-rotated.imag @ CONTRAST, rotated.real))
            normal = (jacobian.T * weight) @ jacobian
            normal.flat[::normal.shape[0] + 1] += 1e-7
            step = np.linalg.solve(normal, jacobian.T @ (weight * residual))
            step /= max(1, np.max(np.abs(step)) / 0.65)
            phase += CONTRAST @ step[:15]
            log_amp = np.clip(log_amp + step[15:], -log_limit * 0.8, log_limit * 0.55)
            if iteration >= 10 and np.linalg.norm(step) < 1e-4:
                break

        # Polish with the Gaussian and impulse mixture once the phase is stable.
        def objective(params):
            phase_step = CONTRAST @ params[:15]
            gain = np.exp(params[15:] + 1j * (phase + phase_step))
            pressure, rotated = magnitude(rows, gain, True)
            values, score = pilot_likelihood(readings - pressure, sigma, 0.10)
            jacobian = np.column_stack((-rotated.imag @ CONTRAST, rotated.real))
            return values.sum(), -(jacobian.T @ score)

        limits = [(None, None)] * 15 + [(-0.8 * log_limit, 0.55 * log_limit)] * 16
        result = minimize(objective, np.r_[np.zeros(15), log_amp], jac=True,
                          bounds=limits, method="L-BFGS-B",
                          options={"maxiter": 45, "ftol": 2e-9})
        if result.fun < best[0]:
            best = (result.fun, np.exp(result.x[15:] +
                                       1j * (phase + CONTRAST @ result.x[:15])))
        residual = readings - magnitude(rows, best[1])
        if np.mean(np.abs(residual) <= 3.1 * sigma) >= 0.84:
            break
    return best[1]


def unwrap_delays(frequency, independent, pilot_rows, readings, sigma):
    """Resolve band aliases by comparing relative phases across all frequencies."""
    grid = np.linspace(-6.7, 6.7, 671)
    angles = 2 * np.pi * frequency[:, None] * grid
    phasors = np.exp(-1j * angles)
    log_amp = np.average(np.log(np.abs(independent)) / (frequency[:, None] / 0.4),
                         axis=0, weights=(frequency / sigma)**2)
    relative = independent[:, :, None] * independent[:, None, :].conj()
    relative /= np.maximum(np.abs(relative), 1e-15)
    correlation = np.einsum("bsr,bg->srg", relative, phasors).real
    indices = correlation.argmax(axis=-1)
    left = np.take_along_axis(correlation, np.maximum(indices - 1, 0)[..., None],
                              axis=-1)[..., 0]
    right = np.take_along_axis(correlation, np.minimum(indices + 1, len(grid) - 1)[..., None],
                               axis=-1)[..., 0]
    top = correlation.max(axis=-1)
    offset = 0.5 * (right - left) / np.maximum(2 * top - right - left, 1e-12)
    relative_delay = grid[indices] + 0.02 * np.clip(offset, -0.5, 0.5)

    candidates = relative_delay - relative_delay.mean(axis=0)
    responses = sector_response(frequency[:, None], candidates, log_amp[:, None])
    pressure = np.abs(pilot_rows @ responses).transpose(0, 2, 1)
    loss, _ = pilot_likelihood(readings[:, None] - pressure, sigma[:, None, None], 0.10)
    score = loss.sum(axis=(0, 2))
    score += 100 * np.maximum(np.ptp(candidates, axis=0) - 6.7, 0)**2
    return candidates[:, score.argmin()], log_amp


def repair_aliases(frequency, rows, readings, sigma, delay, log_amp):
    """Search full relative-delay intervals when the pilot fit still disagrees."""
    gain = sector_response(frequency, delay, log_amp)
    predicted = magnitude(rows, gain[:, None])
    cutoff = np.maximum(3.2 * sigma, 0.012)
    if np.mean(np.abs(readings - predicted) < cutoff[:, None]) >= 0.84:
        return delay

    delay = delay.copy()
    sector_order = np.argsort(np.sum(np.abs(rows)**2, axis=(0, 1)))[::-1]
    total = (rows * gain[:, None]).sum(axis=-1)
    for _ in range(2):
        previous = delay.copy()
        for sector in sector_order:
            other = np.delete(delay, sector)
            lower = other.max() - 6.7
            upper = other.min() + 6.7
            trials = np.r_[delay[sector], np.linspace(lower, upper, 151)]
            response = np.exp(frequency[:, None] *
                              (log_amp[sector] / 0.4 + 2j * np.pi * trials))
            row = rows[:, :, sector]
            remainder = total - row * gain[:, sector, None]
            pressure = np.abs(remainder[..., None] + row[..., None] * response[:, None])
            residual = (readings[..., None] - pressure) / cutoff[:, None, None]
            score = np.minimum(residual**2, 1).sum(axis=(0, 1))
            best = score.argmin()
            delay[sector] = trials[best]
            gain[:, sector] = response[:, best]
            total = remainder + row * gain[:, sector, None]
        if np.max(np.abs(delay - previous)) < 0.12:
            break
    return delay - delay.mean()


class Bursts:
    """Marginal likelihood over burst slip, corrupted pair, baseline and slope."""

    def __init__(self, readings, sigma):
        self.readings = readings
        self.sigma = sigma
        self.clean_time = SLOT_TIME[CLEAN]
        self.mean_time = self.clean_time.mean(axis=1)
        self.centered_time = self.clean_time - self.mean_time[:, None]
        self.time_norm = (self.centered_time**2).sum(axis=1)
        self.slope_error = sigma / np.sqrt(self.time_norm)
        self.intercept_error = sigma / np.sqrt(5)

    def likelihood(self, predicted):
        # All 49 discrete assignments are screened using only the Gaussian clean
        # shots. Impulse interval mass is at most one, so it cannot rescue a
        # hypothesis whose clean likelihood is already negligible.
        residual = self.readings[:, None, :] - predicted[:, SLOT_BY_SLIP]
        clean = residual[:, :, CLEAN]
        slope = np.sum(clean * self.centered_time, axis=-1) / self.time_norm
        center = clean.mean(axis=-1)
        intercept = center - slope * self.mean_time
        clean_error = clean - center[..., None] - slope[..., None] * self.centered_time
        base = -0.5 * np.sum((clean_error / self.sigma)**2, axis=-1)
        base -= 0.5 * np.log(self.time_norm)

        # Upper-bound the probability of the allowed baseline box by the
        # smaller marginal probability of its two coordinate intervals.
        intercept_error = np.hypot(self.intercept_error, self.mean_time * self.slope_error)
        slope_gap = (np.abs(slope) - 0.01) / self.slope_error
        intercept_gap = (np.abs(intercept) - 0.03) / intercept_error
        upper = base - 0.5 * np.maximum(np.maximum(slope_gap, intercept_gap), 0)**2

        # Try an assignment with plausible impulses first. Its marginal
        # likelihood provides a reference for discarding the other candidates.
        count = len(predicted)
        burst = np.arange(count)
        initial_slope = np.clip(slope, -0.01, 0.01)
        initial_intercept = np.clip(center - initial_slope * self.mean_time,
                                    -0.03, 0.03)
        impulse_size = np.abs(residual[:, :, IMPULSES] - initial_intercept[..., None]
                              - initial_slope[..., None] * SLOT_TIME[IMPULSES])
        gap = impulse_size - np.clip(impulse_size, 0.045, 0.14)
        ranking = upper - 0.25 * np.sum((gap / self.sigma)**2, axis=-1)
        first = ranking.reshape(count, -1).argmax(axis=1)
        slip, pair = np.divmod(first, 7)
        first_log, first_score = self.integrate(
            residual[burst, slip], pair, center[burst, slip, pair],
            slope[burst, slip, pair], base[burst, slip, pair])

        keep = upper >= first_log[:, None, None] - 17
        keep[burst, slip, pair] = False
        other_burst, other_slip, other_pair = np.nonzero(keep)
        marginal, scores = self.integrate(
            residual[other_burst, other_slip], other_pair,
            center[other_burst, other_slip, other_pair],
            slope[other_burst, other_slip, other_pair],
            base[other_burst, other_slip, other_pair])

        logs = np.full((count, 7, 7), -np.inf)
        logs[burst, slip, pair] = first_log
        logs[other_burst, other_slip, other_pair] = marginal
        normalization = logsumexp(logs, axis=(1, 2))
        grad = np.zeros_like(predicted)
        np.add.at(grad, (burst[:, None], SLOT_BY_SLIP[slip]),
                  first_score * np.exp(first_log - normalization)[:, None])
        np.add.at(grad, (other_burst[:, None], SLOT_BY_SLIP[other_slip]),
                  scores * np.exp(marginal - normalization[other_burst])[:, None])
        return -normalization.sum(), grad

    def integrate(self, residual, pair, center, slope, base):
        """Integrate on the clean-shot Gaussian posterior for the electronics."""
        if not len(pair):
            return np.empty(0), np.empty_like(residual)

        slope_error = self.slope_error[pair]
        mean_time = self.mean_time[pair]
        # Choose a window near the box when the posterior is far outside it.
        slope_lo, slope_hi = bounded_window(slope, slope_error, 0.01)
        r, r_weight = quadrature(slope_lo, slope_hi)
        u_mean = center[:, None] - r * mean_time[:, None]
        u_lo, u_hi = bounded_window(u_mean, self.intercept_error, 0.03)
        u, u_weight = quadrature(u_lo, u_hi)
        standardized_r = (r - slope[:, None]) / slope_error[:, None]
        standardized_u = (u - u_mean[..., None]) / self.intercept_error
        log_weights = (-0.5 * (standardized_r[..., None]**2 + standardized_u**2)
                       + np.log(r_weight[..., None] / slope_error[:, None, None])
                       + np.log(u_weight / self.intercept_error) - np.log(2 * np.pi))

        out = IMPULSES[pair]
        r_expanded = r[:, :, None, None]
        u_expanded = u[..., None]
        out_residual = (np.take_along_axis(residual, out, axis=1)[:, None, None, :]
                        - u_expanded - SLOT_TIME[out][:, None, None, :] * r_expanded)
        mass, derivative = impulse_density(out_residual, self.sigma, 0.045)
        log_mass = np.log(np.maximum(mass, 1e-250))
        log_total = log_weights + log_mass.sum(axis=-1)
        evidence = logsumexp(log_total, axis=(1, 2))
        posterior = np.exp(log_total - evidence[:, None, None])

        mean_u = np.sum(u * posterior, axis=(1, 2))
        mean_r = np.sum(r * posterior.sum(axis=2), axis=1)
        score = (residual - mean_u[:, None] - mean_r[:, None] * SLOT_TIME) / self.sigma**2
        index = np.arange(len(pair))[:, None]
        score[index, out] = np.sum(
            posterior[..., None] * derivative / np.maximum(mass, 1e-250),
            axis=(1, 2))
        return base + evidence, score


def bounded_window(mean, error, bound):
    # A wider window near a boundary also retains tail mass when a clean fit
    # prefers electronics values just outside their physical range.
    center = np.clip(mean, -bound, bound)
    return np.maximum(-bound, center - 6 * error), np.minimum(bound, center + 6 * error)


def quadrature(lo, hi):
    half_width = (hi - lo) * 0.5
    return ((hi + lo)[..., None] * 0.5 + half_width[..., None] * QUAD_NODES,
            half_width[..., None] * QUAD_WEIGHTS)


def calibrate(case, kernel):
    frequency = case["hz"] / 1e6
    band = np.arange(len(frequency))[:, None]
    pilot = case["pilot"] * kernel[band, case["pv"]]
    burst = case["burst"] * kernel[band, case["bv"]][:, :, None, :]
    readings = case["coarse"]
    ps = case["ps"]
    fs = case["fs"]
    independent = np.stack([
        pilot_initialization(rows, values, sigma, f / 0.4)
        for rows, values, sigma, f in zip(pilot, readings, ps, frequency)
    ])
    delay, log_amp = unwrap_delays(frequency, independent, pilot, readings, ps)
    delay = repair_aliases(frequency, pilot, readings, ps, delay, log_amp)
    fine = [Bursts(values, scale) for values, scale in zip(case["fine"], fs)]
    first = np.r_[CONTRAST.T @ delay, log_amp]
    initial_gain = sector_response(frequency, delay, log_amp)
    initial_residual = readings - magnitude(pilot, initial_gain[:, None])
    outlier_rate = np.clip(np.mean(np.abs(initial_residual) > 3.5 * ps[:, None], axis=1),
                           0.035, 0.12)

    def jacobian(rotated, f):
        return np.concatenate(((-2 * np.pi * f * rotated.imag) @ CONTRAST,
                               (f / 0.4) * rotated.real), axis=-1)

    # Scale BFGS coordinates by the expected local measurement information.
    information = np.eye(31)
    for b, f in enumerate(frequency):
        _, rotated = magnitude(pilot[b], initial_gain[b], True)
        j_pilot = jacobian(rotated, f)
        _, rotated = magnitude(burst[b], initial_gain[b], True)
        j_burst = jacobian(rotated.reshape(-1, SECTORS), f)
        information += 0.85 / ps[b]**2 * (j_pilot.T @ j_pilot)
        information += (3.3 / 7) / fs[b]**2 * (j_burst.T @ j_burst)
    transform = np.linalg.solve(np.linalg.cholesky(information).T, np.eye(31))

    def objective(scaled):
        parameters = first + transform @ scaled
        gain = sector_response(frequency, CONTRAST @ parameters[:15], parameters[15:])
        cost = 0.
        gradient = np.zeros_like(parameters)
        for b, f in enumerate(frequency):
            pressure, rotated = magnitude(pilot[b], gain[b], True)
            values, score = pilot_likelihood(readings[b] - pressure, ps[b], outlier_rate[b])
            cost += values.sum()
            gradient -= jacobian(rotated, f).T @ score

            pressure, rotated = magnitude(burst[b], gain[b], True)
            value, score = fine[b].likelihood(pressure)
            cost += value
            gradient -= jacobian(rotated.reshape(-1, SECTORS), f).T @ score.ravel()

        # A guard keeps nonphysical dummy traces from sending the fit to
        # extreme transmissions. The penalty is zero throughout the truth range.
        distance = parameters[15:] - np.clip(parameters[15:], -0.70, 0.47)
        cost += 1e5 * (distance @ distance)
        gradient[15:] += 2e5 * distance
        return cost, transform.T @ gradient

    result = minimize(objective, np.zeros(31), jac=True, method="BFGS",
                      options={"maxiter": 45, "gtol": 2e-4})
    parameters = first + transform @ result.x
    delay = CONTRAST @ parameters[:15]
    delay *= min(1., 5.5 / max(np.max(np.abs(delay)), 1e-12))
    return delay, np.clip(parameters[15:], -0.62, 0.38)
