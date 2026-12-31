"""Causal registration of paired ECG and pulse calibration beats."""

from copy import copy

import numpy as np
from scipy.linalg import solve


SAMPLES = np.arange(200, dtype=float)
KNOTS = np.array([0, 36, 50, 90, 126, 199], dtype=float)
KNOT_S = np.array([0, 0, -20, 20, 0, 0], dtype=float)
KNOT_Q = np.array([0, 0, 0, 0, 1, 1], dtype=float)

EFFORT, DELAY, WIDTH, RECOVERY, ARRIVAL, ANGLE, GAIN, AMP, BALANCE = range(9)
LOW = np.array([-1, -10, -.22, -11, -5, -.91, .72, .924, -.045])
HIGH = np.array([1, 10, .22, 11, 5, .91, 1.28, 1.076, .045])
SCALE = np.array([.3, 2, .08, 4, 2, .4, .12, .04, .025])


def cubic_table(calibration):
    grid = np.arange(200)
    a = calibration[..., np.maximum(grid - 1, 0)]
    b = calibration
    c = calibration[..., np.minimum(grid + 1, 199)]
    d = calibration[..., np.minimum(grid + 2, 199)]
    return np.stack((b, (c-a)/2, (2*a-5*b+4*c-d)/2, (3*(b-c)+d-a)/2), axis=-1)


def interpolate(table, effort, time, derivative=True):
    """Interpolate a time-major cubic table with one effort per sample."""
    setting = np.clip(effort * 4 + 4, 0, 8)
    index = np.minimum(setting.astype(int), 7)
    mix = (setting - index)[..., None, None]
    time_clip = np.clip(time, 0, 199)
    sample = time_clip.astype(int)
    fraction = (time_clip - sample)[..., None]
    left = table[index, sample]
    difference = table[index+1, sample] - left
    a, b, c, d = np.moveaxis(left + mix * difference, -1, 0)
    value = a + fraction * (b + fraction * (c + fraction * d))
    if not derivative:
        return value
    da, db, dc, dd = np.moveaxis(difference, -1, 0)
    effort_gradient = 4 * (da + fraction * (db + fraction * (dc + fraction * dd)))
    time_gradient = (b + fraction * (2*c + 3*fraction*d))
    time_gradient *= ((time >= 0) & (time <= 199))[..., None]
    return value, effort_gradient, time_gradient


def warp(x, samples):
    u = samples - x[DELAY]
    knots = KNOTS + x[WIDTH]*KNOT_S + x[RECOVERY]*KNOT_Q
    i = np.searchsorted(knots[1:-1], u)
    length = knots[i+1] - knots[i]
    f = np.clip((u - knots[i])/length, 0, 1)
    slope = (KNOTS[i+1] - KNOTS[i])/length
    slope *= (u >= 0) & (u <= knots[-1])
    time = KNOTS[i] + f*(KNOTS[i+1] - KNOTS[i])
    grad_width = -slope*(KNOT_S[i] + f*(KNOT_S[i+1] - KNOT_S[i]))
    grad_recovery = -slope*(KNOT_Q[i] + f*(KNOT_Q[i+1] - KNOT_Q[i]))
    return time, -slope, grad_width, grad_recovery


def artifact_basis():
    centered = SAMPLES - 99.5
    phase = centered[:, None]*np.linspace(.004, .029, 22)
    # The dominant eigenvectors describe smooth baseline wander between packets.
    wander = np.column_stack((np.sin(phase), np.cos(phase)))
    vectors, singular, _ = np.linalg.svd(wander, full_matrices=False)
    wander = vectors[:, :6]*singular[:6]*(.092/np.sqrt(44))
    phase = centered[:, None]*(2*np.pi/250)*np.array([50, 60])
    mains = np.column_stack((np.sin(phase), np.cos(phase)))*.014
    return np.column_stack((wander, mains))


def robust_cost(square):
    # Pseudo-Huber on measurements. Priors are applied quadratically.
    return 8*np.sum(np.sqrt(1 + square/4) - 1)


class EffortTracker:
    """Maintain a causal likelihood over the effort cycle and phase."""

    def __init__(self):
        cycles = np.linspace(.96, 2.34, 57)
        phase = np.linspace(0, 2*np.pi, 112, endpoint=False)
        self.curves = .86*np.sin(
            phase[None, :, None] + (2*np.pi/32)*cycles[:, None, None]*np.arange(32)
        ).reshape(-1, 32)
        self.log_weight = np.zeros(len(self.curves))
        self.index = 0
        self.lagged = None

    def predict(self):
        values = self.curves[:, self.index % 32]
        weight = np.exp(self.log_weight - self.log_weight.max())
        weight /= weight.sum()
        mean = weight @ values
        variance = weight @ (values-mean)**2 + .075**2
        return mean, np.sqrt(variance)

    def update(self, effort, deviation):
        values = self.curves[:, self.index % 32]
        error = (values-effort)/np.hypot(deviation, .075)
        # Retain some likelihood for a contact transient that survived fitting.
        self.log_weight += np.logaddexp(-.5*error**2, -6)
        self.log_weight -= self.log_weight.max()
        jitter_weight = .075**2/(.075**2+deviation**2)
        adjusted = values + jitter_weight*np.clip(effort-values, -.28, .28)
        if self.lagged is None:
            self.lagged = adjusted
        else:
            self.lagged = .8*self.lagged + .2*adjusted
        self.index += 1


class BeatFit:
    """Fit the current beat on retained samples in device coordinates."""

    def __init__(self, owner, pattern, data, keep):
        self.owner = owner
        self.pattern = pattern
        self.electrical = owner.electrical[pattern]
        self.optical = owner.optical[pattern]
        self.rows, self.samples = np.nonzero(keep)
        self.e_count = int(np.count_nonzero(self.rows < 2))
        self.e_samples = self.samples[:self.e_count]
        self.e_rows = self.rows[:self.e_count]
        self.p_samples = self.samples[self.e_count:]
        self.noise = np.where(self.rows == 2, .029, .038)
        self.data = data[self.rows, self.samples] / self.noise
        n_basis = owner.basis.shape[1]
        self.baseline = np.zeros((len(self.data), 3*n_basis))
        for row in np.unique(self.rows):
            mask = self.rows == row
            basis = owner.basis[self.samples[mask]] / self.noise[mask, None]
            if row == 2:
                basis[:, :6] *= .38
            self.baseline[mask, row*n_basis:(row+1)*n_basis] = basis
        active = np.any(self.baseline != 0, axis=0)
        self.baseline = self.baseline[:, active]
        self.baseline_fit = solve(
            self.baseline.T @ self.baseline + np.eye(self.baseline.shape[1]),
            self.baseline.T, assume_a="pos",
        )

    def with_pattern(self, pattern):
        fit = copy(self)
        fit.pattern = pattern
        fit.electrical = self.owner.electrical[pattern]
        fit.optical = self.owner.optical[pattern]
        return fit

    def electrical_values(self, x):
        time, d_delay, d_width, d_recovery = warp(x, self.e_samples)
        blend = np.clip((time - 90)/12, 0, 1)
        history = self.owner.history
        lag = 0 if history is None else .8
        effort = np.full_like(time, x[EFFORT])
        if history is not None:
            effort += lag*blend*(history-x[EFFORT])
        y, d_effort, d_time = interpolate(self.electrical, effort, time)
        if history is not None:
            d_time += d_effort * (
                lag*(history-x[EFFORT])/12*((time > 90) & (time < 102))
            )[:, None]
        return y, d_effort*(1-lag*blend[:, None]), d_time, (d_delay, d_width, d_recovery)

    def model(self, x):
        m = self.e_count
        jac = np.zeros((len(self.data), len(SCALE)))
        predicted = np.empty(len(self.data))
        if m:
            y, d_effort, d_time, time_grad = self.electrical_values(x)
            cos, sin = np.cos(x[ANGLE]), np.sin(x[ANGLE])
            axis = np.array([[cos, -sin], [sin, cos]])[self.e_rows]
            angular = np.array([[-sin, -cos], [cos, -sin]])[self.e_rows]
            sign = 1 - 2*self.e_rows
            amplitude = x[AMP]*x[GAIN]
            gain = amplitude*(1+sign*x[BALANCE])
            mix = np.sum(axis*y, axis=1)
            slope = gain*np.sum(axis*d_time, axis=1)
            predicted[:m] = gain*mix
            jac[:m, EFFORT] = gain*np.sum(axis*d_effort, axis=1)
            for column, gradient in zip((DELAY, WIDTH, RECOVERY), time_grad):
                jac[:m, column] = slope*gradient
            jac[:m, ANGLE] = gain*np.sum(angular*y, axis=1)
            jac[:m, GAIN] = predicted[:m]/x[GAIN]
            jac[:m, AMP] = predicted[:m]/x[AMP]
            jac[:m, BALANCE] = amplitude*sign*mix
        p_time = self.p_samples - x[DELAY] - x[ARRIVAL]
        p_effort = np.full(len(p_time), x[EFFORT])
        y, d_effort, d_time = interpolate(self.optical, p_effort, p_time)
        predicted[m:] = x[GAIN]*y[:, 0]
        jac[m:, EFFORT] = x[GAIN]*d_effort[:, 0]
        jac[m:, DELAY] = jac[m:, ARRIVAL] = -x[GAIN]*d_time[:, 0]
        jac[m:, GAIN] = y[:, 0]
        return predicted/self.noise, jac/self.noise[:, None]

    def initial_delay(self, center, spread):
        """Find a QRS starting point over the permissible trigger offsets."""
        delays = np.clip(center[DELAY] + np.arange(-6, 7)*1.6, -10, 10)
        best_score = np.inf
        best = center.copy()
        for delay in delays:
            trial = center.copy()
            trial[DELAY] = delay
            # Profile out the baseline and linearize the axis around its prior.
            predicted, jac = self.model(trial)
            resid = self.data - predicted
            axis = jac[:, ANGLE]
            resid -= self.baseline @ (self.baseline_fit @ resid)
            axis = axis - self.baseline @ (self.baseline_fit @ axis)
            adjustment = axis @ resid / (axis @ axis + 1/spread[ANGLE]**2)
            trial[ANGLE] = np.clip(trial[ANGLE]+adjustment, LOW[ANGLE], HIGH[ANGLE])
            square = (resid - axis*(trial[ANGLE]-center[ANGLE]))**2
            score = robust_cost(square) + ((delay-center[DELAY])/spread[DELAY])**2
            if score < best_score:
                best_score, best = score, trial
        return best

    def solve(self, center, spread, start, correction=None, max_evaluations=16):
        basis = self.baseline
        data = self.data if correction is None else self.data - correction
        count = len(SCALE)
        lower = LOW/SCALE
        upper = HIGH/SCALE
        precision = np.diag(np.r_[(SCALE/spread)**2, np.ones(basis.shape[1])])
        if self.owner.timing_precision is not None:
            precision[DELAY:ANGLE, DELAY:ANGLE] = self.owner.timing_precision
        prior = np.r_[center/SCALE, np.zeros(basis.shape[1])]
        predicted, derivative = self.model(start)
        z = np.r_[np.clip(start, LOW, HIGH)/SCALE, self.baseline_fit @ (data-predicted)]
        resid = predicted + basis @ z[count:] - data
        weight = 1/np.sqrt(1 + resid**2/4)
        score = robust_cost(resid**2) + (z-prior) @ precision @ (z-prior)
        damping = .01
        # Solve a damped, reweighted least-squares step, then accept it only
        # when it improves the robust objective with the parameter bounds.
        for _ in range(max_evaluations-1):
            design = np.column_stack((derivative*SCALE, basis))
            weighted = design.T*weight
            gradient = weighted @ resid + precision @ (z-prior)
            information = weighted @ design + precision
            active = np.r_[
                ((z[:count] <= lower+1e-9) & (gradient[:count] > 0))
                | ((z[:count] >= upper-1e-9) & (gradient[:count] < 0)),
                np.zeros(basis.shape[1], dtype=bool),
            ]
            free = ~active
            reduced = information[np.ix_(free, free)]
            diagonal = np.diag(np.diag(reduced))
            step = np.zeros(len(z))
            step[free] = solve(reduced+damping*diagonal, -gradient[free], assume_a="pos")
            trial = z + step
            trial[:count] = np.clip(trial[:count], lower, upper)
            prediction, next_derivative = self.model(trial[:count]*SCALE)
            error = prediction + basis @ trial[count:] - data
            next_score = robust_cost(error**2) + (trial-prior) @ precision @ (trial-prior)
            if next_score < score:
                improvement = score-next_score
                z, resid, derivative, score = trial, error, next_derivative, next_score
                weight = 1/np.sqrt(1 + resid**2/4)
                damping = max(.0003, damping*.35)
                if improvement < .07 or np.max(np.abs(step[:count])) < .006:
                    break
            else:
                damping *= 6
                if damping > 100:
                    break

        design = np.column_stack((derivative*SCALE, basis))
        information = (design.T*weight**3) @ design + precision
        x = z[:count]*SCALE
        return x, score, information, basis @ z[count:]*self.noise


class BeatReconstructor:
    def __init__(self, calibration, ids):
        self.order = np.argsort(ids)
        self.original_order = np.argsort(self.order)
        table = cubic_table(calibration).transpose(0, 1, 3, 2, 4)
        self.full = table[:, :, :, :12]
        self.electrical = table[:, :, :, ids[self.order[:2]]]
        self.optical = table[:, :, :, 12:13]
        self.basis = artifact_basis()
        self.effort_tracker = EffortTracker()
        self.pattern = None
        self.history = None
        self.last = None
        self.placement = None
        self.placement_weight = 0
        self.timing_covariance = None
        self.timing_precision = None
        self.receiver = None

    def priors(self, outage):
        effort, effort_sd = self.effort_tracker.predict()
        if self.last is None:
            return (
                np.array([effort, 0, 0, 0, 0, 0, 1, 1, 0]),
                np.array([effort_sd, 4.6, .11, 5, 2.6, .50, .13, .026, .020]),
            )
        center = self.last.copy()
        center[EFFORT] = effort
        center[DELAY:ANGLE] *= .95
        center[ANGLE:AMP] = self.placement
        center[AMP:] = (1, 0)
        innovation = np.array([.93, .048, 1.76, 1.25])
        time_covariance = np.diag(innovation**2) + .95**2*self.timing_covariance
        time_sd = np.sqrt(time_covariance.diagonal())
        time_scale = SCALE[DELAY:ANGLE]
        self.timing_precision = solve(
            time_covariance / time_scale[:, None] / time_scale,
            np.eye(len(time_scale)), assume_a="pos",
        )
        gain_sd = .016 + .022/(1+self.placement_weight*.3)
        angle_sd = .028 + .065/(1+self.placement_weight*.35)
        if outage:
            angle_sd = .08
        return center, np.r_[effort_sd, time_sd, angle_sd, gain_sd, .026, .020]

    def correct_projection(self, candidate, lost, project_reference):
        score, fit, result, center, spread, changed = candidate
        x, cost, _, baseline = result
        reference = np.zeros((3, 200), dtype=np.float32)
        predicted, _ = fit.model(x)
        reference[fit.rows, fit.samples] = predicted*fit.noise + baseline
        projected = project_reference(reference[self.original_order], lost)[self.order]
        distortion = (projected-reference)[fit.rows, fit.samples]/fit.noise
        # Compare on the decoder's scale. Limit the correction when the
        # fitted input itself is uncertain or outside the training range.
        correction = .80*np.clip(distortion, -3.5, 3.5)
        refined = fit.solve(center, spread, x, correction, max_evaluations=8)
        return score-cost+refined[1], fit, refined, center, spread, changed

    def __call__(self, data, lost, project_reference=None):
        data = data[self.order]
        keep = np.repeat(~lost[self.order], 25, axis=1)
        outage = not keep[:2].any()
        first = self.last is None
        center, spread = self.priors(outage)
        patterns = (self.pattern,) if outage and self.pattern is not None else (0, 1)
        candidates = []
        observations = BeatFit(self, patterns[0], data, keep)
        for pattern in patterns:
            fit = observations if pattern == patterns[0] else observations.with_pattern(pattern)
            start = center.copy()
            if first:
                start = fit.initial_delay(center, spread)
            else:
                start[EFFORT] = np.clip(.55*center[EFFORT]+.45*self.last[EFFORT], -1, 1)
            result = fit.solve(center, spread, start)
            penalty = 3.6 if not first and pattern != self.pattern else 0
            candidates.append((result[1]+penalty, fit, result, center, spread, False))
        candidates.sort(key=lambda candidate: candidate[0])
        if not first:
            # A placement change releases the angle and gain together. The
            # timing and effort priors still apply across the boundary.
            loose_center = center.copy()
            loose_center[ANGLE:AMP] = (0, 1)
            loose_spread = spread.copy()
            loose_spread[ANGLE:AMP] = (.50, .13)
            placement_cost = 13 if not outage else 18
            best_tight = candidates[0][0]
            for tight_score, fit, previous, _, _, _ in candidates[:]:
                movement = (previous[0][ANGLE:AMP]-center[ANGLE:AMP])/spread[ANGLE:AMP]
                # Check the gain/angle score under the loose prior before
                # restarting. Keep the full search on poorly explained beats.
                indices = np.array([ANGLE, GAIN])
                info = previous[2]
                profiles = solve(info, np.eye(len(info))[:, indices], assume_a="pos")[indices]
                tight_precision = (SCALE[indices]/spread[indices])**2
                loose_precision = (SCALE[indices]/loose_spread[indices])**2
                hessian = solve(profiles, np.eye(2), assume_a="pos")
                hessian += np.diag(loose_precision-tight_precision)
                loose_movement = (previous[0][indices]-loose_center[indices])/loose_spread[indices]
                gradient = np.sqrt(loose_precision)*loose_movement - np.sqrt(tight_precision)*movement
                reduction = movement @ movement - loose_movement @ loose_movement
                reduction += gradient @ solve(hessian, gradient, assume_a="pos")
                predicted_score = tight_score - reduction + placement_cost*.3
                if predicted_score > best_tight and previous[1] < 1.25*len(fit.data):
                    continue
                free = fit.solve(loose_center, loose_spread, previous[0], max_evaluations=12)
                switch = 3.6 if fit.pattern != self.pattern else 0
                candidates.append((free[1]+switch+placement_cost, fit, free, loose_center, loose_spread, True))
        candidates.sort(key=lambda candidate: candidate[0])
        best = candidates[0]
        if project_reference is not None:
            options = [best]
            for candidate in candidates[1:]:
                if candidate[0] > best[0] + 18:
                    break
                if candidate[1].pattern != best[1].pattern:
                    options.append(candidate)
                    break
            best = min(
                (self.correct_projection(candidate, lost, project_reference) for candidate in options),
                key=lambda candidate: candidate[0],
            )
        _, fit, result, center, spread, changed = best
        x, _, information, _ = result

        # Infer local measurement uncertainty after accounting for fitted wander.
        covariance = solve(information, np.eye(len(information)), assume_a="pos")
        variance = np.maximum(np.diag(covariance)[:len(SCALE)]*SCALE**2, 1e-9)
        timing_scale = SCALE[DELAY:ANGLE]
        self.timing_covariance = covariance[DELAY:ANGLE, DELAY:ANGLE] * (
            timing_scale[:, None] * timing_scale
        )
        measurement_precision = max(1/variance[EFFORT]-1/spread[EFFORT]**2, 0)
        prior_history = None if first else self.effort_tracker.lagged.copy()
        if measurement_precision > 3:
            measurement_sd = np.sqrt(1/measurement_precision)
            measurement = x[EFFORT] + (x[EFFORT]-center[EFFORT])*(measurement_sd/spread[EFFORT])**2
            self.effort_tracker.update(
                np.clip(measurement, -1.15, 1.15), np.hypot(measurement_sd, .075),
            )
        else:
            self.effort_tracker.update(x[EFFORT], 10.0)
        if first or changed:
            self.placement = x[ANGLE:AMP].copy()
            if outage and not first:
                self.placement[0] = self.last[ANGLE]
            self.placement_weight = 1
        elif not outage:
            self.placement += .35*(x[ANGLE:AMP] - self.placement)
            self.placement_weight += 1
        self.pattern = fit.pattern
        self.last = x
        if first:
            lagged_effort = x[EFFORT]
        else:
            weight = np.exp(self.effort_tracker.log_weight)
            previous = (weight @ prior_history) / weight.sum()
            lagged_effort = .8*(.6*previous+.4*self.history)+.2*x[EFFORT]
        self.history = lagged_effort

        time = warp(x, SAMPLES)[0]
        blend = np.clip((time-90)/12, 0, 1)
        effort = (1-blend)*x[EFFORT]+blend*self.history
        beat = x[AMP]*interpolate(self.full[self.pattern], effort, time, derivative=False).T
        first_lead, second_lead = beat[:2]
        beat[2] = second_lead-first_lead
        beat[3] = -(first_lead+second_lead)/2
        beat[4] = first_lead-second_lead/2
        beat[5] = second_lead-first_lead/2
        beat /= np.maximum(np.max(np.abs(beat), axis=0)/4, 1)
        return np.ascontiguousarray(beat)
