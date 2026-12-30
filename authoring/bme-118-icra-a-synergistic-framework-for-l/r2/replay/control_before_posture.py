"""Constrained, one-sample control of the embedded drive."""
import numpy as np

from .runtime import Firmware, LIMIT, RATE


def downsample(P, m=10):
    idx = np.linspace(0, P.shape[0] - 1, m + 1).round().astype(int)[1:]
    return P[idx]


def _heat(temperature, exposure, gaps):
    temperature = .82 * temperature + .18 * np.exp((8. - np.maximum(0., gaps)) / 3.)
    exposure = exposure + (np.maximum(0., temperature - .55) / .45)**2
    return temperature, exposure


def _clearance(body, zones, jacobian=None, full=False):
    start = body[:-1]
    segment = body[1:] - start
    offset = zones[:, None, :3] - start
    fraction = np.sum(offset * segment, axis=2) / np.sum(segment * segment, axis=1)
    fraction = np.clip(fraction, 0., 1.)
    closest = fraction[..., None] * segment - offset
    distance = np.linalg.norm(closest, axis=2)
    index = distance.argmin(axis=1)
    sphere = np.arange(len(zones))
    gaps = distance[sphere, index] - zones[:, 3]
    if jacobian is None:
        return gaps
    t = fraction[sphere, index, None, None]
    point_jac = (1. - t) * jacobian[index] + t * jacobian[index + 1]
    normal = closest[sphere, index] / np.maximum(distance[sphere, index, None], 1.e-9)
    gap_jac = np.einsum("ij,ijk->ik", normal, point_jac)
    if full:
        return gaps, gap_jac, point_jac, normal, segment[index]
    return gaps, gap_jac


def _box_quadratic(hessian, gradient, lower, upper, initial):
    """Minimize a positive definite quadratic with simple bounds."""
    x = np.clip(initial, lower, upper)
    at_lower = x <= lower + 1.e-10
    at_upper = x >= upper - 1.e-10
    fixed = upper - lower < 1.e-10
    active = at_lower | at_upper
    for _ in range(45):
        derivative = hessian @ x + gradient
        free = ~active
        step = np.zeros_like(x)
        if free.any():
            step[free] = np.linalg.solve(hessian[np.ix_(free, free)], -derivative[free])
        if np.max(np.abs(step)) < 1.e-9:
            violation = np.where(at_lower, -derivative, derivative)
            violation[~active | fixed] = -np.inf
            release = np.argmax(violation)
            if violation[release] < 1.e-8:
                break
            active[release] = False
            at_lower[release] = at_upper[release] = False
            continue
        travel = np.divide(np.where(step > 0., upper, lower) - x, step,
                           out=np.full_like(x, np.inf), where=np.abs(step) > 1.e-12)
        hit = np.argmin(travel)
        fraction = np.clip(travel[hit], 0., 1.)
        x = np.clip(x + fraction * step, lower, upper)
        if fraction < 1. - 1.e-10:
            active[hit] = True
            at_lower[hit] = step[hit] < 0.
            at_upper[hit] = step[hit] > 0.
    return x


def _linear_step(residual, jacobian, soft, soft_jac, lower, upper):
    """Solve a box-constrained least-squares model with one-sided penalties."""
    hessian = jacobian.T @ jacobian
    gradient = jacobian.T @ residual
    step = np.zeros_like(lower)
    for _ in range(8):
        active = soft + soft_jac @ step > 0.
        jac = soft_jac[active]
        candidate = _box_quadratic(hessian + jac.T @ jac, gradient + jac.T @ soft[active],
                                   lower, upper, step)
        new_soft = soft + soft_jac @ candidate
        if np.array_equal(active, new_soft > 0.):
            return candidate
        # The directional derivative is monotone across the hinge crossings.
        direction = candidate - step
        slope = soft_jac @ direction
        initial = soft + soft_jac @ step
        base = direction @ (hessian @ step + gradient)
        curvature = direction @ hessian @ direction
        if base + curvature + slope @ np.maximum(0., new_soft) <= 0.:
            step = candidate
            continue
        lo, hi = 0., 1.
        for _ in range(18):
            mid = .5 * (lo + hi)
            if base + mid * curvature + slope @ np.maximum(0., initial + mid * slope) > 0.:
                hi = mid
            else:
                lo = mid
        if hi < 1.e-5:
            break
        step += .5 * (lo + hi) * direction
    return step


class Controller:
    def __init__(self, robot):
        self.robot = robot
        self.center = np.zeros(9)
        self.range = LIMIT.copy()
        self.firmware = Firmware()

    def forward(self, frame, body):
        drive = self.firmware.drive(frame, body, downsample(body))
        return self.advance(frame, body, drive)

    def _required_gap(self):
        low, high = np.zeros(2), np.full(2, 32.)
        for _ in range(17):
            middle = .5 * (low + high)
            temperature, dose = _heat(self._temperature, self._exposure, middle)
            cooling = temperature * .82**np.arange(1, 13)[:, None]
            committed = np.sum((np.maximum(0., cooling - .55) / .45)**2, axis=0)
            safe = (middle - .035 * dose >= 4.40) & (dose + committed <= 76.)
            high = np.where(safe, middle, high)
            low = np.where(safe, low, middle)
        return high

    def _evaluate(self, step, linearize=False, geometry=False):
        increment = RATE * step
        command = self._frame.command + increment
        encoder = self._encoder_base + self._encoder_step * step
        if linearize:
            effective, transmission_jac = self.robot.predict_motion(encoder, derivative=True)
            samples = effective + .002 * self._perturbations
            shapes = self.robot._backbone(samples, self._force)
            body = shapes[0]
            jac = ((shapes[1:] - body) / .002).transpose(1, 2, 0)
            jac = jac @ (transmission_jac * self._encoder_step)
            clear = _clearance(body, self._zones, jac, full=geometry)
            gaps, gap_jac = clear[:2]
        else:
            effective = self.robot.predict_motion(encoder)
            body = self.robot._backbone(effective, self._force)[0]
            gaps = _clearance(body, self._zones)

        tip_error = body[-1] - self._frame.goals[0]
        tip_distance = np.linalg.norm(tip_error)
        chord = body[-1] - body[-6]
        chord_length = np.linalg.norm(chord)
        aim = chord / chord_length
        aim_scale = 30. * .80
        aim_error = aim_scale * (aim - self._frame.axis)
        scaled_command = command / LIMIT
        near_limit = np.maximum(0., np.abs(scaled_command) - .68)
        residual = np.r_[1.10 * tip_error, aim_error, self._smooth * (step - self._previous),
                         .30 * step, .35 * scaled_command, 1.8 * near_limit]
        position_limit = .71 if self._frame.k >= 16 else 2.5
        soft = np.r_[4.5 * (tip_distance - position_limit),
                     self._thermal_weight * (self._thermal_goal - gaps),
                     55. * (self._required - gaps)]
        if not linearize:
            return residual @ residual + np.maximum(0., soft) @ np.maximum(0., soft)

        aim_jac = (aim_scale / chord_length) * (
            (np.eye(3) - np.outer(aim, aim)) @ (jac[-1] - jac[-6]))
        limit_gradient = np.sign(command) * (near_limit > 0.) * RATE / LIMIT
        jacobian = np.vstack((1.10 * jac[-1], aim_jac, np.diag(self._smooth),
                              .30 * np.eye(9), .35 * np.diag(RATE / LIMIT),
                              1.8 * np.diag(limit_gradient)))
        soft_jac = np.vstack((4.5 * tip_error @ jac[-1] / max(1.e-9, tip_distance),
                              -self._thermal_weight[:, None] * gap_jac, -55. * gap_jac))
        if geometry:
            return residual, jacobian, soft, soft_jac, clear
        return residual, jacobian, soft, soft_jac

    _perturbations = np.vstack((np.zeros(9), np.eye(9)))

    def advance(self, frame, body, drive):
        if frame.k == 0 or not hasattr(self, "_previous"):
            self._temperature = np.zeros(2)
            self._exposure = np.zeros(2)
            self._previous = np.zeros(9)
        else:
            # The new observation measures the result of the previous interval,
            # so apply the previous geometry to update the thermal history.
            measured_gap = _clearance(body, self._zones)
            self._temperature, self._exposure = _heat(
                self._temperature, self._exposure, measured_gap - .07)

        self._frame = frame
        self._force = self.robot.forecast_force()
        self._zones = frame.zones[0]
        self._encoder_base = frame.encoder + frame.response * (frame.command - frame.encoder)
        self._encoder_step = frame.response * RATE
        self._required = self._required_gap()
        # Divide remaining exposure by the possible remaining intervals. The
        # equivalent steady temperature is a soft target, with stricter
        # demand once a sphere has used a substantial part of its budget.
        dose_rate = np.maximum(0., 70. - self._exposure) / max(12, 118 - frame.k)
        equilibrium = np.minimum(.84, .55 + .45 * np.sqrt(dose_rate))
        self._thermal_goal = 8. - 3. * np.log(equilibrium) + np.clip(
            .55 * (self._temperature - equilibrium), -.12, .90)
        self._thermal_weight = (.42 + .34 * np.clip(self._temperature - .7, 0., 2.)
                                + 1.45 * np.clip((self._exposure - 26.) / 44., 0., 1.))
        self._smooth = np.tile([1.9, 1.75, 1.75], 3) * (1. if frame.k >= 13 else .60)
        lower = np.maximum.reduce((-RATE, -self.range - frame.command, drive - 1.02 * RATE)) / RATE
        upper = np.minimum.reduce((RATE, self.range - frame.command, drive + 1.02 * RATE)) / RATE

        step = self._refine(np.clip(self._previous, lower, upper), lower, upper)
        if frame.k < 18:
            step = self._recover_approach(step, lower, upper)
        self._previous = step
        return step * RATE - drive

    def _refine(self, step, lower, upper, iterations=6):
        for _ in range(iterations):
            residual, jac, soft, soft_jac = self._evaluate(step, linearize=True)
            direction = _linear_step(residual, jac, soft, soft_jac, lower - step, upper - step)
            if np.max(np.abs(direction)) < .001:
                break
            positive = np.maximum(0., soft)
            merit = residual @ residual + positive @ positive
            for fraction in (1., .5, .25, .125, .0625):
                candidate = np.clip(step + fraction * direction, lower, upper)
                if self._evaluate(candidate) < merit - 1.e-8:
                    step = candidate
                    break
            else:
                break
        return step

    def _recover_approach(self, step, lower, upper):
        # A clearance gradient is radial. If it opposes the tip correction,
        # trial motions tangential to the sphere can reveal a different route.
        residual, jac, soft, soft_jac, geometry = self._evaluate(step, linearize=True, geometry=True)
        gaps, _, point_jac, normal, segment = geometry
        if np.linalg.norm(residual[:3]) < 2. or np.all(gaps > self._required + .9):
            return step

        positive = np.maximum(0., soft)
        best_value = residual @ residual + positive @ positive
        best = step
        for index in np.flatnonzero(gaps < self._required + .9):
            tangent = np.cross(normal[index], segment[index])
            tangent /= max(np.linalg.norm(tangent), 1.e-9)
            for sign in (-1., 1.):
                trial_jac = 3. * point_jac[index]
                trial_residual = -3. * sign * 4. * tangent
                direction = _linear_step(
                    np.r_[residual[:6] * .24, residual[6:], trial_residual],
                    np.vstack((jac[:6] * .24, jac[6:], trial_jac)),
                    soft[-2:], soft_jac[-2:], lower - step, upper - step)
                candidate = np.clip(step + direction, lower, upper)
                value = self._evaluate(candidate)
                if value < best_value:
                    best, best_value = candidate, value

        if best is step:
            return step
        return self._refine(best, lower, upper, iterations=3)
