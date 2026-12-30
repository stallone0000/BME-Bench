"""Constrained, one-sample control of the embedded drive."""
import numpy as np

from ._optim import box_quadratic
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


def _task(body, jacobian, goal, axis, tip_weight, aim_weight):
    tip = body[-1] - goal
    chord = body[30] - body[25]
    chord_length = np.linalg.norm(chord)
    aim = chord / chord_length
    error = np.r_[tip_weight * tip, aim_weight * (aim - axis)]
    if jacobian is None:
        return error, None
    aim_jac = ((aim_weight / chord_length) * (np.eye(3) - np.outer(aim, aim))
               @ (jacobian[30] - jacobian[25]))
    return error, np.vstack((tip_weight * jacobian[-1], aim_jac))


def _linear_step(residual, jacobian, soft, soft_jac, lower, upper):
    """Solve a box-constrained least-squares model with one-sided penalties."""
    hessian = jacobian.T @ jacobian
    gradient = jacobian.T @ residual
    step = np.zeros_like(lower)
    for _ in range(8):
        active = soft + soft_jac @ step > 0.
        jac = soft_jac[active]
        candidate = box_quadratic(hessian + jac.T @ jac, gradient + jac.T @ soft[active],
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

    def _geometry(self, encoder, encoder_scale, linearize, settled=False):
        if linearize:
            effective, transmission_jac = self.robot.predict_motion(
                encoder, derivative=True, settled=settled)
            samples = effective + .002 * self._perturbations
            shapes = self.robot._backbone(samples, self._force)
            jac = ((shapes[1:] - shapes[0]) / .002).transpose(1, 2, 0)
            return shapes[0], jac @ (transmission_jac * encoder_scale)
        effective = self.robot.predict_motion(encoder, settled=settled)
        return self.robot._backbone(effective, self._force)[0], None

    def _evaluate(self, step, linearize=False, geometry=False):
        command = self._frame.command + RATE * step
        encoder = self._encoder_base + self._encoder_step * step
        body, jac = self._geometry(encoder, self._encoder_step, linearize)
        clear = _clearance(body, self._zones, jac, full=geometry)
        gaps = clear[0] if linearize else clear

        goal, axis = self._frame.goals[0], self._frame.axis
        task_error, task_jac = _task(body, jac, goal, axis, 1.10, 24.)
        tip_error = body[-1] - goal
        tip_distance = np.linalg.norm(tip_error)
        scaled_command = command / LIMIT
        near_limit = np.maximum(0., np.abs(scaled_command) - .68)
        posture_error = self._posture_weight * (command - self._posture) / RATE
        residual = np.r_[task_error, self._smooth * (step - self._previous),
                         .30 * step, .35 * scaled_command, 1.8 * near_limit, posture_error]
        position_limit = .71 if self._frame.k >= 16 else 2.5
        soft = np.r_[4.5 * (tip_distance - position_limit),
                     self._thermal_weight * (self._thermal_goal - gaps),
                     55. * (self._required - gaps)]
        if not linearize:
            positive = np.maximum(0., soft)
            return residual @ residual + positive @ positive

        limit_gradient = np.sign(command) * (near_limit > 0.) * RATE / LIMIT
        jacobian = np.vstack((task_jac, np.diag(self._smooth),
                              .30 * np.eye(9), .35 * np.diag(RATE / LIMIT),
                              1.8 * np.diag(limit_gradient),
                              self._posture_weight * np.eye(9)))
        gap_jac = clear[1]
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
            self._posture = np.zeros(9)
            self._posture_weight = 0.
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

        if frame.k % 4 == 0:
            self._plan_posture(frame)

        step = self._refine(np.clip(self._previous, lower, upper), lower, upper)
        if frame.k < 18:
            step = self._recover_approach(step, lower, upper)
        self._previous = step
        return step * RATE - drive

    def _refine(self, step, lower, upper, iterations=6, evaluate=None):
        if evaluate is None:
            evaluate = self._evaluate
        for _ in range(iterations):
            residual, jac, soft, soft_jac = evaluate(step, linearize=True)
            direction = _linear_step(residual, jac, soft, soft_jac, lower - step, upper - step)
            if np.max(np.abs(direction)) < .001:
                break
            positive = np.maximum(0., soft)
            merit = residual @ residual + positive @ positive
            for fraction in (1., .5, .25, .125, .0625):
                candidate = np.clip(step + fraction * direction, lower, upper)
                if evaluate(candidate) < merit - 1.e-8:
                    step = candidate
                    break
            else:
                break
        return step

    def _plan_posture(self, frame):
        # Settle the guides at a feasible static pose to give the sample-level
        # optimizer a preference in the redundant directions. All geometry
        # and task data come from the current bus sample.
        thermal = 1.40 * self._thermal_weight
        goal_gap = np.maximum(self._thermal_goal, self._required + .35)

        def evaluate(pose, linearize=False):
            body, jac = self._geometry(LIMIT * pose, LIMIT, linearize, settled=True)
            geometry = _clearance(body, self._zones, jac)
            gaps = geometry[0] if linearize else geometry
            error, task_jac = _task(body, jac, frame.goals[0], frame.axis, 2., 26.)
            residual = np.r_[error, 1.3 * pose]
            soft = np.r_[thermal * (goal_gap - gaps), 24. * (self._required - gaps)]
            if linearize:
                jacobian = np.vstack((task_jac, 1.3 * np.eye(9)))
                gap_jac = geometry[1]
                soft_jac = np.vstack((-thermal[:, None] * gap_jac, -24. * gap_jac))
                return residual, jacobian, soft, soft_jac
            positive = np.maximum(0., soft)
            return residual @ residual + positive @ positive

        bound = np.full(9, .94)
        initial = self._posture / LIMIT if self._posture_weight else frame.encoder / LIMIT
        plan = self._refine(np.clip(initial, -bound, bound), -bound, bound, 5, evaluate)
        value = evaluate(plan)
        if value > 10.:
            alternate = self._refine(np.clip(frame.encoder / LIMIT, -bound, bound),
                                     -bound, bound, 5, evaluate)
            alternate_value = evaluate(alternate)
            if alternate_value < value:
                plan, value = alternate, alternate_value
        self._posture = plan * LIMIT
        self._posture_weight = .42 if value < 30. else .12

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
