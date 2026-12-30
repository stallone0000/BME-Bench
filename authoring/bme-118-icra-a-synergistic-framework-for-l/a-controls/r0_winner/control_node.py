"""Closed-loop drive interface."""
import numpy as np
import osqp
from scipy import sparse

from .runtime import Firmware, LIMIT, P, RATE


_CHANNELS = len(RATE)
_SIZE = P * _CHANNELS
_CLEARANCE = 7.02
_MIN_CLEARANCE = 5.65
_FIRST_TRACKING_COST = 4.2
_SPEED_COST = 3.5
_ACCELERATION_COST = 150.
_CLEARANCE_COST = 20.
_VIOLATION_COST = 2500.
_DIFFERENCE = np.eye(_SIZE) - np.eye(_SIZE, k=-_CHANNELS)
_ACCELERATION = _DIFFERENCE @ _DIFFERENCE
_MOTION_COST = (_SPEED_COST * (_DIFFERENCE.T @ _DIFFERENCE) +
                _ACCELERATION_COST * (_ACCELERATION.T @ _ACCELERATION))
_PERTURBATIONS = np.vstack((np.zeros(_CHANNELS), 0.004 * np.eye(_CHANNELS)))
_FUTURE_RATE = 0.83


def downsample(P, m=10):
    idx = np.linspace(0, P.shape[0] - 1, m + 1).round().astype(int)[1:]
    return P[idx]


class Controller:
    def __init__(self, robot):
        self.robot = robot
        self.center = np.zeros(9)
        self.range = LIMIT.copy()
        self.firmware = Firmware()

    def forward(self, frame, body):
        drive = self.firmware.drive(frame, body, downsample(body))
        return self.advance(frame, body, drive)

    def advance(self, frame, body, drive):
        observer = self.robot._observer
        previous = np.zeros(_CHANNELS) if frame.k == 0 else self._increment
        # Optimize command setpoints relative to the measured command, in units of RATE.
        current = frame.command / RATE
        lower = np.maximum.reduce((-np.ones(_CHANNELS), -self.range / RATE - current,
                                   drive / RATE - 1.02))
        upper = np.minimum.reduce((np.ones(_CHANNELS), self.range / RATE - current,
                                   drive / RATE + 1.02))
        if frame.k == 0:
            plan = np.zeros((P, _CHANNELS))
        else:
            plan = np.vstack((self._plan[1:], self._plan[-1])) - current
        limits = (-self.range / RATE - current, self.range / RATE - current)
        plan = self._project(plan, limits, lower, upper)
        force_change = self._forecast_load(observer)
        best = plan
        best_points, _ = self._rollout(frame, observer, plan, force_change, differentiate=False)
        best_score = self._score(frame, best_points, plan, previous)
        iterations = 4 if frame.k == 0 else 3
        score = best_score
        for _ in range(iterations):
            predicted, jacobian = self._rollout(frame, observer, plan, force_change)
            candidate = self._solve(frame, predicted, jacobian, plan, previous, limits, lower, upper)
            if candidate is None:
                break
            candidate = self._project(candidate, limits, lower, upper)
            predicted, _ = self._rollout(frame, observer, candidate, force_change, differentiate=False)
            candidate_score = self._score(frame, predicted, candidate, previous)
            if candidate_score > score:
                midpoint = 0.5 * (candidate + plan)
                midpoint_points, _ = self._rollout(frame, observer, midpoint, force_change, differentiate=False)
                midpoint_score = self._score(frame, midpoint_points, midpoint, previous)
                if midpoint_score < candidate_score:
                    candidate, predicted, candidate_score = midpoint, midpoint_points, midpoint_score
            change = np.max(np.abs(candidate - plan))
            plan, score = candidate, candidate_score
            if score < best_score:
                best, best_points, best_score = plan, predicted, score
            if change < 0.018:
                break
        gaps, _, _ = _segment_gaps(best_points[:1], frame.zones[:1])
        error = np.linalg.norm(best_points[0, -1] - frame.goals[0])
        if gaps.min() < 6.50 or error > 0.60:
            best = self._restore(frame, observer, best, best_points[:1], force_change, lower, upper)

        self._plan = best + current
        self._increment = np.clip(best[0], lower, upper)
        return RATE * self._increment - drive

    @staticmethod
    def _project(plan, limits, lower, upper):
        projected = np.empty_like(plan)
        projected[0] = np.clip(plan[0], lower, upper)
        for i in range(1, P):
            lo = np.maximum(limits[0], projected[i - 1] - _FUTURE_RATE)
            hi = np.minimum(limits[1], projected[i - 1] + _FUTURE_RATE)
            projected[i] = np.clip(plan[i], lo, hi)
        return projected

    @staticmethod
    def _forecast_load(observer):
        return np.einsum("nca,ta->tnc", observer.force_slope, observer.forecast(P))

    @staticmethod
    def _rollout(frame, observer, plan, force_change, differentiate=True):
        inputs = np.empty_like(plan)
        encoder, internal = frame.encoder, observer.internal
        response = frame.response
        if differentiate:
            encoder_slope = np.zeros((_CHANNELS, len(plan)))
            internal_slope = np.zeros_like(encoder_slope)
            input_slope = np.empty((len(plan), _CHANNELS, len(plan)))

        for i, command in enumerate(frame.command + plan * RATE):
            encoder = encoder + response * (command - encoder)
            if differentiate:
                encoder_slope *= (1. - response[:, None])
                encoder_slope[:, i] = response * RATE
                # Use intermediate slopes near a reversal where the exact map has a kink.
                engagement = np.clip(0.5 + (np.abs(encoder - internal) - observer.play) / 0.10,
                                     0.04, 1.)
                engagement[observer.play == 0.] = 1.
                internal_slope += engagement[:, None] * (encoder_slope - internal_slope)
                input_slope[i] = observer.gain[:, None] * (0.45 * encoder_slope + 0.55 * internal_slope)
            internal = np.clip(internal, encoder - observer.play, encoder + observer.play)
            inputs[i] = observer.gain * (0.45 * encoder + 0.55 * internal)

        if not differentiate:
            return observer.points(inputs) + force_change, None
        shapes = observer.points((inputs[:, None] + _PERTURBATIONS).reshape(-1, _CHANNELS))
        shapes = shapes.reshape(len(plan), _CHANNELS + 1, 31, 3)
        shape_slope = (shapes[:, 1:] - shapes[:, :1]).transpose(0, 2, 3, 1) / 0.004
        jacobian = shape_slope[..., None, :] * input_slope.transpose(0, 2, 1)[:, None, None]
        return shapes[:, 0] + force_change, jacobian.reshape(len(plan), 31, 3, -1)

    @staticmethod
    def _score(frame, predicted, plan, previous):
        gaps, _, _ = _segment_gaps(predicted, frame.zones)
        gaps = gaps.min(axis=-1)
        proximity = np.minimum(0., gaps - _CLEARANCE)
        violation = np.minimum(0., gaps - _MIN_CLEARANCE)
        tip_error = predicted[:, -1] - frame.goals
        rate = np.diff(plan, axis=0, prepend=np.zeros((1, _CHANNELS)))
        acceleration = np.diff(rate, axis=0, prepend=previous[None])
        return (np.sum(tip_error**2) + (_FIRST_TRACKING_COST - 1.) * np.sum(tip_error[0]**2) +
                _SPEED_COST * np.sum(rate**2) + _ACCELERATION_COST * np.sum(acceleration**2) +
                _CLEARANCE_COST * np.sum(proximity**2) + _VIOLATION_COST * np.sum(violation**2))

    @staticmethod
    def _solve(frame, predicted, jacobian, plan, previous, limits, lower, upper):
        x = plan.ravel()
        tip_error = predicted[:, -1] - frame.goals
        weights = np.ones(P)
        weights[0] = _FIRST_TRACKING_COST
        tip_matrix = (jacobian[:, -1] * np.sqrt(weights)[:, None, None]).reshape(-1, _SIZE)
        target = tip_matrix @ x - (tip_error * np.sqrt(weights)[:, None]).ravel()
        acceleration_target = np.zeros(_SIZE)
        acceleration_target[:_CHANNELS] = previous
        hessian = tip_matrix.T @ tip_matrix + _MOTION_COST
        gradient = -tip_matrix.T @ target - _ACCELERATION_COST * _ACCELERATION.T @ acceleration_target

        gaps, fraction, normals = _segment_gaps(predicted, frame.zones)
        # Keep neighboring pieces of the polyline in the QP when the nearest piece can change.
        near = ((gaps < 9.) & (gaps <= gaps.min(axis=2, keepdims=True) + 0.85))
        times, spheres, segments = np.nonzero(near)
        groups = times * 2 + spheres
        n_groups = 2 * P
        along = fraction[near, None, None]
        slopes = ((1. - along) * jacobian[times, segments] + along * jacobian[times, segments + 1])
        gap_matrix = np.einsum("mc,mcv->mv", normals[near], slopes)
        offsets = gaps[near] - gap_matrix @ x
        slack = sparse.csr_matrix((np.ones(len(times)), (np.arange(len(times)), groups)),
                                  shape=(len(times), n_groups))
        gap_rows = sparse.hstack((sparse.csr_matrix(gap_matrix), slack, slack))

        rate_lower = np.full(_SIZE, -_FUTURE_RATE)
        rate_upper = np.full(_SIZE, _FUTURE_RATE)
        rate_lower[:_CHANNELS], rate_upper[:_CHANNELS] = lower, upper
        identity = sparse.eye(_SIZE + 2 * n_groups, format="csr")
        constraints = sparse.vstack((
            identity,
            sparse.hstack((_DIFFERENCE, sparse.csr_matrix((_SIZE, 2 * n_groups)))),
            gap_rows,
        ), format="csc")
        lo = np.r_[np.maximum(np.tile(limits[0], P), x - 2.5), np.zeros(2 * n_groups),
                   rate_lower, _CLEARANCE - offsets]
        hi = np.r_[np.minimum(np.tile(limits[1], P), x + 2.5),
                   np.full(n_groups, _CLEARANCE - _MIN_CLEARANCE), np.full(n_groups, np.inf),
                   rate_upper, np.full(len(times), np.inf)]
        qp = osqp.OSQP()
        qp.setup(P=sparse.block_diag((sparse.csc_matrix(np.triu(hessian)),
                                     sparse.diags(np.repeat([_CLEARANCE_COST, _VIOLATION_COST],
                                                            n_groups))), format="csc"),
                 q=np.r_[gradient, np.zeros(2 * n_groups)], A=constraints, l=lo, u=hi,
                 verbose=False, eps_abs=0.0003, eps_rel=0.0003, max_iter=350,
                 adaptive_rho_interval=25)
        deficit = np.maximum(_CLEARANCE - gaps.min(axis=2).ravel(), 0.)
        soft_slack = np.minimum(deficit, _CLEARANCE - _MIN_CLEARANCE)
        qp.warm_start(x=np.r_[x, soft_slack, deficit - soft_slack])
        solution = qp.solve(raise_error=False)
        if solution.info.status_val not in (1, 2, 7) or solution.x is None or not np.isfinite(solution.x).all():
            return None
        return solution.x[:_SIZE].reshape(P, _CHANNELS)

    def _restore(self, frame, observer, plan, predicted, force_change, lower, upper):
        """Recheck the committed update using a shorter, locally linearized problem."""
        plan = plan.copy()
        first = plan[:1]

        def merit(points, command):
            gap = _segment_gaps(points, frame.zones[:1])[0].min()
            error = np.linalg.norm(points[0, -1] - frame.goals[0])
            return (error**2 + 35. * min(0., gap - 6.82)**2 +
                    8000. * min(0., gap - 5.7)**2 + 16. * np.sum((command - first)**2))

        command = first.copy()
        for _ in range(3):
            _, jac = self._rollout(frame, observer, command, force_change[:1])
            gaps, fraction, normals = _segment_gaps(predicted, frame.zones[:1])
            active = (gaps < 8.) & (gaps <= gaps.min(axis=2, keepdims=True) + 0.6)
            _, _, segments = np.nonzero(active)
            slope = jac[0, segments] + fraction[active, None, None] * (
                jac[0, segments + 1] - jac[0, segments])
            gap_matrix = np.einsum("mc,mcv->mv", normals[active], slope)
            weight = np.where(gaps[active] < 5.8, 8000., 35.)
            tracking = jac[0, -1]
            x = command.ravel()
            target = frame.goals[0] - predicted[0, -1] + tracking @ x
            qp = osqp.OSQP()
            hessian = tracking.T @ tracking + 16. * np.eye(_CHANNELS)
            # One slack per selected segment models the local clearance hinge.
            n = len(segments)
            constraint = sparse.vstack((
                sparse.eye(_CHANNELS + n),
                sparse.hstack((gap_matrix, sparse.eye(n))),
            ), format="csc")
            qp.setup(P=sparse.block_diag((np.triu(hessian), sparse.diags(weight, shape=(n, n))), format="csc"),
                     q=np.r_[-tracking.T @ target - 16. * first.ravel(), np.zeros(n)], A=constraint,
                     l=np.r_[lower, np.zeros(n), 6.82 - gaps[active] + gap_matrix @ x],
                     u=np.r_[upper, np.full(2 * n, np.inf)], verbose=False,
                     eps_abs=0.0001, eps_rel=0.0001, max_iter=300, adaptive_rho_interval=25)
            result = qp.solve(raise_error=False)
            if result.info.status_val not in (1, 2, 7) or result.x is None or not np.isfinite(result.x).all():
                break
            candidate = np.clip(result.x[:_CHANNELS], lower, upper)[None]
            points, _ = self._rollout(frame, observer, candidate, force_change[:1], differentiate=False)
            if merit(points, candidate) >= merit(predicted, command):
                break
            command, predicted = candidate, points
        plan[0] = command[0]
        return plan


def _segment_gaps(points, zones):
    """Signed sphere gaps to the closed segments and their closest-point data."""
    starts = points[:, None, :-1]
    directions = points[:, None, 1:] - starts
    relative = zones[:, :, None, :3] - starts
    fraction = np.clip(np.sum(relative * directions, axis=-1) /
                       np.maximum(np.sum(directions**2, axis=-1), 1e-12), 0., 1.)
    displacement = fraction[..., None] * directions - relative
    distance = np.linalg.norm(displacement, axis=-1)
    normals = displacement / np.maximum(distance[..., None], 1e-9)
    coincident = distance < 1e-9
    if np.any(coincident):
        # Pick a reproducible escape direction when the sphere lies on the segment.
        tangent = np.broadcast_to(directions, normals.shape)[coincident].copy()
        tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-12)
        axes = np.eye(3)[np.argmin(np.abs(tangent), axis=-1)]
        normal = axes - np.sum(axes * tangent, axis=-1, keepdims=True) * tangent
        normals[coincident] = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    return distance - zones[:, :, None, 3], fraction, normals
