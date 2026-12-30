"""Cosserat model of the robot (C++ library cpp/build/libwbc.so, loaded with ctypes)."""
import ctypes
import os

import numpy as np

from . import config
from ._optim import box_quadratic

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = os.environ.get("WBC_LIB", os.path.join(_HERE, "..", "cpp", "build", "libwbc.so"))
_lib = None


_CABLES = np.array([1, 2, 4, 5, 7, 8])
_MARKER_NODES = np.array([10, 20, 30])
_MARKER_NOISE = np.array([.17, .20, .33])
_LOW = np.repeat([.91, .06, -.2], [6, 6, 2])
_HIGH = np.repeat([1.09, .27, .2], [6, 6, 2])
_CABLE_STEPS = np.vstack((np.zeros(9), np.eye(9)[_CABLES]))


def _route(travel, encoder, relaxed):
    x = encoder - relaxed
    effective = travel.copy()
    effective[_CABLES] -= .145 * x[_CABLES]
    effective[4:6] -= .21 * np.array([-encoder[2], encoder[1]]) + x[0] * np.array([.027, -.020])
    effective[7:9] += (.24 * np.array([-encoder[5], encoder[4]]) - .11 * encoder[1:3]
                       - x[3] * np.array([-.025, .028]))
    return effective


# Encoder derivative of the guide routing after the relaxation update.
_GUIDE_JACOBIAN = np.column_stack([_route(np.zeros(9), axis, .14 * axis) for axis in np.eye(9)])
_SETTLED_GUIDE_JACOBIAN = np.column_stack([_route(np.zeros(9), axis, axis) for axis in np.eye(9)])
_GUIDE_JACOBIAN[[0, 3, 6], [0, 3, 6]] = 1.
_SETTLED_GUIDE_JACOBIAN[[0, 3, 6], [0, 3, 6]] = 1.


def _load():
    global _lib
    if _lib is None:
        if not os.path.exists(_LIB):
            raise RuntimeError("cpp/build/libwbc.so not found: run cpp/build.sh")
        _lib = ctypes.CDLL(_LIB)
        _lib.wbc_solve_batch.restype = None
    return _lib


def _p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class CosseratRobot:
    """Multi-segment tendon-driven robot; `shape(actions)` returns the backbone points (n, 10 S + 1, 3).

    Each shape is the exact solution of the Cosserat boundary-value problem (Newton shooting), warm-started
    from the previous call when `warm=True` (closed-loop use) and from constant curvature otherwise.
    """

    def __init__(self, segments=3, delta=config.DELTA_NOMINAL, tip_load=(0, 0, 0), distributed_load=(0, 0, 0),
                 length=config.SEGMENT_LENGTH, EI=config.EI, GJ=config.GJ, pps=config.POINTS_PER_SEGMENT,
                 steps=40, threads=1):
        self.segments, self.pps, self.threads = segments, pps, threads
        self.params = np.array([segments, length, EI, GJ, delta, steps], float)
        self.set_loads(tip_load, distributed_load)
        self._u = None

    @classmethod
    def real(cls, segments=3, **kw):
        args = dict(config.REAL)
        args.update(kw)
        return cls(segments, **args)

    def set_loads(self, tip_load=(0, 0, 0), distributed_load=(0, 0, 0)):
        self.loads = np.array(list(tip_load) + list(distributed_load), float)

    def shape(self, actions, warm=False):
        lib = _load()
        a = np.ascontiguousarray(np.atleast_2d(actions), float)
        n = len(a)
        if not (warm and self._u is not None and len(self._u) == n):
            self._u = np.zeros((n, 2 * self.segments))
            warm = False
        pts = np.zeros((n, self.segments * self.pps + 1, 3))
        ok = np.zeros(n, np.int32)
        lib.wbc_solve_batch(_p(self.params), _p(self.loads), self.pps, n, _p(a), _p(self._u), int(warm), _p(pts),
                            _p(ok), self.threads)
        if not ok.all():
            raise RuntimeError(f"Cosserat solver did not converge for {int((ok == 0).sum())} of {n} actions")
        return pts

    def _backbone(self, effective, force=None):
        if force is None:
            force = self._state[12:]
        self.set_loads((*force, -self._weight), (0., 0., -1.))
        return 1000. * self.shape(.001 * effective)

    def _calibrate(self, frame):
        """Fit the twelve cable parameters against independent fixture poses."""
        encoder = frame.bench_q
        pull = encoder[:, _CABLES]
        values = np.r_[np.ones(6), np.full(6, .165)]
        precision = 1. / np.r_[np.full(6, .052), np.full(6, .061)]**2
        reference = values.copy()
        h = .002

        def system(parameters):
            gain, gap = parameters.reshape(2, 6)
            z = np.clip(0., pull - gap, pull + gap)
            travel = .45 * pull + .55 * z
            q = encoder.copy()
            q[:, _CABLES] = gain * travel
            actions = q[:, None, :] + h * _CABLE_STEPS
            shapes = self._backbone(actions.reshape(-1, 9), (0., 0.))
            xyz = shapes[:, 10::10].reshape(len(q), 7, 9)
            gradients = (xyz[:, 1:] - xyz[:, :1]).transpose(0, 2, 1) / h
            gap_gradient = -.55 * gain * np.sign(z)
            jacobian = np.concatenate((gradients * travel[:, None, :],
                                       gradients * gap_gradient[:, None, :]), axis=2)
            residual = frame.bench_xyz.reshape(len(q), 9) - xyz[:, 0]
            return jacobian.reshape(-1, 12) / .105, residual.ravel() / .105

        for _ in range(4):
            jac, residual = system(values)
            information = jac.T @ jac + np.diag(precision)
            gradient = precision * (values - reference) - jac.T @ residual
            delta = box_quadratic(information, gradient, _LOW[:12] - values,
                                  _HIGH[:12] - values, np.zeros(12))
            values += delta
            if np.max(np.abs(delta)) < 1.e-5:
                break
        self._state = np.r_[values, 0., 0.]
        self._cov = np.zeros((14, 14))
        self._cov[:12, :12] = np.linalg.inv(information)
        self._cov[12:, 12:] = .115**2 * np.eye(2)

    def _transmission(self, frame):
        """Recover play state and its local derivative from the measured encoders."""
        gain, gap = self._state[:12].reshape(2, 6)
        z = np.zeros(6)
        slope = np.zeros(6)
        for encoder in self._encoder_history:
            lower, upper = encoder - gap, encoder + gap
            slope = np.where(z < lower, -1., np.where(z > upper, 1., slope))
            z = np.clip(z, lower, upper)
        travel = .45 * frame.encoder[_CABLES] + .55 * z
        q = frame.encoder.copy()
        q[_CABLES] = gain * travel
        effective = _route(q, frame.encoder, self._relaxed)
        return effective, z, travel, .55 * gain * slope

    def predict_motion(self, encoder, derivative=False, settled=False):
        """Apply the installed transmission to a candidate next encoder pose."""
        relaxed = encoder if settled else .86 * self._relaxed + .14 * encoder
        gain, gap = self._state[:12].reshape(2, 6)
        pulls = encoder[_CABLES]
        z = np.clip(self._play, pulls - gap, pulls + gap)
        q = encoder.copy()
        q[_CABLES] = gain * (.45 * pulls + .55 * z)
        effective = _route(q, encoder, relaxed)
        if derivative:
            jac = (_SETTLED_GUIDE_JACOBIAN if settled else _GUIDE_JACOBIAN).copy()
            active = (self._play <= pulls - gap) | (self._play >= pulls + gap)
            jac[_CABLES, _CABLES] += gain * (.45 + .55 * active)
            return effective, jac
        return effective

    def _update_state(self, prediction, jacobian, residual, noise):
        # Mixture of ordinary force drift and a jump. The marker innovation
        # determines the jump probability in the observable directions.
        base = self._cov.copy()
        base[12:, 12:] += .010**2 * np.eye(2)
        jump = base.copy()
        jump[12:, 12:] += .090**2 * np.eye(2)
        estimates, covariances, scores = [], [], []
        for covariance, frequency in ((base, .965), (jump, .035)):
            cross = covariance @ jacobian.T
            innovation = jacobian @ cross + np.diag(noise**2)
            gain = np.linalg.solve(innovation, cross.T).T
            delta = gain @ residual
            estimates.append(delta)
            covariances.append(covariance - gain @ cross.T)
            score = np.linalg.slogdet(innovation)[1] + residual @ np.linalg.solve(innovation, residual)
            scores.append(np.log(frequency) - .5 * score)
        weights = np.exp(scores - np.max(scores))
        weights /= weights.sum()
        delta = weights @ estimates
        self._cov = sum(w * (p + np.outer(d - delta, d - delta))
                        for w, p, d in zip(weights, covariances, estimates))
        self._cov = .5 * (self._cov + self._cov.T)
        self._state = np.clip(prediction + delta, _LOW, _HIGH)
        return weights[1]

    def observe(self, frame):
        """Return an additive (31,3) correction to the current backbone in mm."""
        if frame.k == 0 or not hasattr(self, "_encoder_history"):
            self._weight = frame.weight
            self._encoder_history = []
            self._relaxed = np.zeros(9)
            self._force_trend = np.zeros(2)
            self._calibrate(frame)
        self._encoder_history.append(frame.encoder[_CABLES])
        self._relaxed = .86 * self._relaxed + .14 * frame.encoder
        previous_force = self._state[12:].copy()
        self._state[12:] = self.forecast_force()
        effective, _, travel, gap_gradient = self._transmission(frame)
        visible = np.isfinite(frame.markers).all(axis=1)
        nodes = _MARKER_NODES[visible]
        noise = np.repeat(_MARKER_NOISE[visible], 3)
        h = .002
        shapes = self._backbone(effective + h * _CABLE_STEPS)
        current = shapes[0]
        jac = (shapes[1:, nodes] - current[nodes]).reshape(6, -1).T / h
        force_jac = []
        for offset in h * np.eye(2):
            shifted = self._backbone(effective, self._state[12:] + offset)[0]
            force_jac.append((shifted[nodes] - current[nodes]).ravel() / h)
        jac = np.column_stack((jac * travel, jac * gap_gradient, np.transpose(force_jac)))
        residual = (frame.markers[visible] - current[nodes]).ravel()
        jump = self._update_state(self._state, jac, residual, noise)
        drift = np.clip(self._state[12:] - previous_force, -.018, .018)
        self._force_trend = (1. - jump) * (.75 * self._force_trend + .25 * drift)
        effective, self._play, _, _ = self._transmission(frame)
        return self._backbone(effective)[0] - frame.prior

    def forecast_force(self):
        """One-interval load extrapolation from the filtered lateral drift."""
        return np.clip(self._state[12:] + .65 * self._force_trend, -.2, .2)
