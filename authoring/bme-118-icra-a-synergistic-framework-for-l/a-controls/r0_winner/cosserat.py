"""Cosserat model of the robot (C++ library cpp/build/libwbc.so, loaded with ctypes)."""
import ctypes
import os

import numpy as np
from scipy.optimize import least_squares

from . import config

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = os.environ.get("WBC_LIB", os.path.join(_HERE, "..", "cpp", "build", "libwbc.so"))
_lib = None
_CABLES = np.array([1, 2, 4, 5, 7, 8])
_MARKERS = np.array([10, 20, 30])
_NOISE = np.repeat([0.17, 0.20, 0.33], 3)
_TRANSMISSION_MEAN = np.repeat([1.0, 0.165], 6)
_TRANSMISSION_STD = np.repeat([0.052, 0.061], 6)
_TRANSMISSION_LOW = np.repeat([0.91, 0.06], 6)
_TRANSMISSION_HIGH = np.repeat([1.09, 0.27], 6)
_FORCE_NOISE = 0.004
_VELOCITY_NOISE = 0.0025
_VELOCITY_DECAY = 0.98
_LOAD_FREQUENCIES = np.array([0., 0.07, 0.13, 0.19, 0.25, 0.31])
_JUMP_PROBABILITY = 0.018
_FORCE = slice(12, 14)
_VELOCITY = slice(14, 16)
_EQUILIBRIUM = slice(16, 18)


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

    def observe(self, frame):
        """Return an additive (31,3) correction to the current backbone in mm."""
        if frame.k == 0:
            self._observer = _Observer(self, frame)
        return self._observer.update(frame) - frame.prior


class _Observer:
    """Calibrated play operator and marker filter in the physical model's coordinates."""

    def __init__(self, robot, frame):
        _, length, stiffness, torsion, offset, self.full_steps = robot.params
        self.model = CosseratRobot(robot.segments, delta=offset, length=length, EI=stiffness,
                                  GJ=torsion, pps=robot.pps, steps=robot.pps, threads=robot.threads)
        self.weight = frame.weight
        self.set_force(np.zeros(2))
        self.history = []
        parameters, covariance = self._calibrate(frame.bench_q, frame.bench_xyz)
        self.state = np.r_[parameters, np.zeros(6)]
        initial_covariance = np.diag(np.repeat([0.11**2, 0.016**2, 0.055**2], [14, 2, 2]))
        initial_covariance[:12, :12] = covariance

        # Keep several force dynamics in parallel so quiet periods can use a
        # tighter filter and periodic motion needn't share a fixed time scale.
        modes = np.arange(len(_LOAD_FREQUENCIES) + 1)
        combinations = np.array(np.meshgrid(modes, modes)).reshape(2, -1).T
        flexible = combinations == modes[-1]
        frequencies = np.r_[_LOAD_FREQUENCIES, 0.][combinations]
        decay = np.where(flexible, 0.68, _VELOCITY_DECAY)
        count = len(frequencies)
        self.weights = np.full(count, 1. / count)
        self.states = np.tile(self.state, (count, 1))
        self.covariances = np.tile(initial_covariance, (count, 1, 1))
        self.transition = np.tile(np.eye(len(self.state)), (count, 1, 1))
        axes = np.eye(2)
        cosine = np.cos(frequencies)
        tangent = np.sinc(frequencies / np.pi)
        rotation = decay * frequencies**2 * tangent
        self.transition[:, _FORCE, _FORCE] = cosine[:, :, None] * axes
        self.transition[:, _FORCE, _VELOCITY] = tangent[:, :, None] * axes
        self.transition[:, _FORCE, _EQUILIBRIUM] = (1. - cosine[:, :, None]) * axes
        self.transition[:, _VELOCITY, _FORCE] = -rotation[:, :, None] * axes
        self.transition[:, _VELOCITY, _VELOCITY] = (decay * cosine)[:, :, None] * axes
        self.transition[:, _VELOCITY, _EQUILIBRIUM] = rotation[:, :, None] * axes
        self.transition_transpose = self.transition.swapaxes(1, 2)
        self.process_noise = np.zeros_like(self.transition)
        self.process_noise[:, _FORCE, _FORCE] = np.where(
            flexible, 0.013**2, _FORCE_NOISE**2)[:, :, None] * axes
        self.process_noise[:, _VELOCITY, _VELOCITY] = np.where(
            flexible, 0.008**2, _VELOCITY_NOISE**2)[:, :, None] * axes
        self.process_noise[:, _EQUILIBRIUM, _EQUILIBRIUM] = 0.003**2 * axes
        jump_direction = np.column_stack((np.eye(2), np.zeros((2, 2)), 0.65 * np.eye(2)))
        self.jump_noise = np.zeros_like(initial_covariance)
        self.jump_noise[12:, 12:] = 0.105**2 * (jump_direction.T @ jump_direction)

    def forecast(self, samples):
        states = self.states.copy()
        forces = np.empty((samples, 2))
        for i in range(samples):
            states = np.einsum("mij,mj->mi", self.transition, states)
            states[:, _FORCE] = np.clip(states[:, _FORCE], -0.2, 0.2)
            forces[i] = self.weights @ states[:, _FORCE]
        return forces - self.state[_FORCE]

    def set_force(self, force):
        self.model.set_loads((*force, -self.weight), (0., 0., -1.))

    def points(self, inputs):
        actions = 0.001 * inputs
        try:
            return 1000. * self.model.shape(actions)
        except RuntimeError:
            self.model.params[5] = self.full_steps
            try:
                return 1000. * self.model.shape(actions)
            finally:
                self.model.params[5] = self.model.pps

    def _calibrate(self, encoder, measured):
        # Each fixture pose approached its encoder reading from zero play state.
        cable_positions = encoder[:, _CABLES]
        perturbations = np.zeros((7, 9))
        perturbations[1:, _CABLES] = 0.002 * np.eye(6)
        cached_parameters = None

        def linearize(parameters):
            nonlocal cached_parameters, residual, jacobian
            if np.array_equal(parameters, cached_parameters):
                return
            gain, play = parameters.reshape(2, 6)
            internal = np.sign(cable_positions) * np.maximum(np.abs(cable_positions) - play, 0.)
            blended = 0.45 * cable_positions + 0.55 * internal
            inputs = encoder.copy()
            inputs[:, _CABLES] = gain * blended
            perturbed = inputs[:, None, :] + perturbations
            shapes = self.points(perturbed.reshape(-1, 9))[:, _MARKERS]
            shapes = shapes.reshape(len(encoder), 7, 3, 3)
            residual = np.r_[((shapes[:, 0] - measured) / 0.105).ravel(),
                             (parameters - _TRANSMISSION_MEAN) / _TRANSMISSION_STD]
            slope = (shapes[:, 1:] - shapes[:, :1]).reshape(len(encoder), 6, 9)
            slope = slope.transpose(0, 2, 1) / (0.002 * 0.105)
            play_slope = -0.55 * gain * np.sign(cable_positions) * (np.abs(cable_positions) > play)
            jacobian = np.vstack((
                np.concatenate((slope * blended[:, None], slope * play_slope[:, None]), axis=2)
                .reshape(-1, 12),
                np.diag(1. / _TRANSMISSION_STD),
            ))
            cached_parameters = parameters.copy()

        residual = jacobian = None

        def fun(parameters):
            linearize(parameters)
            return residual

        def jac(parameters):
            linearize(parameters)
            return jacobian

        fit = least_squares(fun, _TRANSMISSION_MEAN, jac=jac,
                            bounds=(_TRANSMISSION_LOW, _TRANSMISSION_HIGH), max_nfev=20)
        return fit.x, np.linalg.inv(fit.jac.T @ fit.jac)

    def _inputs(self, state):
        gain, play = state[:12].reshape(2, 6)
        internal = np.zeros(6)
        play_slope = np.zeros(6)
        for encoder in self.history:
            cables = encoder[_CABLES]
            low, high = cables - play, cables + play
            play_slope = np.where(internal < low, -1., np.where(internal > high, 1., play_slope))
            internal = np.clip(internal, low, high)
        encoder = self.history[-1]
        blended = 0.45 * encoder[_CABLES] + 0.55 * internal
        inputs = encoder.copy()
        inputs[_CABLES] = gain * blended
        return inputs, internal, blended, 0.55 * gain * play_slope

    def _measurement(self, state, visible):
        inputs, _, blended, play_slope = self._inputs(state)
        self.set_force(state[_FORCE])
        perturbations = np.zeros((7, 9))
        perturbations[1:, _CABLES] = 0.002 * np.eye(6)
        shapes = self.points(inputs + perturbations)
        shape = shapes[0]
        input_slope = (shapes[1:] - shape).transpose(1, 2, 0) / 0.002
        force_slope = np.empty((len(shape), 3, 2))
        for axis, step in enumerate(np.eye(2) * 0.002):
            self.set_force(state[_FORCE] + step)
            force_slope[..., axis] = (self.points(inputs)[0] - shape) / 0.002
        marker_slope = input_slope[_MARKERS].reshape(9, 6)[visible]
        observation = np.zeros((visible.sum(), len(state)))
        observation[:, :6] = marker_slope * blended
        observation[:, 6:12] = marker_slope * play_slope
        observation[:, _FORCE] = force_slope[_MARKERS].reshape(9, 2)[visible]
        return shape, force_slope, observation

    def update(self, frame):
        self.history.append(frame.encoder.copy())
        priors = np.einsum("mij,mj->mi", self.transition, self.states)
        priors[:, _FORCE] = np.clip(priors[:, _FORCE], -0.2, 0.2)
        weights = 0.996 * self.weights + 0.004 / len(self.weights)
        prior = weights @ priors
        visible = np.isfinite(frame.markers.ravel())
        shape, self.force_slope, observation = self._measurement(prior, visible)
        innovation = (frame.markers - shape[_MARKERS]).ravel()[visible] - (priors - prior) @ observation.T
        self._filter(priors, weights, observation, innovation, np.diag(_NOISE[visible] ** 2))
        inputs, internal, _, _ = self._inputs(self.state)
        self.gain = np.ones(9)
        self.play = np.zeros(9)
        self.internal = frame.encoder.copy()
        self.gain[_CABLES], self.play[_CABLES] = self.state[:12].reshape(2, 6)
        self.internal[_CABLES] = internal
        self.set_force(self.state[_FORCE])
        return self.points(inputs)[0]

    def _filter(self, priors, weights, observation, innovation, measurement_noise):
        covariance = self.transition @ self.covariances @ self.transition_transpose + self.process_noise
        # Each motion model allows either a smooth update or an abrupt load step.
        predicted = np.stack((covariance, covariance + self.jump_noise))
        cross = predicted @ observation.T
        variance = observation @ cross + measurement_noise
        rhs = np.concatenate((np.broadcast_to(innovation[..., None], (*variance.shape[:-1], 1)),
                              cross.swapaxes(-1, -2)), axis=-1)
        solved = np.linalg.solve(variance, rhs)
        means = priors + np.einsum("jmik,jmk->jmi", cross, solved[..., 0])
        updated = predicted - cross @ solved[..., 1:]
        likelihood = -0.5 * (np.sum(innovation * solved[..., 0], axis=-1) +
                             np.linalg.slogdet(variance)[1])
        likelihood += np.log([[1. - _JUMP_PROBABILITY], [_JUMP_PROBABILITY]])
        model_likelihood = np.logaddexp(likelihood[0], likelihood[1])
        conditional = np.exp(likelihood - model_likelihood)
        self.states = np.einsum("jm,jmi->mi", conditional, means)
        delta = means - self.states
        self.covariances = np.einsum("jm,jmik->mik", conditional,
                                     updated + delta[..., None] * delta[..., None, :])
        log_weights = np.log(weights) + model_likelihood
        self.weights = np.exp(log_weights - np.max(log_weights))
        self.weights /= self.weights.sum()
        self.states[:, :12] = np.clip(self.states[:, :12], _TRANSMISSION_LOW, _TRANSMISSION_HIGH)
        self.states[:, _FORCE] = np.clip(self.states[:, _FORCE], -0.2, 0.2)
        self.states[:, _VELOCITY] = np.clip(self.states[:, _VELOCITY], -0.055, 0.055)
        self.states[:, _EQUILIBRIUM] = np.clip(self.states[:, _EQUILIBRIUM], -0.2, 0.2)
        self.state = self.weights @ self.states
