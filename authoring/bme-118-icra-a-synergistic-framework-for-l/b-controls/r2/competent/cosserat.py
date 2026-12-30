"""Cosserat model of the robot (C++ library cpp/build/libwbc.so, loaded with ctypes)."""
import ctypes
import os

import numpy as np
from scipy.optimize import least_squares

from . import config

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = os.environ.get("WBC_LIB", os.path.join(_HERE, "..", "cpp", "build", "libwbc.so"))
_lib = None

CABLES = np.array([1, 2, 4, 5, 7, 8])
NOISE = np.array([0.17, 0.20, 0.33])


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


def route(e, z, m, gain):
    x = e - m
    q = gain * (0.45 * e + 0.55 * z)
    for p in range(3):
        q[..., 3 * p + 1:3 * p + 3] -= 0.145 * x[..., 3 * p + 1:3 * p + 3]
    q[..., 4] += 0.21 * e[..., 2] - 0.027 * x[..., 0]
    q[..., 5] += -0.21 * e[..., 1] + 0.020 * x[..., 0]
    q[..., 7] += -0.24 * e[..., 5] - 0.11 * e[..., 1] + 0.025 * x[..., 3]
    q[..., 8] += 0.24 * e[..., 4] - 0.11 * e[..., 2] - 0.028 * x[..., 3]
    return q


def react(q, r, T, D):
    q = q.copy()
    for j in range(2):
        q[..., 3 * j:3 * j + 3] -= np.array([0.12, 0.035, 0.035]) * np.clip(r[j][[2, 0, 1]], -3, 3)
        q[..., 3 * j] -= 0.62 * T[j] + 0.006 * min(D[j], 80.0)
    return q


def clearance(P, zones):
    a = P[:-1]
    v = P[1:] - a
    out = np.zeros(2)
    for j in range(2):
        w = zones[j, :3] - a
        t = np.clip((w * v).sum(1) / (v * v).sum(1), 0, 1)
        out[j] = np.sqrt(((w - v * t[:, None]) ** 2).sum(1)).min() - zones[j, 3]
    return out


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

    # ---- model-based estimator -------------------------------------------------------------
    def body(self, q, F, w):
        self.set_loads((F[0], F[1], -w), (0, 0, -1))
        return self.shape(np.atleast_2d(q) * 1e-3) * 1e3

    def calibrate(self, f):
        bq = np.asarray(f.bench_q)

        def res(x):
            g = np.ones(9)
            b = np.zeros(9)
            g[CABLES], b[CABLES] = x[:6], x[6:]
            z = np.clip(0 * bq, bq - b, bq + b)
            P = self.body(g * (0.45 * bq + 0.55 * z), (0, 0), f.weight)
            return ((P[:, 10::10] - f.bench_xyz) / 0.105).ravel()
        x0 = np.r_[np.ones(6), np.full(6, 0.16)]
        sol = least_squares(res, x0, bounds=(np.r_[np.full(6, .9), np.full(6, .04)], np.r_[np.full(6, 1.1), np.full(6, .3)]),
                            diff_step=1e-4, max_nfev=40)
        self.gain = np.ones(9)
        self.b = np.zeros(9)
        self.gain[CABLES], self.b[CABLES] = sol.x[:6], sol.x[6:]

    def observe(self, frame):
        f = frame
        if f.k == 0:
            self.calibrate(f)
            self.z = np.zeros(9)
            self.m = np.zeros(9)
            self.l = np.zeros(9)
            self.r = np.zeros((2, 3))
            self.a = np.zeros((2, 3))
            self.H = np.zeros(2)
            self.T = np.zeros(2)
            self.D = np.zeros(2)
            self.W = np.zeros(2)
            self.F = np.zeros(2)
            self.prev = None
        e = np.asarray(f.encoder, float)
        self.z = np.clip(self.z, e - self.b, e + self.b)
        self.m = 0.86 * self.m + 0.14 * e
        q = react(route(e, self.z, self.m, self.gain), self.r, self.T, self.D)
        self.q = q
        # lateral load: one regularized Gauss-Newton step around the smoothed estimate (EWMA prior)
        Fs = self.F
        trial = np.array([Fs, Fs + [0.01, 0], Fs + [0, 0.01]])
        pts = np.stack([self.body(q, t, f.weight)[0] for t in trial])
        Jf = (pts[1:, 10::10] - pts[0, 10::10]) / 0.01
        obs = (np.asarray(f.markers) - pts[0, 10::10]) / NOISE[:, None]
        mask = np.isfinite(obs)
        A = (Jf / NOISE[None, :, None]).transpose(1, 2, 0)[mask]
        lam = 1.0 / 0.03 ** 2
        dF = np.linalg.solve(A.T @ A + lam * np.eye(2), A.T @ obs[mask])
        Fn = np.clip(Fs + dF, -0.2, 0.2)
        self.F = 0.6 * Fs + 0.4 * Fn if f.k else Fn
        B = pts[0] + (Jf.shape and 0) + np.tensordot(pts[1:] - pts[0], (self.F - Fs) / 0.01, axes=(0, 0))
        # bookkeeping of the previous transition (sleeve, heat) from the estimated pose
        if self.prev is not None:
            sl, zn = self.prev
            for j in range(2):
                self.r[j] = B[10 * (j + 1)] - sl[j] - self.a[j]
                self.a[j] = self.a[j] + 0.16 * self.r[j]
            L = (self.r ** 2).sum(1)
            G = clearance(B, zn)
            self.W = self.W + L
            self.H = 0.71 * self.H + 0.29 * (np.exp((8 - np.maximum(0, G)) / 3) + 0.105 * L)
            self.T = 0.8 * self.T + 0.02 * self.T[::-1] + 0.18 * self.H
            self.D = self.D + (np.maximum(0, self.T - 0.55) / 0.45) ** 2
        self.prev = (np.array(f.sleeves), np.array(f.zones[0]))
        self.l = 0.52 * self.l + 0.48 * np.asarray(f.command)
        self.B = B
        return B - f.prior
