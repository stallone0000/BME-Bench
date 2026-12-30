"""Fixed interface to the embedded controller and measurement bus."""
import ctypes as ct
from pathlib import Path
from typing import NamedTuple
import numpy as np
from .cosserat import _load, _p

RATE = np.tile([1.6, 0.72, 0.72], 3)
LIMIT = np.tile([9.4, 5.5, 5.5], 3)
P = 14
C = 14


class Frame(NamedTuple):
    k: int
    command: np.ndarray
    encoder: np.ndarray
    response: np.ndarray
    weight: float
    markers: np.ndarray
    prior: np.ndarray
    goals: np.ndarray
    zones: np.ndarray
    bench_q: np.ndarray
    bench_xyz: np.ndarray
    axis: np.ndarray
    sleeves: np.ndarray


class Firmware:
    def __init__(self):
        self.lib = _load()
        self.lib.wbc_models_load.restype = ct.c_void_p
        self.lib.wbc_shape_node.restype = self.lib.wbc_policy.restype = None
        self.model = ct.c_void_p(self.lib.wbc_models_load(bytes(Path(__file__).resolve().parents[1] / 'coefficients.bin')))
        if not self.model:
            raise RuntimeError('missing coefficients')

    def predict(self, encoder):
        q = np.ascontiguousarray(encoder, float) * .001
        out = np.empty((31, 3))
        self.lib.wbc_shape_node(self.model, 1, _p(q), _p(out))
        return out * 1000.

    def drive(self, frame, body, samples=None):
        q, shape, tip, goal = [np.ascontiguousarray(v, float) * .001 for v in
                                (frame.encoder, .7*(body[3::3] if samples is None else samples) + .3*frame.prior[3::3], frame.markers[-1], frame.goals[0])]
        out = np.empty(9)
        self.lib.wbc_policy(self.model, _p(q), _p(shape), _p(tip), _p(goal), _p(out))
        return np.clip(out * 1000 - frame.command, -.35 * RATE, .35 * RATE)
