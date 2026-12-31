"""Causal frame adapter used for smoke and evaluation."""
import numpy as np
from operators import SparseMap, Motion, compose
from run import Reconstruction
from deformation import Deformation


def checked(a, shape):
    a = np.asarray(a)
    if a.dtype.kind != 'f' or a.shape != shape or not np.isfinite(a).all():
        raise ValueError('invalid estimate')
    return a.astype('<f8')


class Session:
    def __init__(self, rest, shape, K):
        self.ids = np.arange(len(rest)).reshape(shape)[::2, ::2].ravel()
        self.map = SparseMap(rest, self.ids)
        self.pose = np.eye(4)
        self.surface = rest.copy()
        self.tracker = Reconstruction(rest, shape, K, self.map)
        self.field = Deformation(rest, shape, K, self.map)
        self.last = None

    def step(self, tracks, prior):
        stats = None if self.last is None else Motion().statistics(self.last, tracks)
        xi = checked(self.tracker.estimate(tracks, prior, stats, self.pose, self.surface), (6,))
        self.pose = compose(self.pose, xi)
        controls = checked(self.field.update(tracks, self.pose, self.surface), (len(self.ids), 3))
        self.surface = self.map.read(controls)
        self.last = tracks
        return xi, controls
