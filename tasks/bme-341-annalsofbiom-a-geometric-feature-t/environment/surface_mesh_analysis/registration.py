# Modified for array inputs and stable normalization. Apache-2.0.
import numpy as np


class Registration:
    def __init__(self, source, target, radius):
        self.TY, self.X = source, target
        self.M, self.D = source.shape
        self.N = len(target)
        self.w = 0.
        self.sigma2 = radius**2
        self.decay_factor = 0.05
        self.expectation()

    def expectation(self):
        """Override expectation step to downscale contributions from distant source points."""
        distances = np.linalg.norm(self.TY[:, None, :] - self.X[None, :, :], axis=2)
        d2 = distances**2
        P = np.exp(-(d2 - d2.min(axis=0)) / (2 * self.sigma2))

        c = (2 * np.pi * self.sigma2) ** (self.D / 2) * self.w / (1.0 - self.w) * self.M / self.N
        den = np.clip(np.sum(P, axis=0, keepdims=True), np.finfo(self.X.dtype).eps, None) + c
        self.P = P / den

        self.P *= np.exp(-self.decay_factor * distances)
        self.P /= np.sum(self.P, axis=0, keepdims=True)

        self.Pt1 = np.sum(self.P, axis=0)
        self.P1 = np.sum(self.P, axis=1)
        self.Np = np.sum(self.P1)
        self.PX = np.matmul(self.P, self.X)

    def patches(self):
        """Local segmentation samples and ownership for each predicted vertex."""
        d2 = ((self.TY[:, None] - self.X)**2).sum(2)
        score = self.P * np.exp(-d2 / (4*self.sigma2))
        j = np.argpartition(-score, 47, axis=1)[:, :48]
        return self.X[j], np.take_along_axis(self.P, j, axis=1)


def initialize(md, faces, uv, candidates, covariance, ids, anchors):
    """Return predicted MS coordinates and any per-case state."""
    return md.copy(), None


def refine(md, faces, uv, candidates, covariance, ids, anchors, initial, state, patches, ownership):
    """Return final MS coordinates on the MD material mesh."""
    return initial
