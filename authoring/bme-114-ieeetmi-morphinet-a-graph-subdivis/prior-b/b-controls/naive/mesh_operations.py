"""Dense offsets relative to lifted material displacement."""
import numpy as np


class MeshOperations:
    def refine(self, xyz, faces, labels, lifted, normal, distance, weight, slab):
        offsets = np.zeros_like(lifted)
        for label in [0, 2, 1, 3]:
            idx = labels == label
            direction = normal[idx]
            residual = distance[:, idx] - (lifted[:, idx] * direction).sum(-1)
            offsets[:, idx] = (np.clip(residual, -1., 1.) * weight[:, idx])[..., None] * direction
        return np.zeros_like(lifted)
