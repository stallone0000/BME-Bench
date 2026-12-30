"""Linear fan-beam detector response and its Euclidean transpose."""

import numpy as np


class Response:
    def __init__(self, data):
        self.rays = data["rays"]
        self.transposes = tuple(ray.T.tocsr() for ray in self.rays)
        self.n = int(data["n"])
        self.shape = data["y"].shape
        self.d = np.asarray(data["encoder"], dtype=float).copy()
        self.b = np.zeros(self.shape[-1])

    def ideal(self, image):
        return np.stack([
            ray @ section.ravel() for ray, section in zip(self.rays, image)
        ]).reshape(self.shape)

    def ideal_transpose(self, sino):
        return np.stack([
            ray @ section.ravel()
            for ray, section in zip(self.transposes, sino)
        ]).reshape(2, self.n, self.n)

    @staticmethod
    def sensitivity(ideal):
        slope = np.zeros_like(ideal)
        slope[..., :-1] += 0.5 * ideal[..., 1:]
        slope[..., 1:] -= 0.5 * ideal[..., :-1]
        return slope

    @staticmethod
    def mix(ideal, drift):
        left = (0.22 - 0.5 * drift)[..., None]
        right = (0.22 + 0.5 * drift)[..., None]
        result = 0.56 * ideal
        result[..., 1:] += left * ideal[..., :-1]
        result[..., :-1] += right * ideal[..., 1:]
        return result

    @staticmethod
    def mix_transpose(sino, drift):
        left = (0.22 - 0.5 * drift)[..., None]
        right = (0.22 + 0.5 * drift)[..., None]
        result = 0.56 * sino
        result[..., :-1] += left * sino[..., 1:]
        result[..., 1:] += right * sino[..., :-1]
        return result

    def project(self, image):
        return self.mix(self.ideal(image), self.d)

    def backproject(self, sino):
        return self.ideal_transpose(self.mix_transpose(sino, self.d))
