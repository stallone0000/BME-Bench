import numpy as np


class Response:
    def __init__(self, data):
        self.rays = data['rays']
        self.n = int(data["n"])
        self.d = data['encoder'].copy()
        self.b = np.zeros(data['y'].shape[-1])
        self.shape = data['y'].shape

    def project(self, f):
        return np.stack([a @ z.ravel() for a,z in zip(self.rays,f)]).reshape(self.shape)

    def backproject(self, g):
        return np.stack([a.T @ z.ravel() for a,z in zip(self.rays,g)]).reshape(2,self.n,self.n)
