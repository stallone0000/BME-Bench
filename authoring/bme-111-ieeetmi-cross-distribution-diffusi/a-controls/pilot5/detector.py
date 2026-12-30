import numpy as np


class Response:
    def raw(self, f):
        return np.stack([m @ z.ravel() for m,z in zip(self.rays,f)]).reshape(self.shape)

    @staticmethod
    def shear(p):
        diff = np.zeros_like(p)
        diff[..., 1:] -= .5*p[..., :-1]
        diff[..., :-1] += .5*p[..., 1:]
        return diff

    def blend(self, p, sign=1):
        d = self.d[..., None]*sign*.5
        z = .56*p
        z[..., 1:] += (.22-d)*p[..., :-1]
        z[..., :-1] += (.22+d)*p[..., 1:]
        return z

    def project(self, f):
        return self.blend(self.raw(f))

    def backproject(self, g):
        return np.stack([m @ z.ravel() for m,z in zip(self.transposes,self.blend(g,-1))]).reshape(2,self.n,self.n)

    def __init__(self, data):
        self.rays = data['rays']
        self.d = data['encoder'].copy()
        self.b = np.zeros(data['y'].shape[-1])
        self.shape = data['y'].shape
        self.n = int(data['n'])
        self.transposes = tuple(m.T.tocsr() for m in self.rays)
