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
        # Convert exposure order to the slice-major order of the sparse projector.
        size = self.shape[0]*self.shape[1]
        order = np.arange(size).reshape(-1,2).T.flatten()
        lags = order[:,None]-order
        weights = data['fraction']
        self.mix = np.eye(size)*(1-weights.sum())
        self.start = np.zeros((size,self.shape[2]))
        for w,r,h in zip(weights,data['retention'],data['memory']):
            self.mix += w*(1-r)*(lags>0)*r**np.maximum(0,lags-1)
            self.start += w*r**order[:,None]*h
        self.I = data['fluence'][...,None]
        self.soft = data['soft'][...,None]
        self.b = data['flat'].copy()

    def readout(self, length):
        low = self.soft*self.I*np.exp(-.036*length)
        high = (1-self.soft)*self.I*np.exp(-.018*length)
        flux = (self.mix@(low+high).reshape(self.start.shape)+self.start).reshape(self.shape)
        prediction = -np.log(flux/self.I)/.026+self.b/self.I
        return prediction,flux,.036*low+.018*high

    def pullback(self, g, flux, absorption):
        return absorption*(self.mix.T@(g/(.026*flux)).reshape(self.start.shape)).reshape(self.shape)

    def initial_lengths(self, data, estimate):
        """Invert the panel in pulse order, imputing unavailable channels."""
        measured = self.I*np.exp(-.026*data['y'])
        w = data['fraction']
        r = data['retention'][:, None]
        memory = data['memory'].copy()
        transmission = np.empty_like(measured)
        for j in range(self.shape[1]):
            for s in range(2):
                direct = (measured[s,j]-w@memory)/(1-w.sum())
                pulse = np.where(data['valid'][s,j], direct, estimate[s,j])
                memory = r*memory+(1-r)*pulse
                transmission[s,j] = pulse/self.I[s,j]
        # With a 2:1 spectral ratio, transmission is quadratic in the
        # hard component. Use the positive root without cancellation.
        q = transmission.clip(.025, 1.)
        a = self.soft
        return -np.log(2*q/(1-a+np.sqrt((1-a)**2+4*a*q)))/.018
