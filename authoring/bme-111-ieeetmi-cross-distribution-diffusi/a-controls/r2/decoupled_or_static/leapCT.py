import numpy as np

class CTReconstructor:
    def __init__(self,data):
        self.q = data
        self.d = data['encoder'].copy()
        self.b = data['flat'].copy()

    def project(self,f):
        return np.stack([m@u.ravel() for m,u in zip(self.q['rays'],f)]).reshape(self.q['y'].shape)

    def back(self,g):
        return np.stack([m.T@u.ravel() for m,u in zip(self.q['rays'],g)]).reshape(self.q['reference'].shape)

    def mix(self,a,d):
        v = np.pad(a,[(0,0),(0,0),(1,1)])
        return .56*a+.22*(v[...,2:]+v[...,:-2])+d[...,None]*.5*(v[...,2:]-v[...,:-2])

    def A(self,f):
        return self.mix(self.project(f),self.d)

    def AT(self,g):
        return self.back(self.mix(g,-self.d))

    def apply_data_consistency(self,x,stage):
        mask = self.q['mask']
        weights = self.q['valid']/np.maximum(self.A(np.ones_like(x)*mask),1.)
        den = np.maximum(self.AT(self.q['valid'].astype(float)),.1)
        for _ in range(40):
            x = (x+self.AT(weights*(self.q['y']-self.A(x)))/den).clip(0,2.5)*mask
        return x,self.d,self.b,0,1.
