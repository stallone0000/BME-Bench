"""Local nonlinear system identification from free dynamometer strokes."""
import numpy as np


def contrast(packet):
    # A trimmed contrast tolerates single-sample dropouts on either plateau.
    x = np.sort(packet.reshape(*packet.shape[:-2], 2, 5, 4), axis=-2)
    r = x[...,1:-1,:]
    z = np.clip(r, r[...,1:2,:]-.055, r[...,1:2,:]+.055).mean(-2)
    return z[...,1,:]-z[...,0,:]


I,J = np.triu_indices(3)


def force_basis(f):
    return np.concatenate([f,f[...,I]*f[...,J]],-1)


def identify(samples, response):
    # Estimate the dead band by pooling innovations across trials and axes.
    z = contrast(samples).astype(float)
    force = force_basis(z[:,:,:3]).reshape(-1,9)
    y = response.astype(float)
    p = np.zeros_like(y)
    p[:,1:] = y[:,:-1]
    v = y-p
    lag = np.zeros_like(y)
    lag[:,1:] = v[:,:-1]
    memory = np.concatenate([p,lag],2).reshape(-1,6)
    delta = v.reshape(-1,3)
    pressure = z[:,:,3]
    time = np.arange(1,z.shape[1]+1)
    best = np.inf
    for h in np.arange(.23,.64,.02):
        index = np.maximum.accumulate((abs(pressure)>h)*time,axis=1)
        side = np.take_along_axis(pressure,np.maximum(0,index-1),1).reshape(-1,1)>0
        x = np.concatenate([memory,force,force*side],1)
        def solve(weights):
            xt = x.T*weights
            return np.linalg.solve(xt@x+.035*np.eye(x.shape[1]),xt@delta)
        coef = solve(1.)
        for _ in range(2):
            err = np.sum((x@coef-delta)**2,axis=1)
            coef = solve(1/(1+err/.24))
        score = np.log1p(np.sum((x@coef-delta)**2,axis=1)/.15).mean()
        if score<best:
            best, params = score,(h,coef)
    return params


class Wrist:
    def __init__(self, sweeps, encoder, lengths):
        params = [identify(x[:,:l],y[:,:l]) for x,y,l in
                  zip(sweeps.numpy(),encoder.numpy(),lengths)]
        self.bound = np.array([a for a,b in params])
        self.map = np.stack([b for a,b in params])
        self.side = np.zeros_like(self.bound)
        self.p = np.zeros((len(params),3))
        self.v = self.p.copy()

    def update(self, packet, released):
        z = contrast(packet.numpy())
        u = z[:,3]
        self.side = np.where(abs(u)>self.bound, u>0, self.side)
        f = force_basis(z[:,:3])
        x = np.concatenate([self.p,self.v,f,self.side[:,None]*f],1)
        self.v = np.einsum('bi,bij->bj',x,self.map)*released[:,None]
        self.p += self.v
        return self.p
