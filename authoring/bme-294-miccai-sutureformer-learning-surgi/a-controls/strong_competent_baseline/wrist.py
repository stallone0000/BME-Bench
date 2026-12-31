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
    # Smooth thrust for an estimate of contact, then use a nonlinear
    # autoregression on velocity and deflection with robust IRLS.
    z = contrast(samples).astype(float)
    pressure = z[:,:,3]
    filtered = np.zeros_like(pressure)
    for t in range(pressure.shape[1]):
        filtered[:,t] = pressure[:,t] + .53*filtered[:,t-1]
    side = np.tanh(3*filtered).reshape(-1,1)
    force = force_basis(z[:,:,:3]).reshape(-1,9)
    y = response.astype(float)
    p = np.zeros_like(y)
    p[:,1:] = y[:,:-1]
    v = y-p
    lag = np.zeros_like(y)
    lag[:,1:] = v[:,:-1]
    memory = np.concatenate([p,lag],2).reshape(-1,6)
    x = np.concatenate([memory,force,force*side],1)
    weights = 1.
    for _ in range(5):
        xt = x.T*weights
        coef = np.linalg.solve(xt@x+.1*np.eye(x.shape[1]),xt@v.reshape(-1,3))
        weights = 1/(1+np.sum((x@coef-v.reshape(-1,3))**2,axis=1)/1.2)
    return coef


class Wrist:
    def __init__(self, sweeps, encoder, lengths):
        params = [identify(x[:,:l],y[:,:l]) for x,y,l in
                  zip(sweeps.numpy(),encoder.numpy(),lengths)]
        self.map = np.stack(params)
        self.filtered = np.zeros(len(params))
        self.p = np.zeros((len(params),3))
        self.v = self.p.copy()

    def update(self, packet, released):
        z = contrast(packet.numpy())
        u = z[:,3]
        self.filtered = (u + .53*self.filtered)*released
        self.side = np.tanh(3*self.filtered)
        f = force_basis(z[:,:3])
        x = np.concatenate([self.p,self.v,f,self.side[:,None]*f],1)
        self.v = np.einsum('bi,bij->bj',x,self.map)*released[:,None]
        self.p += self.v
        return self.p
