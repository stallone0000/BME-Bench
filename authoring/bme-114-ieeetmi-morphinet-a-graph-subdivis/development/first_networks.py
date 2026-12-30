"""Robust vector field inference in acquisition coordinates."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import solve
from model.geometry import LocalMeshWarper


def features(x, count, radius):
    # Coverage in physical rather than mesh-index distance.
    picked = []
    distance = np.full(len(x), np.inf)
    i = np.argmax((x*x).sum(1))
    for _ in range(count):
        picked.append(i)
        distance = np.minimum(distance, ((x-x[i])**2).sum(1))
        i = np.argmax(distance)
    rbf = np.exp(-cdist(x,x[picked],'sqeuclidean')/(2*radius**2))
    z = x/40
    a,b = np.triu_indices(3)
    return np.column_stack([np.ones(len(x))*10,z*10,z[:,a]*z[:,b]*4,rbf])


def temporal(u, strength):
    # ED is a fixed boundary, the other endpoint is free.
    n = len(u)
    d = np.diff(np.eye(n+1), n=3, axis=0)[:,1:]
    filt = np.linalg.inv(np.eye(n)+strength*d.T@d)
    return (filt @ u.reshape(n,-1)).reshape(u.shape)


class CineWarper(LocalMeshWarper):
    def forward(self, xyz, faces, labels, phase, quality, basis, period):
        F = features(xyz, 105, 18.)
        ridge = np.eye(F.shape[1])*1.1
        state = [np.zeros_like(phase[0])]
        for frame, (z,mag) in enumerate(zip(phase,quality)):
            pred = state[-1].copy()
            if frame:
                pred += .85*(state[-1] - state[-2])
            for _ in range(4):
                for j,p in enumerate(period):
                    dif = p*(z[:,j]-pred[:,j]/p - np.rint(z[:,j]-pred[:,j]/p))
                    w = mag[:,j]**2/(1+(dif/1.05)**2)
                    B = F.T*w
                    coef = solve(B@F+ridge,B@(dif+pred[:,j]),assume_a='pos')
                    pred[:,j] = F@coef
            state.append(pred)
        u = np.stack(state[1:])
        return temporal(u,.38) @ basis
