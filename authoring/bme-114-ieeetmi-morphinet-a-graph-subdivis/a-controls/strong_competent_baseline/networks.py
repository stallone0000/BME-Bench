"""Robust quartic spatial motion with extrapolated circular branch selection."""
from itertools import combinations_with_replacement
import numpy as np
from model.geometry import LocalMeshWarper


def poly(x, degree):
    p = x/40.
    columns = [np.ones(len(p))]
    for d in range(1,degree+1):
        columns.extend(np.prod(p[:,c],axis=1) for c in combinations_with_replacement(range(3),d))
    return np.array(columns).T.copy()


def smooth(field, strength):
    d = np.diff(np.eye(len(field)+1),3,axis=0)[:,1:]
    B = np.eye(len(field))+strength*d.T@d
    return np.linalg.solve(B,field.reshape(len(field),-1)).reshape(field.shape)


class CineWarper(LocalMeshWarper):
    def forward(self, xyz, faces, labels, phase, quality, basis, period):
        X = poly(xyz,4)
        history = [np.zeros_like(phase[0])]
        ridge = np.diag([.001]*4+[.01]*6+[.08]*10+[.20]*15)
        for z,w in zip(phase,quality):
            y = history[-1].copy()
            if len(history)>1:
                y += .9*(history[-1]-history[-2])
            for scale in [1.8,1.3,1.,.85,.85]:
                target = (z + np.rint(y/period-z))*period
                conf = w**2 * np.minimum(1.,scale/(1e-9+abs(target-y)))
                for j in range(3):
                    WX = X.T*conf[:,j]
                    y[:,j] = X@np.linalg.solve(WX@X+ridge,WX@target[:,j])
            history.append(y)
        return feasible(xyz,faces,smooth(np.stack(history[1:])@basis,.23))


def feasible(x, f, u):
    a,b,c = (x[i] for i in f.T)
    area = np.cross(b-a,c-a)
    square = (area*area).sum(-1)
    for p in u:
        while True:
            a,b,c = ((x+p)[i] for i in f.T)
            new = np.cross(b-a,c-a)
            if ((new*area).sum(-1) >= .301*square).all() and ((new*new).sum(-1) <= 1.34**2*square).all() and np.linalg.norm(p,axis=1).max() < 23.5:
                break
            p *= .98
    return u
