"""Fit coupled material corrections and in-plane nuisance translations."""
import numpy as np
from scipy.linalg import solve
from model.networks import temporal, features


class MeshOperations:
    def refine(self, xyz, faces, labels, lifted, normal, distance, weight, slab):
        coarse = int(faces.max()+1-len(faces)*3//8)
        X = features(xyz, 150, 16.)
        Z = X[:coarse]
        Y = lifted[:,:coarse].transpose(1,0,2).reshape(coarse,-1)
        coef = solve(Z.T@Z+.00035*np.eye(Z.shape[1]),Z.T@Y,assume_a="pos")
        prior = (X@coef).reshape(len(X),-1,3).transpose(1,0,2)
        # Smooth prior on residuals with extra freedom for affine calibration.
        F = features(xyz, 68, 17.)
        F[:,:4] *= 3
        F[:,4:10] *= .24
        phi = (F[:,:,None]*normal[:,None,:]).reshape(len(xyz),-1)
        strip = np.eye(len(np.unique(slab)))[np.unique(slab,return_inverse=True)[1]]
        nuisance = (strip[:,:,None]*normal[:,None,:2]).reshape(len(xyz),-1)
        design = np.column_stack([phi,nuisance])
        penalty = np.diag(np.r_[np.full(phi.shape[1], 1.25),np.full(nuisance.shape[1],.4)])
        residual = distance - (prior*normal).sum(-1)
        out = []
        for target, conf in zip(residual, weight):
            keep = conf>0
            A = design[keep]
            b = target[keep]
            err = b
            for scale in (1.5,.75,.52,.48,.48):
                w = conf[keep]**2/(1+(err*conf[keep]/scale)**2)
                lhs = A.T*w
                beta = solve(lhs@A + penalty, lhs@b, assume_a='pos')
                err = b - A@beta
            out.append(F @ beta[:phi.shape[1]].reshape(-1,3))
        # Temporal pooling of calibration corrections across the cine.
        out = temporal(np.array(out), .5)
        return temporal(prior+out,.06)-lifted
