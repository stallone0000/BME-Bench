"""Fit coupled material corrections and in-plane nuisance translations."""
import numpy as np
from scipy.linalg import solve
from model.networks import temporal, features


class MeshOperations:
    def refine(self, xyz, faces, labels, lifted, normal, distance, weight, slab):
        # Smooth prior on residuals with extra freedom for affine calibration.
        F = features(xyz, 35, 19.)
        F[:,:4] *= 3
        F[:,4:10] *= .24
        phi = (F[:,:,None]*normal[:,None,:]).reshape(len(xyz),-1)
        strip = np.eye(len(np.unique(slab)))[np.unique(slab,return_inverse=True)[1]]
        nuisance = (strip[:,:,None]*normal[:,None,:2]).reshape(len(xyz),-1)
        design = np.column_stack([phi,nuisance])
        penalty = np.diag(np.r_[np.full(phi.shape[1], 4.0),np.full(nuisance.shape[1],.4)])
        residual = distance - (lifted*normal).sum(-1)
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
        return temporal(lifted+np.array(out),1.0)-lifted
