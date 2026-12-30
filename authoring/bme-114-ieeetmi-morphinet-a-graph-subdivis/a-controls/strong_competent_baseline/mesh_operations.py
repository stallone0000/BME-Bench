import numpy as np
from model.networks import poly, smooth, feasible


class MeshOperations:
    def refine(self, xyz, faces, labels, lifted, normal, distance, weight, slab):
        # Joint residual motion and strip registration using robust IRLS.
        n = len(xyz) - 3*len(faces)//8
        H = poly(xyz,4)
        Y = lifted[:,:n].transpose(1,0,2).reshape(n,-1)
        fit = np.linalg.lstsq(H[:n],Y,rcond=None)[0]
        prior = (H@fit).reshape(len(xyz),-1,3).transpose(1,0,2)
        X = poly(xyz,3)
        G = (normal[:,None]*X[:,:,None]).reshape(len(X),-1)
        idx = np.unique(slab,return_inverse=True)[1]
        U = np.eye(idx.max()+1)[idx]
        # Project the strip coefficients onto the equal-slab zero-mean subspace.
        U -= 1.0 / U.shape[1]
        S = (normal[:,None,:2]*U[:,:,None]).reshape(len(X),-1)
        M = np.column_stack([G,S])
        R = np.diag([.04]*12+[.25]*18+[.70]*30+[.48]*S.shape[1])
        delta = distance - (prior*normal).sum(-1)
        offsets = []
        for b,w in zip(delta,weight):
            beta = np.zeros(M.shape[1])
            for tau in [1.2,.75,.5,.45,.45]:
                conf = w*w/(1+((M@beta-b)*w/tau)**2)
                H = M.T*conf
                beta = np.linalg.solve(H@M+R,H@b)
            offsets.append(X@beta[:60].reshape(20,3))
        return feasible(xyz,faces,smooth(prior+smooth(np.stack(offsets),.45),.08))-lifted
