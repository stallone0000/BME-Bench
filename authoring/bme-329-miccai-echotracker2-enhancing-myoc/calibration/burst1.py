import numpy as np
from scipy import sparse as sp
from scipy.linalg import solveh_banded


def diff(size, order):
    return sp.csr_matrix(np.diff(np.eye(size),n=order,axis=0))


def fit(pos,q,obs,iteration):
    t,n,_ = pos.shape
    b = (pos-pos[q]).reshape(-1,2)
    ids = np.arange(t)
    D = sp.kron(diff(t,2),sp.eye(n),format='csr')
    S = sp.kron(sp.eye(t),diff(n,2),format='csr')
    G = sp.kron(sp.eye(t),diff(n,1),format='csr')
    anchor = sp.kron(sp.eye(t,format='csr')[q],sp.eye(n))
    reg = (1.1 if iteration else 2.)*(D.T@D)+6.*(S.T@S)+.008*(G.T@G)+1e5*(anchor.T@anchor)
    rows,targets,conf = [],[],[]
    for source,resid,w in obs:
        A = sp.kron(sp.csr_matrix(np.eye(t)-np.eye(t)[source]),sp.eye(n),format='csr')
        rows.append(A)
        targets.append(A@b+resid.reshape(-1,2))
        conf.append(w.ravel())
    H = sp.vstack(rows,format='csr')
    y = np.vstack(targets)
    base = np.concatenate(conf)
    est = b
    for s in range(4):
        d = np.linalg.norm(H@est-y,axis=1)
        scale = [2.3,1.35,.85,.56][s] if iteration==0 else [.82,.56,.38,.29][s]
        w = base/(1+(d/scale)**2)
        P = H.T@sp.diags(w)
        M = (reg+P@H).tocoo()
        perm = np.arange(n*t).reshape(t,n).T.ravel()
        inv = perm.argsort()
        r,c = inv[M.row],inv[M.col]
        lower = r >= c
        band = np.zeros((2*t+1,n*t))
        band[(r-c)[lower],c[lower]] = M.data[lower]
        est = solveh_banded(band,(P@y)[perm],lower=True,overwrite_ab=True)[inv]
    out = est.reshape(t,n,2)
    out[q] = 0
    return out+pos[q]


class Tracker:
    def joint_refine(self,iteration,pos_guess,q_frame,sources,corrs_pyr):
        obs = []
        for level,stack in enumerate(corrs_pyr):
            for k,c in enumerate(stack):
                if iteration==0 and k!=1:
                    continue
                if iteration==0 and level==0:
                    continue
                shift,err = c[...,:2], c[...,2]
                trust = (1/(1+(err/(.095 if level else .125))**5))
                trust *= [.23,2.,1.3][k] * (.62 if level else 1)
                obs.append((sources[k],shift*(2**level),trust))
        return fit(pos_guess,q_frame,obs,iteration)-pos_guess
