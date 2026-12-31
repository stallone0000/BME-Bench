"""Robust multiscale pair tracking with regularized velocity and drift estimates."""
import numpy as np
from scipy.ndimage import gaussian_filter


def robust(data,w,lam):
    # independent robust cubic smoothers along each wall
    n = w.shape[1]
    D = np.diff(np.eye(n),n=2,axis=0)
    weights = w
    for _ in range(4):
        M = lam*(D.T@D)+np.eye(n)*(weights[:,None,:]+1e-6)
        fit = np.linalg.solve(M,weights[...,None]*data)
        r = np.linalg.norm(fit-data,axis=2)
        weights = w / (1+(r/.48)**2)
    return fit


class Tracker:
    def joint_refine(self,iteration,pos_guess,q_frame,sources,corrs_pyr):
        def combine(k):
            num,den = 0,0
            for level in ([1] if iteration==0 else [0,1]):
                f = corrs_pyr[level][k]
                w = (1/(1+(f[...,2]/(.095 if level else .12))**3))*(.65 if level else 1)
                num += w[...,None]*f[...,:2]*2**level
                den += w
            return num/den[...,None],den

        adj,w = combine(1)
        velocity = robust((np.diff(pos_guess,axis=0)+adj[1:]),w[1:],1.8)
        velocity = gaussian_filter(velocity,(.55,0,0),mode='nearest')
        d = np.cumsum(np.concatenate([np.zeros_like(pos_guess[:1]),velocity]),axis=0)
        d -= d[q_frame].copy()
        if iteration:
            # Direct anchor and intermediate-lag corrections to integrated motion.
            prev = pos_guess-pos_guess[q_frame]
            r = d-prev
            num,den = 0,0
            for k in (0,2):
                shift,w = combine(k)
                err = shift-(r-r[sources[k]])
                weight = w/(1+np.sum(err*err,axis=2)/1.2**2)
                num += err*weight[...,None]
                den += weight
            corr = robust(num/(den+.12)[...,None],den+.12,2.)
            d += .85*gaussian_filter(corr,(.7,0,0))
            d -= d[q_frame].copy()
        return d+pos_guess[q_frame]-pos_guess
