"""Independent demonstration-conditioned harmonic forecast in pixel space."""
import numpy as np

def forecast(xy,bank):
    theta = np.unwrap(np.arctan2(bank[:,:,1],bank[:,:,0])).mean(0)
    A = np.stack([np.ones_like(theta),np.cos(theta),np.sin(theta),np.arange(len(theta))],1)
    X = A[:len(xy)]
    beta = np.linalg.solve(X.T@X+np.diag([0,.003,.003,.18]),X.T@xy)
    return A[len(xy):]@beta
