"""Standalone multi-output radial kernel regression for section reconstruction."""
import numpy as np
from scipy.spatial.distance import cdist
def reconstruct(data):
    x = data['x']
    a = data['anchor']
    m = len(a)
    D = cdist(x,x[:m],'sqeuclidean')
    K = np.exp(-D/np.median(D))
    return K[m:] @ np.linalg.solve(K[:m]+.04*np.eye(m),a-a.mean(0)) + a.mean(0)
