from scipy.optimize import linear_sum_assignment
import numpy as np

def compress(c,contacts,m,b,p,w,f):
    # Consensus atom assignment, pose by maximum marginal.
    idx=linear_sum_assignment(-m.sum(0))[1]
    return np.full(8,p.argmax()),np.tile(idx,(8,1))
