import numpy as np


def estimate(response, data, sigma, active, faults, groups):
    gram = response @ response.T
    z = response.T @ np.linalg.solve(gram + np.eye(len(gram))*np.trace(gram)*.04/len(gram), data)
    x = z[:3*groups].reshape(groups,3,-1)
    u,s,v = np.linalg.svd(x,full_matrices=False)
    x = u[:,:,:1] * s[:,:1,None] * v[:,:1]
    x[s[:,0].argsort()[:-active]] = 0.
    return x.reshape(groups*3,-1), z[3*groups:]
