import numpy as np


def compress(panel, cdf):
    # Use staggered probability grids to avoid synchronized uncertainty.
    n,t,k = cdf.shape
    s = 6
    perm = np.array([[0,1,2,3,4,5],[2,5,1,4,0,3],[4,1,3,0,5,2]])
    level = (perm.T+.5)/s
    first = 1+(cdf[:,None,:,:]<level[None,:,None,:]).sum(2)
    # Adjust the common weights to recover short episodes of uncertainty
    # that the finite grid rounds away. Fit both the cumulative and point
    # masses, with ridge shrinkage towards the original uniform weights.
    visits = np.arange(1,t+1)
    paths = (visits[None,None,:,None] >= first[:,:,None,:]).astype(float)
    error = paths - cdf[:,None,:,:]
    a = error.reshape(n,s,-1)
    b = np.diff(error,axis=2,prepend=0,append=0).reshape(n,s,-1)
    gram = a@a.transpose(0,2,1) + .65*(b@b.transpose(0,2,1))
    gram += .035*np.eye(s)
    mass = np.linalg.solve(gram,np.ones((n,s,1)))[:,:,0]
    mass = np.maximum(mass,0)
    return first, mass/mass.sum(axis=1,keepdims=True)
