def edge_features(xyz,edges,moment,fractions):
    import numpy as np
    delta=xyz[edges[:,0]]-xyz[edges[:,1]]
    w=np.sqrt((delta**2).sum(1)[:,None]-.8*np.einsum('ij,ikjl,il->ik',delta,moment[edges],delta))
    return np.mean(w[:,:,None]*fractions[edges],axis=1)/.75
