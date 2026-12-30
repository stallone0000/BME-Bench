def infer(gram,cross,energy,df):
    import numpy as np
    m,q = cross.shape
    x = np.linalg.solve(gram+32*np.eye(q),cross[...,None])
    return x.reshape(m,2,-1).clip(-1,1)
