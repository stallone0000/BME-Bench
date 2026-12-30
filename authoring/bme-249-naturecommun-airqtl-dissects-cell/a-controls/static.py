def prepare(y,dosage,counts,quality):
    import numpy as np
    h = len(counts)
    start = np.r_[0,counts.cumsum()[:-1]]
    z = np.add.reduceat(y.astype(float),start,axis=1)/counts
    c = np.zeros((h,20))
    c[:,0] = np.add.reduceat(quality,start)/counts
    return z,c,.22*np.eye(h)
