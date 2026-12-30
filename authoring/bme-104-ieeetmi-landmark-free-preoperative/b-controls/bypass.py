import numpy as np
def estimate(raw):
    ids = (raw['dst']@raw['src'].T).argmax(1)
    return np.r_[1,ids,np.ones(len(ids)),1,np.zeros(28)]
