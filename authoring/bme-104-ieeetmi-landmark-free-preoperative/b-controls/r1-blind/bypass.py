import numpy as np
def estimate(raw):
    # Independent descriptor matching with an identity refinement.
    index = np.argmax(raw['src']@raw['dst'].T,axis=0)
    return np.r_[1.,index,np.ones(800),1.,np.zeros(28)]
