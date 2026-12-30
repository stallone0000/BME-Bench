import numpy as np
def imagestack_compute_registration(fiducials,coarse):
    a = np.zeros((7,2,3))
    a[:,:,0] = np.clip(coarse,-7,7)-coarse
    return a
