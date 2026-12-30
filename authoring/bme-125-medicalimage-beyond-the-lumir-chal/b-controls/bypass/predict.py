import numpy as np
from scipy.ndimage import center_of_mass
def predict(fixed,moving):
    return np.broadcast_to((np.array(center_of_mass(moving))-center_of_mass(fixed))[:,None,None,None],(3,*fixed.shape))
