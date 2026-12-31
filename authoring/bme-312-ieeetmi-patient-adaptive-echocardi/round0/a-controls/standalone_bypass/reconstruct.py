import numpy as np
from scipy.interpolate import PchipInterpolator

def reconstruct(y, indices):
    x = np.sort(indices)
    return PchipInterpolator(x,y[:,x],axis=1)(np.clip(np.arange(y.shape[1]),x[0],x[-1])).clip(0,1)
