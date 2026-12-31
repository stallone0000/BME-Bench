"""Standalone analytic-band estimator, outside the integration path."""
import numpy as np
from scipy.signal import hilbert
def estimate(x):
    t=np.arange(512)-256
    a=x[:,0]-.5*x[:,2]
    h=abs(hilbert(a))
    w=np.maximum(h-np.median(h,axis=1,keepdims=True),0)*np.exp(-.5*(t/44)**2)
    pos=w.sum(1)>300
    return np.column_stack((pos,np.full(len(x),.5),np.full(len(x),198),
        np.full(len(x),314),a*np.minimum(w/10,1)))
