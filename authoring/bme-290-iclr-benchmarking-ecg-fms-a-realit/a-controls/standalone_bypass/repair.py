import numpy as np
from scipy.signal import butter, sosfiltfilt

def estimate(leads,field,triggers):
    y=leads.copy()
    for col in y.T:
        i=np.isfinite(col)
        if i.any():
            col[:]=np.interp(np.arange(len(y)),np.where(i)[0],col[i])
    x=np.nan_to_num(y)@np.linalg.pinv(field.T)
    d=sosfiltfilt(butter(3,.65,fs=100,output="sos"),x,axis=0)
    return d,x-d
