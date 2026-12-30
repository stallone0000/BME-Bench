import numpy as np
def extract(record):
    return [record[p+'_value']@np.linalg.pinv(record[p+'_basis'])[0] for p in 'er']
def reconstruct(measurements):
    e,r=measurements
    return e,np.interp(np.arange(len(e)),2*np.arange(len(r)),r),np.zeros(5)
