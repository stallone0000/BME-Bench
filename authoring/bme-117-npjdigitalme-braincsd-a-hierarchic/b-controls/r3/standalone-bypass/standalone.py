import numpy as np
def reconstruct(signal,scan):
    b=scan['basis']
    y=b@np.linalg.lstsq(b,signal,rcond=None)[0]
    r=np.stack([np.corrcoef(x.T) for x in [y,*np.split(y,5)]])
    return y,r,r,r
