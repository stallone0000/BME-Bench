import numpy as np
from scans import mix


def scores(data,truth,output):
    x,d,b,clean=truth
    z,s,c=output
    def rms(t):
        return np.sqrt(np.mean(t*t))
    e=z-x
    roi=e[:,data['mask']]
    dx=np.diff(e,axis=2)
    dy=np.diff(e,axis=1)
    p=np.stack([m@f.ravel() for m,f in zip(data['rays'],z)]).reshape(clean.shape)
    pred=mix(p,s)+c
    return np.array([rms(roi),np.hypot(rms(dx),rms(dy))/np.sqrt(2),
                     rms(roi[1]-roi[0]),rms(s-d),rms(c-b),rms(pred-clean)])
