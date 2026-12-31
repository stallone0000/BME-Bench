import numpy as np
from scans import encode
def measures(result,args,truth):
    x, motion = result
    data,s,shot,sigma = args
    ref,fluid,p,k = truth
    norm = lambda a: np.linalg.norm(a.ravel().astype('complex128'))
    a,b = abs(x), abs(ref)
    diff = a-b
    # fine structure, projection artifacts, consistency
    projection = np.maximum(a.max(2)-b.max(2),0)
    h,w = shot.shape
    ky,kz = np.mgrid[:h,:w]
    dy,dz,ph = motion[shot].transpose(2,0,1)
    ramp = np.exp(1j*(ph-2*np.pi*(dy*(ky-h//2)/h+dz*(kz-w//2)/w)))
    err = encode(x,s)*ramp-data
    bright = b>=.32
    return np.array([norm(x-ref)/norm(ref),
                     norm(np.diff(a,axis=0)-np.diff(b,axis=0))/norm(np.diff(b,axis=0)),
                     norm(projection)/norm(b.max(2)),
                     norm(np.minimum(diff[bright],0))/norm(b[bright]),
                     norm(err[:,:,shot>=0])/np.sqrt(np.sum(shot>=0)*s.shape[0]*s.shape[1])/sigma])
