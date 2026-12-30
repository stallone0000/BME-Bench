import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

def centers(frame):
    ij = np.argwhere((frame==maximum_filter(frame,5))&(frame>np.percentile(frame,94)))
    ij = ij[((ij>=3)&(ij<np.array(frame.shape)-3)).all(1)]
    offsets = np.mgrid[-3:4,-3:4].reshape(2,-1).T
    a = frame[tuple((ij[:,None]+offsets).transpose(2,0,1))].astype(float)
    a = np.maximum(0,a-np.percentile(a,10,axis=1)[:,None])
    p = np.zeros_like(ij,dtype=float)
    for _ in range(7):
        w = a*np.exp(-.5*np.sum((offsets-p[:,None])**2,2)/1.32)
        p = w@offsets/w.sum(1)[:,None]
    return ij+p

def imagestack_compute_registration(fiducials,coarse):
    ref = centers(fiducials[0])
    design = np.column_stack((np.ones(len(ref)),2*ref/(np.array(fiducials.shape[1:])-1)-1))
    out = np.zeros((7,2,3))
    for i in range(1,7):
        target = centers(fiducials[i])
        tree = cKDTree(target)
        shifts = np.mgrid[-7:8,-7:8].reshape(2,-1).T
        quality = np.minimum(tree.query(ref+shifts[:,None])[0],2.6).mean(1)
        beta = np.zeros((3,2))
        beta[0] = shifts[quality.argmin()]
        for tol in (2.7,1.6,.65,.25,.13,.09):
            dist,index = tree.query(ref+design@beta)
            use = dist<tol
            if use.sum()>=6:
                beta = np.linalg.lstsq(design[use],(target[index]-ref)[use],rcond=None)[0]
        out[i] = beta.T
        out[i,:,0] -= coarse[i]
    return out
