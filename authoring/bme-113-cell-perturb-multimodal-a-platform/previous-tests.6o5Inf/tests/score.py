import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def evaluate(flow, exported, truth):
    a,q,types,amp,cells = truth
    pos,ids,power,counts = exported
    h,w = flow.shape[2:]
    y,x = np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    expected = a[:,:,0,None,None]+a[:,:,1,None,None]*y+a[:,:,2,None,None]*x
    warp = np.sqrt(np.mean(np.sum((expected[1:]-flow[1:])**2, axis=1)))
    ref = np.zeros_like(counts)
    np.add.at(ref,(cells-1,types),1)
    cell = abs(counts-ref).sum()/len(q)
    left,right = [],[]
    for b in np.intersect1d(ids,types):
        ix,iy = np.where(ids==b)[0],np.where(types==b)[0]
        ds = cdist(pos[ix]*[2,1,1],q[iy]*[2,1,1],'sqeuclidean')
        row,col = linear_sum_assignment(np.where(ds<=1.25**2,ds,1e6))
        ok = ds[row,col]<=1.25**2
        left.extend(ix[row[ok]])
        right.extend(iy[col[ok]])
    k = len(left)
    if not k:
        raise ValueError("no matches")
    loc = np.sqrt(np.mean(np.sum(((pos[left]-q[right])*[2,1,1])**2,axis=1)))
    flux = np.sqrt(np.mean(np.log(power[left]/amp[right])**2))
    return np.array([warp,1-k/len(q),1-k/len(pos),loc,flux,cell])
