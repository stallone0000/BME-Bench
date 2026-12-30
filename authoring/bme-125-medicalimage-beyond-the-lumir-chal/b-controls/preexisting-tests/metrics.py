import numpy as np
from scipy.ndimage import minimum_filter, maximum_filter, map_coordinates
from digital import calc_jac_dets, calc_measurements

NAMES = ('landmark','surface','overlap','volume','cycle','bending')
POOL = np.array([1.40,2.61,.125,.500,.0225,.860])
EACH = np.array([1.74,3.24,.150,.596,.0277,.930])

def central(u):
    return np.linalg.det(np.stack([[np.gradient(c,axis=j) for j in range(3)]
                                   for c in u]).transpose(2,3,4,0,1)+np.eye(3))

def bending(field, spacing, mid):
    # Each pure axial second difference has a different native support.
    terms = []
    for k in range(3):
        crop = tuple(slice(None) if j == k else slice(1,-1) for j in range(3))
        diff = np.diff(field, n=2, axis=k+1)[(slice(None),)+crop]
        terms.append(diff[:,mid] / spacing[k]**2)
    return np.sqrt(np.mean(np.square(terms)))


def score(data, truth, flows):
    f,m,s = data
    lf,lm,a,b = truth
    grid = np.indices(f.shape,dtype=float)
    sp = np.array(s)[:,None,None,None]
    rng = np.random.default_rng(1837)
    result = []
    safe = True
    for fixed,moving,ref,opp,disp,rev in [(lf,lm,a,b,*flows),(lm,lf,b,a,*flows[::-1])]:
        mask = fixed>0
        edge = mask & (minimum_filter(fixed,3)!=maximum_filter(fixed,3))
        idx = np.concatenate([rng.choice(np.flatnonzero(fixed==k),32,replace=False)
                              for k in range(1,17)])
        error = np.linalg.norm((disp-ref)*sp,axis=0)
        p = grid+disp
        warped = map_coordinates(moving,p,order=0,mode='constant')
        target = map_coordinates(moving,grid+ref,order=0,mode="constant")
        dice = []
        for k in range(1,17):
            left, right = target==k, warped==k
            dice.append(2*np.sum(left & right)/(left.sum()+right.sum()))
        det = calc_jac_dets(p)
        center = det['0x0y0z']
        _,flips,folded,_ = calc_measurements(det,1.)
        safe &= flips==0 and folded==0 and center.min()>0
        mid = mask[1:-1,1:-1,1:-1]
        log_ref = np.log(central(ref)[1:-1,1:-1,1:-1][mid])
        delta = np.log(center[mid].clip(1e-30))-log_ref
        cycle = disp+np.stack([map_coordinates(c,p,order=1,mode='nearest') for c in rev])
        cycle -= ref + np.stack([map_coordinates(c,grid+ref,order=1,mode="nearest") for c in opp])
        bend = bending((disp-ref)*sp,s,mid) / bending(ref*sp,s,mid)
        result.append([error.ravel()[idx].mean(),np.percentile(error[edge],95),
                       1-np.mean(dice),np.linalg.norm(delta)/np.linalg.norm(log_ref),
                       np.abs(cycle*sp)[:,mask].mean(),bend])
    return np.mean(result,axis=0),bool(safe)
