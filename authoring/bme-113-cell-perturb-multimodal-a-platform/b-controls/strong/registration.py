import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

def peaks(f):
    g=gaussian_filter(f, .6)
    y,x=np.indices((7,7))-3
    result=[]
    for i,j in np.argwhere((g==maximum_filter(g,7))&(g>120)):
        a=f[i-3:i+4,j-3:j+4].astype(float)
        if a.shape!=(7,7):continue
        def err(b):
            h,k,s,m,d=b
            return (d+m*np.exp(-((y-h)**2+(x-k)**2)/(2*s*s))-a).ravel()
        fit=least_squares(err,[0,0,1.2,a.max(),26],loss='soft_l1',f_scale=20,max_nfev=16)
        if abs(fit.x[:2]).max()<.95 and np.median(abs(fit.fun))<16:
            result.append(fit.x[:2]+[i,j])
    return np.array(result)

def imagestack_compute_registration(fiducials,coarse):
    ans=np.zeros((7,2,3))
    pts=peaks(fiducials[0])
    design=np.column_stack([np.ones(len(pts)),2*pts/(np.array(fiducials.shape[1:])-1)-1])
    for r in range(1,7):
        t=peaks(fiducials[r])-coarse[r]
        kd=cKDTree(t)
        for radius in [3,2,1,.5,.25,.18,.15]:
            d,idx=kd.query(pts+design@ans[r].T)
            good=d<radius
            if good.sum()>=5:
                ans[r]=np.linalg.lstsq(design[good],(t[idx]-pts)[good],rcond=None)[0].T
    return ans
