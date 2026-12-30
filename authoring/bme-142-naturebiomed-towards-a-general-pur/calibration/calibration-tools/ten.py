"""Joint inference of the two mode trajectories with readout reliability."""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.linalg import cho_solve, cho_factor



def precision(p):
    # Build one covariance per calibrated mode and interleave in frame order.
    f = p['design']
    k,t,_ = f.shape
    lag = p['tr']*(np.arange(t)[:,None]-np.arange(t))
    sq = np.square(lag/p['tau'][:,None,None])
    c = np.exp(-.5*sq) + 1.e-4*np.eye(t)
    c *= p['amp'][:,None,None]**2
    c += f @ f.transpose(0,2,1)
    out = np.eye(t*k+3*len(p["coil"])*len(p["drift"]))
    for j,matrix in enumerate(c):
        out[j:t*k:k,j:t*k:k] = cho_solve(cho_factor(matrix),np.eye(t))
    return out


def system(y,p):
    # A row needs only two adjacent frames even with through-plane motion.
    e,i,j,z,b = np.where(np.isfinite(y))
    n = len(b)
    loc = np.stack([i,j,z])+p['delta'][b].T
    mix = np.stack([map_coordinates(m,loc,order=1,mode='nearest')
                    for m in p['maps']],axis=1)
    t = y.shape[-1]
    k = mix.shape[1]
    mix[:,:int(p['split'])] *= p['te'][e,None]/30
    mix /= p['sd'][e,None]
    lag = p['timing'][z,None]
    val = np.hstack([mix*(1-lag),mix*lag])
    coil = p['coil'][:,i,j,z].T
    drift = (coil[:,:,None]*p['drift'][:,b].T[:,None,:]).reshape(n,-1)
    val = np.hstack([val,drift/p['sd'][e,None]])
    # Packed local least squares. Each (echo,frame) touches one receiver
    # block, one anatomical frame, and possibly the next one.
    group = e*t+b
    count = np.bincount(group,minlength=3*t)
    order = np.argsort(group,kind='stable')
    slot = np.arange(n)-np.repeat(count.cumsum()-count,count)
    g = group[order]
    X = np.zeros((3*t,count.max(),val.shape[1]))
    X[g,slot] = val[order]
    Y = np.zeros(X.shape[:2])
    Y[g,slot] = (y[e,i,j,z,b]/p['sd'][e])[order]
    u = np.arange(3*t)[:,None]
    l = drift.shape[1]
    index = np.hstack([np.minimum(u%t,t-2)*k+np.arange(2*k),
                       t*k+(u//t)*l+np.arange(l)])
    # At the last sample both interpolation weights belong to frame T-1.
    X[t-1::t,:,k:2*k] += X[t-1::t,:,:k]
    X[t-1::t,:,:k] = 0
    return X,Y,count,index


def estimate(A,y,size,index,Q):
    valid = np.arange(A.shape[1])[None,:]<size[:,None]
    wt = valid.astype(float)
    # Scatter each dense normal block back onto the temporal band.
    loc = (index[:,:,None]*len(Q)+index[:,None,:]).ravel()
    for step in range(10):
        weighted = (A*wt[:,:,None]).transpose(0,2,1)
        h = Q.copy()
        np.add.at(h.ravel(),loc,(weighted@A).ravel())
        rhs = np.bincount(index.ravel(),(weighted@y[:,:,None]).ravel(),minlength=len(Q))
        x = cho_solve(cho_factor(h,overwrite_a=True),rhs)
        r = np.abs(y-(A@x[index][:,:,None])[:,:,0])
        if step < 2:
            wt = valid/np.maximum(1,r/1.7)
            continue
        # A compact readout with many discordant voxels is unreliable as a
        # whole. Revisit assignments after the pointwise spikes die down.
        bad = np.minimum(r**2,16).sum(axis=1)
        rate = (bad+10)/(size+10)
        confidence = 1/(1+(rate[:,None]/(4.2 if step==2 else 3.0))**9)
        # Inlier posterior for a broad spike component in noise units.
        point = 1/(1+.0015*np.exp(.498*np.minimum(r,10)**2))
        wt = valid*confidence*point
    return x


def recover(y,p):
    if not np.isfinite(y).any():
        return np.zeros((2,*y.shape[1:]))
    maps = p["maps"]
    m = int(p['split'])
    x = estimate(*system(y,p),precision(p))[:len(maps)*y.shape[-1]].reshape(-1,len(maps)).T
    return np.stack([np.einsum('abcd,at->bcdt',maps[s],x[s])
                     for s in (slice(None,m),slice(m,None))])
