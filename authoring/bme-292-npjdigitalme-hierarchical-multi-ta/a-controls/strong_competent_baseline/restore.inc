    def restore(self, stride, walk):
        return recover(stride, walk)


from scipy.ndimage import gaussian_filter1d as smooth1
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded


def smooth(x, width):
    return smooth1(x, width, axis=0, mode='nearest')


def features(x):
    a = x.reshape(len(x),4,3,3).copy()
    a[:,:,0] -= a[:,:,1]
    return a


def clock(ref, obs):
    # Robust joint cost volume over cyclic stride position.
    cost = np.zeros((len(obs),100))
    for k in range(4):
        for j in [1,2]:
            u = np.linalg.norm(ref[:,k,j],axis=1)
            v = np.linalg.norm(obs[:,k,j],axis=1)
            d = (v[:,None]-u)/(.48*u.mean()+.17*u)
            cost += np.nan_to_num(d*d/(1+d*d))
    # Circular min-sum path and traceback in unwrapped coordinates.
    back = np.zeros(cost.shape,np.int8)
    h = cost[0]
    ix = np.arange(100)
    for i in range(1,len(cost)):
        mid = h[ix-1]
        low = h+.32
        hi = h[ix-2]+.32
        back[i] = (mid>low)|(mid>hi)
        back[i] *= np.where(low<hi,-1,1).astype('b')
        h = cost[i]+np.minimum(mid,np.minimum(low,hi))
    p = np.zeros(len(cost))
    p[-1] = h.argmin()
    for i in range(len(cost)-1,0,-1):
        p[i-1] = p[i]-1-back[i,int(p[i])%100]
    return smooth(p-np.arange(len(p)),3)+np.arange(len(p))


def align(ref,obs,path,k):
    unit = np.array([3.,3.,1.3] if k>=2 else [1.05,1.05,.32])
    valid = np.isfinite(obs).all(2)
    z = np.nan_to_num(obs)
    curve = CubicSpline(np.arange(101),np.concatenate([ref,ref[:1]]),bc_type='periodic')
    t = np.arange(len(path))
    velocity = np.clip(np.gradient(smooth(path-t,8))+1,.53,1.46)
    scales = np.column_stack([np.ones(len(t)), velocity**1.6, velocity])
    phase = path.copy()
    wt = valid.astype(float)
    for it in range(5):
        x = curve(phase)*scales[:,:,None]
        # Fit a kernel-local proper rotation with energy-balanced triad contributions.
        balance = wt/(np.sum(x*x,axis=2)+(unit*.7)**2)
        covariance = smooth(x.transpose(0,2,1)@(z*balance[:,:,None]),27)
        U,_,V = np.linalg.svd(covariance+.002*np.eye(3))
        U[:,:,-1] *= np.linalg.det(U@V)[:,None]
        y = z@(U@V).transpose(0,2,1)
        # Multi-resolution soft local lag search with a global phase prior.
        grid = np.linspace(-3.6,3.6,19) if it<2 else np.linspace(-1.4,1.4,15)
        offsets = phase[:,None]+grid
        candidates = curve(offsets)*scales[:,None,:,None]
        d2 = np.sum(((candidates-y[:,None])/unit[None,None,:,None])**2,3)
        dist = (valid[:,None,:]*np.log1p(d2/.23)).sum(2)
        obj = smooth(dist,5 if it<2 else 3.5)+.033*(offsets-path[:,None])**2
        best = offsets[t,obj.argmin(1)]
        phase += smooth(best-phase,3)
        b = curve(phase)
        # Robust gain estimate with cadence-based shrinkage.
        power = np.sum(b*b,2)*wt
        xy = np.sum(b*y,2)*wt
        prior = np.stack([velocity**1.6,velocity],1)
        penalty = .12*unit[1:]**2
        scales[:,1:] = np.clip((smooth(xy[:,1:],13)+penalty*prior)/
                               (smooth(power[:,1:],13)+penalty),.28,2.45)
        x = b*scales[:,:,None]
        err = (y-x)/unit[None,:,None]
        wt = valid/(1+np.sum(err**2,2)/(.95 if it==0 else .43))
    # Shrink the supported high-frequency residual, project gravity exactly.
    x += .78*smooth(wt[:,:,None]*(y-x),1.4)/(.18+smooth(wt[:,:,None],1.4))
    x[:,0] *= 9.81/np.linalg.norm(x[:,0],axis=1,keepdims=True)
    x[:,0] += x[:,1]
    return x.reshape(len(path),9)


def recover(stride,walk):
    ref,obs = features(stride),features(walk)
    phase = clock(ref,obs)
    return np.hstack([align(ref[:,k],obs[:,k],phase,k) for k in range(4)])
