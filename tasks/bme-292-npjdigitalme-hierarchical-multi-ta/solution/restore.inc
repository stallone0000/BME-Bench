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


def cross_matrix(x):
    a,b,c = np.moveaxis(x,-1,0)
    z = np.zeros_like(a)
    return np.stack((z,-c,b,c,z,-a,-b,a,z),-1).reshape(x.shape+(3,))


def band_fit(J, residual, w, state, center, l0, l1, l2):
    # Time-local Jacobian and quadratic first/second difference priors.
    n,m = state.shape
    A = J.swapaxes(1,2) @ (w[:,:,None]*J)
    b = np.einsum('tij,ti->tj',J,w*residual)
    b -= (state-center)*l0
    band = np.zeros((2*m+1,n,m))
    for j in range(m):
        band[j,:,:m-j] = A.diagonal(-j,axis1=1,axis2=2)
    band[0] += l0
    for order, penalty, coeff in [(1,l1,[-1,1]),(2,l2,[1,-2,1])]:
        diff = np.diff(state,n=order,axis=0)*penalty
        for i,a in enumerate(coeff):
            sl = slice(i,i+n-order)
            b[sl] -= a*diff
            for j in range(i,order+1):
                band[(j-i)*m,sl] += a*coeff[j]*penalty
    return solveh_banded(band.reshape(2*m+1,-1),b.ravel(),lower=True,check_finite=False).reshape(n,m)


def site_fit(ref,data,path,k):
    n = len(data)
    curve = CubicSpline(np.arange(101),np.concatenate([ref,ref[:1]]),bc_type='periodic')
    valid = np.isfinite(data).all(-1)
    obs = np.nan_to_num(data)
    foot = k>=2
    unit = np.array([3.,3.,1.3] if foot else [1.05,1.05,.32])
    state = np.zeros((n,6))
    state[:,0] = path
    rate = np.log(np.clip(np.gradient(smooth(path-np.arange(n),9))+1,.55,1.5))
    state[:,4:] = rate[:,None]*[1.5,1.]
    center = state.copy()
    prior = np.array([.32,4.,4.,4.,9.,10.])
    slope = np.array([3.,14000.,14000.,14000.,820.,1000.])
    bend = np.array([4100.,12000.,12000.,12000.,1800.,1800.])
    # Incremental rotation on SO(3). Each triad has a single contamination weight.
    rot = np.broadcast_to(np.eye(3),(n,3,3)).copy()
    for loop in range(7):
        val = curve(state[:,0])
        gain = np.exp(np.clip(state[:,4:],-1.35,1.))
        val[:,1:] *= gain[:,:,None]
        deriv = curve(state[:,0],1)
        deriv[:,1:] *= gain[:,:,None]
        pred = val @ rot.transpose(0,2,1)
        resid = obs-pred
        sig = unit*np.array([.25,.23,.22] if loop>=3 else [.6,.75,.75])
        sig = sig[None,:]+np.linalg.norm(pred,axis=2)*[0,.043,.04]
        r2 = np.sum(resid**2,axis=2)/sig**2
        w = valid/(sig**2*(1+r2/(9 if loop<3 else 5))**1.5)
        J = np.zeros((n,3,3,6))
        J[:,:,:,0] = deriv@rot.transpose(0,2,1)
        J[:,:,:,1:4] = -cross_matrix(pred)
        J[:,1,:,4] = pred[:,1]
        J[:,2,:,5] = pred[:,2]
        update = band_fit(J.reshape(n,9,6),resid.reshape(n,9),w.repeat(3,axis=1),
                          state,center,prior,slope,bend)
        state += update
        rot = Rotation.from_rotvec(update[:,1:4]).as_matrix() @ rot
        state[:,1:4] = Rotation.from_matrix(rot).as_rotvec()
    # Preserve supported departures without extending impacts across missing packets.
    val = curve(state[:,0])
    val[:,1:] *= np.exp(np.clip(state[:,4:],-1.35,1.))[:,:,None]
    error = obs@rot-val
    confidence = valid/(1+(np.linalg.norm(error,axis=2)/unit/[.73,.92,.87])**4)
    for j in [1,2]:
        wt = confidence[:,j,None]
        val[:,j] += .66*smooth(wt*error[:,j],1.45)/(.24+smooth(wt,1.45))
    val[:,0] *= 9.81/np.linalg.norm(val[:,0],axis=1,keepdims=True)
    val[:,0] += val[:,1]
    return val.reshape(n,9)


def recover(stride,walk):
    ref,obs = features(stride),features(walk)
    p = clock(ref,obs)
    return np.hstack([site_fit(ref[:,k],obs[:,k],p,k) for k in range(4)])
