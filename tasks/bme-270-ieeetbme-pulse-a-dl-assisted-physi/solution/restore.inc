    def restore(self, u, span, low, A, reference, points):
        y = A@(u*span+low)
        estimate = register(A,y,reference,points)
        return (estimate-low)/span


def register(A,y,ref,p):
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.distance import cdist
    from scipy.optimize import minimize
    from threadpoolctl import threadpool_limits
    threadpool_limits(limits=1)
    n,t = ref.shape
    U,s,V = np.linalg.svd(A,full_matrices=False)
    # Compress the measurement residual in observable torso modes.
    B = s[:32,None]*V[:32]
    target = U[:,:32].T@y
    clock = np.arange(t,dtype=float)
    mid = (t-1)/2
    grid = clock-mid
    F, G = spatial_modes(p.tobytes())
    D = np.column_stack((np.ones(n),F))
    H = np.column_stack((np.ones(n),G))
    L = D.shape[1]
    C = D[:,:26]
    curved = np.exp(-.5*(grid/(.40*mid))**2)
    state = np.zeros(1+L+H.shape[1]+C.shape[1])
    offsets = np.arange(n)[:,None]*t
    def objective(z,ret=False):
        d = D@z[1:1+L]
        amp = 1+.047*(H@z[1+L:-26])
        loc = ((1+.021*z[0])*grid+mid+d[:,None]+.5*(C@z[-26:])[:,None]*curved).clip(0,t-1.00001)
        i = loc.astype(np.int32)
        w = loc-i
        idx = i+offsets
        f = table[idx]
        deriv = table[idx+1]-f
        f += w*deriv
        x = f*amp[:,None]
        if ret:
            return x
        e = B@x-tgt
        grad = B.T@e
        ga = np.einsum('ij,ij->i',grad,f)
        grad *= deriv
        grad *= amp[:,None]
        out = np.empty_like(z)
        out[0] = .021*(grad.sum(0)@grid)
        out[1:1+L] = D.T@grad.sum(1)
        out[-26:] = .5*C.T@(grad@curved)
        out[1+L:-26] = .047*(H.T@ga)
        cost = np.sum(e*e)+penalty*z@z
        return .5*cost,out+penalty*z
    for blur,penalty,steps in [(3.5,.065,42),(.72,.013,120)]:
        table = gaussian_filter1d(ref,blur,axis=1).ravel()
        tgt = gaussian_filter1d(target,blur,axis=1)
        state = minimize(objective,state,jac=True,method='L-BFGS-B',
                         options={'maxiter':steps,'maxcor':8}).x
    return objective(state,True)


from functools import lru_cache


@lru_cache(maxsize=2)
def spatial_modes(coords):
    from scipy.spatial.distance import cdist
    p = np.frombuffer(coords, dtype=np.float64).reshape(-1,3)
    distances = cdist(p,p)
    # Multiscale covariance factors for timing and voltage fields.
    def basis(width, count):
        values,vectors = np.linalg.eigh(np.exp(-.5*(distances/width)**2))
        return (vectors[:,-count:]*np.sqrt(np.maximum(0,values[-count:])) )[:,::-1].copy()
    F = basis(18,54)
    G = basis(15,64)
    return F,G
