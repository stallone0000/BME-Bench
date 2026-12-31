
def detector(c):
    # Detached profile segments provide a noisy circular array. Focus the
    # spectrum by correcting the angular phase of each possible source.
    from scipy.optimize import minimize
    z,a = c['plan'].shape
    theta = 2*np.pi*np.arange(a)/a
    dirs = np.stack([np.cos(theta),np.sin(theta)],-1)
    h = np.nan_to_num(c['hu'][0])
    sel = np.r_[0:7,26:33]
    y = h[...,sel].reshape(z,a,2,7)
    y = (y-y.mean(-1,keepdims=True)).reshape(z,a,14)
    f = np.arange(.48,2.04,.065)
    u = np.linspace(-1.,1.,z)
    X = np.exp(-1j*c['offset'][sel,None]*f)
    spec = (y.reshape(-1,14)@X).reshape(z,a,-1)
    spec *= np.exp(-1j*c['plan'][...,None]*f)
    # Axial subarrays retain coherence under tilt.
    groups = np.array_split(np.arange(z),4)
    U = np.array([u[g].mean() for g in groups])
    S = np.stack([spec[g].sum(0) for g in groups])
    S /= np.linalg.norm(S)+1.e-10
    grid = np.arange(-3.6,3.61,1.2)
    trial = np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)
    ph = np.exp(1j*(trial@dirs.T)[...,None]*f)
    energy = np.abs(np.matmul(S.transpose(2,0,1),ph.transpose(2,1,0)))**2
    start = np.linalg.lstsq(np.stack([np.ones_like(U),U],1),
                            trial[energy.sum(0).argmax(1)],rcond=None)[0]
    def fun(p):
        v = p[:2]+U[:,None]*p[2:]
        shifted = S*np.exp(1j*(v@dirs.T)[...,None]*f)
        total = shifted.sum(1,keepdims=True)
        grad = (2.*(shifted*total.conj()).imag*f).sum(2)@dirs
        return -np.sum(abs(total)**2),np.r_[grad.sum(0),U@grad]
    fit = minimize(fun,start.ravel(),jac=True,method='BFGS',options=dict(maxiter=12,gtol=.0002))
    return fit.x, dirs
