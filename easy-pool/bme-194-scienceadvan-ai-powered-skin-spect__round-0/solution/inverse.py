import numpy as np
from scipy.optimize import minimize


def fit_lamp(optics):
    modes = optics['modes']
    y = np.log(optics['witness'])
    s = float(optics['ref'])
    beta = np.median(y, axis=0) @ np.linalg.pinv(modes.T)
    for _ in range(6):
        r = (y-beta@modes.T)/(3*s)
        weights = 1/(1+r**4)
        a = modes.T @ (weights.sum(0)[...,None]*modes)
        b = (weights*y).sum(0)@modes
        beta = np.linalg.solve(a,b[...,None])[...,0]
    return np.exp(beta@modes.T)


def restore(path, mixed, gain):
    # Change of coordinates approximately whitening spectral curvature.
    opt = path.optics
    B = opt['basis']
    sd = opt['sd']
    scale = path.calibration.white_image * gain
    weight = scale/sd
    valid = (path.raw > 0) & (path.raw <= 1000)
    weight *= valid
    h,w,k = mixed.shape
    psf = opt['psf']
    center = np.array([.42,.32,.31,.22,.57])
    typical = np.exp(-B@center)
    jac = B * (typical*np.median(scale,axis=(0,1))/sd)[:,None]
    # spatial contrasts in shading, scattering, blood, water and local saturation
    T = np.array([[1.,0,0,0,0],[0,1,0,0,0],[0,0,1,1,0],[0,0,.4,-.6,0],[0,0,0,0,1]]).T
    widths = np.array([.034,.013,.022,.019,.017])
    reg = T / widths
    # Prefer coherent curvature in vessel ridges. Permit smoother fields
    # independent offsets and slopes, including oxygenation and hydration.
    directions = np.array([[.35,.23,.2,.8,0],[0,0,-.5,1.,.75],[0,0,1.,-.4,.4]])
    cov = np.diag(np.square([.026,.006,.012,.012,.009]))
    cov += directions.T @ np.diag(np.square([.10,.035,.018])) @ directions
    bend = np.linalg.inv(np.linalg.cholesky(cov)).T
    P = np.linalg.inv(np.linalg.cholesky(.45*jac.T@jac+reg@reg.T+3*bend@bend.T))
    # initial spectral fit with robust rejection
    logy = -np.log(np.clip(mixed,.07,1))
    p = center
    for i in range(4):
        res = logy - p@B.T
        s = [.24,.08,.046,.04][i]
        wt = valid/(1+(res/s)**2)
        lhs = B.T@(wt[...,None]*B)
        rhs = (wt*logy)@B
        p = np.linalg.solve(lhs+np.eye(5)*1.e-6,rhs[...,None])[...,0]
    x0 = (p-center)@np.linalg.inv(P)
    # Fold repeated boundary contributions into the transpose stencil.
    pad = np.arange(-2,w+2).clip(0,w-1)
    taps = [np.ascontiguousarray(a) for a in psf.transpose(1,0,2)]
    def objective(x):
        pars = x.reshape(h,w,5)@P+center
        img = np.exp(-pars@B.T)
        buf = img[:,pad]
        pred = buf[:,:w]*taps[0]
        for i in range(1,5):
            pred += buf[:,i:i+w]*taps[i]
        r = (pred-mixed)*weight
        cost = np.log1p((r/2.6)**2).sum()*3.38
        grad = weight*r/(1+(r/2.6)**2)
        buf.fill(0.)
        for i in range(5):
            buf[:,i:i+w] += grad*taps[i]
        back = buf[:,2:-2]
        back[:,0] += buf[:,0]+buf[:,1]
        back[:,-1] += buf[:,-2]+buf[:,-1]
        g = -(back*img)@B
        for a,b in ((np.s_[1:,:],np.s_[:-1,:]),(np.s_[:,1:],np.s_[:,:-1])):
            delta = (pars[a]-pars[b])@reg
            soft = np.sqrt(1+delta**2)
            cost += .24*soft.sum()
            q = .24*(delta/soft)@reg.T
            g[a] += q
            g[b] -= q
        for a,b,c in ((np.s_[2:,:],np.s_[1:-1,:],np.s_[:-2,:]),
                      (np.s_[:,2:],np.s_[:,1:-1],np.s_[:,:-2])):
            delta = (pars[a]+pars[c]-2*pars[b])@bend
            soft = np.sqrt(1+delta**2)
            cost += .65*soft.sum()
            q = .65*(delta/soft)@bend.T
            g[a] += q
            g[c] += q
            g[b] -= 2*q
        return cost,(g@P.T).ravel()
    sol = minimize(objective,x0.ravel(),jac=True,method="L-BFGS-B",
                   options=dict(maxiter=45,ftol=1.e-9,maxcor=6))
    p = sol.x.reshape(h,w,5)@P+center
    p = p.clip(.001,.999)
    total = p[...,2:4].sum(-1,keepdims=True)
    p[...,2:4] *= total.clip(.11,.99)/total
    return p
