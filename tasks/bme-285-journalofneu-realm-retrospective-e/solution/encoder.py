class Recovery:
    """Joint neural innovations, bank offsets and changing contact response."""
    def __init__(self, calibration, batch):
        d, U = np.linalg.eigh(np.cov(calibration.reshape(-1,96).T))
        self.P = P = U[:, d>.18]
        self.H = np.column_stack([P, np.ones(96), np.eye(12).repeat(8,0)])
        self.k = k = P.shape[1]
        z = calibration @ P
        self.history = np.zeros((batch, 4, k))
        X = np.concatenate([z[:,j:j+496] for j in range(4)], -1).reshape(-1,4*k)
        Y = z[:,4:].reshape(-1,k)
        self.F = np.linalg.solve(X.T@X+150*np.eye(4*k), X.T@Y)
        e = Y-X@self.F
        self.L = np.linalg.inv(e.T@e/len(e)+.29*np.eye(k))
        self.g = np.ones((batch,96))
        self.b = np.zeros_like(self.g)
        self.bad = np.zeros_like(self.g)
        self.prev = np.full_like(self.g,np.nan)
        self.n = 0

    def step(self, observed):
        ok = np.isfinite(observed) & (observed!=self.prev)
        self.prev = observed.copy()
        x = np.nan_to_num(observed) - self.b
        k = self.k
        pred = self.history.reshape(len(x),-1) @ self.F
        H = np.broadcast_to(self.H,(len(x),*self.H.shape)).copy()
        H[:,:,:k] *= self.g[:,:,None]
        ht = H.transpose(0,2,1)
        coef = np.zeros((len(x),k+13))
        coef[:,:k] = pred
        coef[:,k] = np.nanmedian(np.where(ok,x-(pred@self.P.T)*self.g,np.nan),1)
        penalty = np.diag(np.r_[np.zeros(k), .01, np.ones(12)])
        penalty[:k,:k] = .115*self.L if self.n>=4 else np.eye(k)*.02
        rhs = coef@penalty
        confidence = ok/(1+6*self.bad)
        for tau,bank in [(1.5,.7),(.91,1.),(.65,1.4),(.52,1.6),(.48,1.7)]:
            resid = x-(H@coef[...,None])[...,0]
            w = confidence/(1+(resid/tau)**2)
            M = (ht*w[:,None])@H + penalty
            M[:,k+1:,k+1:] += np.eye(12)*(bank-1)
            coef = np.linalg.solve(M, ht@(w*x)[...,None]+rhs[...,None])[...,0]
        self.history = np.roll(self.history,-1,1)
        self.history[:,-1] = coef[:,:k]
        self.n += 1
        field = coef[:,:k]@self.P.T
        resid = x-(H@coef[...,None])[...,0]
        self.bad = .81*self.bad + .19*ok*(np.abs(resid)>1.)
        innovation = ok * resid / (1+(resid/.83)**2) / (1+3*self.bad)
        self.g = np.clip(self.g+.104*field*innovation, .48, 1.55)
        self.b = np.clip(self.b+.065*innovation, -.48,.48)
        return np.clip(field+.13*innovation,-6,6)
