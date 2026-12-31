class Recovery:
    """Robust subspace tracking with a calibrated VAR prior."""
    def __init__(self, calibration, batch):
        lam, U = np.linalg.eigh(np.cov(calibration.reshape(-1,96).T))
        keep = lam > .15
        self.A = U[:, keep].T
        d = len(self.A)
        self.state = np.zeros((batch, 3, d))
        q = calibration @ self.A.T
        X = np.concatenate([q[:, i:i+497] for i in range(3)], -1).reshape(-1, 3*d)
        Y = q[:, 3:].reshape(-1, d)
        self.F = np.linalg.solve(X.T@X+80*np.eye(3*d), X.T@Y)
        self.penalty = np.diag(.22/((Y-X@self.F).var(0)+.38))
        self.valid = 0
        self.prev = np.full((batch,96), np.nan)

    def step(self, observed):
        valid = np.isfinite(observed) & (observed != self.prev)
        self.prev = observed.copy()
        x = np.nan_to_num(observed)
        batch = len(x)
        A = self.A
        z = self.state.reshape(batch, -1) @ self.F
        penalty = self.penalty if self.valid >= 3 else .018*np.eye(len(A))
        prior = z @ penalty
        offset = np.nanmedian(np.where(valid, x-z@A, np.nan), axis=1, keepdims=True)
        ones = np.ones((1,96))
        H = np.vstack([A, ones])
        ridge = np.pad(penalty, ((0,1),(0,1)))
        prior = np.pad(prior, ((0,0),(0,1)))
        for threshold in (1.2, .78, .55, .48, .45):
            w = valid/np.maximum(1., abs(x-offset-z@A)/threshold)
            M = (H*w[:,None])@H.T + ridge
            q = np.linalg.solve(M, ((x*w)@H.T + prior)[...,None])[...,0]
            z, offset = q[:,:-1], q[:,-1:]
        self.valid += 1
        self.state = np.roll(self.state, -1, 1)
        self.state[:, -1] = z
        return np.clip(z@A, -6, 6)
