class Readout:
    def __init__(self, calibration, velocity, batch):
        lam, U = np.linalg.eigh(np.cov(calibration.reshape(-1,96).T))
        self.proj = U[:,lam>.15]
        X = past_context(calibration@self.proj,10)
        Y = velocity.reshape(-1,2)
        self.W = np.linalg.solve(X.T@X+350*np.eye(X.shape[1]), X.T@Y)
        self.history = None

    def step(self, restored, embedding):
        z = restored @ self.proj
        if self.history is None:
            self.history = np.repeat(z[:,None], 11, 1)
        self.history = np.roll(self.history,-1,1)
        self.history[:,-1] = z
        out = self.history.reshape(len(z),-1)@self.W
        return (out*np.minimum(1.,np.linalg.norm(out,axis=1,keepdims=True)/.55)).clip(-5,5)
