class Readout:
    def __init__(self, calibration, velocity, batch):
        lam,U=np.linalg.eigh(np.cov(calibration.reshape(-1,96).T))
        self.A=U[:,lam>.15]
        X = past_context(calibration@self.A,10)
        Y = np.column_stack([velocity.reshape(-1,2),np.linalg.norm(velocity,axis=2).ravel()])
        self.mu = X.mean(0)
        self.base = Y.mean(0)
        X -= self.mu
        self.W = np.linalg.solve(X.T@X+155*np.eye(X.shape[1]), X.T@(Y-self.base))
        self.history = None

    def step(self, restored):
        z = restored @ self.A
        if self.history is None:
            self.history = np.repeat(z[:,None], 11, 1)
        self.history = np.roll(self.history,-1,1)
        self.history[:,-1] = z
        out = (self.history.reshape(len(z),-1)-self.mu)@self.W + self.base
        v=out[:,:2]
        speed=np.linalg.norm(v,axis=1,keepdims=True)
        rho=(.5*speed+.5*out[:,2:]).clip(.01)
        return (v*(1+.33*(rho-speed)/(speed+.2))*(1-np.exp(-(rho/.44)**2))).clip(-5,5)
