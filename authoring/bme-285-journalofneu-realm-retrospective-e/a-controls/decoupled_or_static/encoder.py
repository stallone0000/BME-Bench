class Recovery:
    def __init__(self, calibration, batch):
        d,U = np.linalg.eigh(np.cov(calibration.reshape(-1,96).T))
        self.A = U[:,d>.15]
    def step(self, observed):
        y = observed - np.nanmedian(observed,1,keepdims=True)
        return ((np.nan_to_num(y).clip(-3,3)@self.A)@self.A.T).clip(-6,6)
