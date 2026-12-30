from scipy.special import expit

class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        # Static logistic reaction coordinate from CVs and endpoint pairs.
        def basis(x):
            return np.column_stack((np.ones(len(x)),x[:,1:]))
        X = basis(trainset.descriptors)
        w = np.zeros(X.shape[1])
        for _ in range(12):
            p = expit(X@w)
            h = X.T@((2*p*(1-p))[:,None]*X)+np.eye(len(w))
            w += np.linalg.solve(h,X.T@(trainset.shot_results[:,1]-2*p)-w)
        self.w = w
        mu = exposure[1:-1]+1
        return mu/mu.sum()

    def _log_prob(self, descriptors, batch_size):
        return (self.w[0]+descriptors[:,1:]@self.w[1:])[:,None]
