class Monitor:
    """Sequential inference over the surviving lineage histories."""

    def __init__(self, G):
        self.G = G
        self.n = G.shape[1]

    def design(self, capacity, error, depth):
        self.error, self.depth = error, depth
        # Diversify the available markers in the space of atlas fingerprints.
        cent = self.G - self.G.mean(1, keepdims=True)
        var = cent @ cent.T / self.n
        noise = (0.05 + error) * 40 / depth
        chosen = []
        for _ in range(capacity):
            utility = np.einsum('ij,ij->i', var, var) / (var.diagonal() + noise)
            utility[chosen] = -1
            j = int(utility.argmax())
            v = var[j].copy()
            var -= np.outer(v, v) / (v[j] + noise[j])
            chosen.append(j)
        self.P = self.G[chosen]
        self.base = self.P.mean(axis=1)
        return chosen

    def select(self, first, count, renewal, lag, purity, switch):
        if first:
            self.mass = self.base[None, :]
            self.residue = self.mass
            self.weights = np.ones(1)
            self.last = None
        self.r, self.l = renewal, lag
        # Carry a distribution of histories through both compartments.
        self.x = self.mass * (1-renewal)
        self.z = lag * self.residue + (1-lag) * self.x
        self.step = (1-lag) * renewal
        self.prior = np.full((len(self.weights), self.n), switch/self.n)
        if first:
            self.prior[:] = 1/self.n
        else:
            self.prior[np.arange(len(self.last)), self.last] += 1-switch
        self.prior *= self.weights[:, None]
        e = self.error[self.panel]
        self.scale = (1-2*e) * purity / 2
        # Integrated reduction in predictive variance under assay noise.
        w = self.prior.sum(0)
        mean = self.P @ w
        u = self.P - mean[:, None]
        C = (u*w) @ u.T
        expected = e + self.scale * (self.weights @ self.z + self.step * mean)
        noise = expected * (1-expected) / (self.depth[self.panel]*(self.step*self.scale)**2)
        use = []
        for _ in range(count):
            den = C.diagonal() + noise
            gain = np.einsum('ij,ij->i', C, C) / den
            gain[use] = -1
            j = int(gain.argmax())
            use.append(j)
            C -= np.outer(C[j], C[j]) / den[j]
        self.use = np.array(use)
        return self.panel[self.use]

    def update(self, alt, total):
        j = self.use
        p0 = self.error[self.panel[j]] + self.z[:, j] * self.scale[j]
        p1 = p0 + self.step * self.scale[j]
        def loglik(p):
            return alt*np.log(p) + (total-alt)*np.log1p(-p)
        L0 = loglik(p0)
        # A binary marker gives just two possible emission probabilities per
        # parent history, regardless of how many candidate founders exist.
        score = L0.sum(1)[:,None] + (loglik(p1)-L0) @ self.P[j] + np.log(self.prior)
        post = np.exp(score-score.max())
        post /= post.sum()
        proposal = post.sum(0)
        # Stratified posterior resampling with coalescence of identical paths.
        flat = post.ravel()
        loc = np.searchsorted(flat.cumsum(), (np.arange(96)+0.5)/96)
        idx, multiplicity = np.unique(loc, return_counts=True)
        self.weights = multiplicity / 96
        parent, self.last = np.divmod(idx, self.n)
        g = self.P[:, self.last].T
        self.mass = self.x[parent] + self.r * g
        self.residue = self.z[parent] + self.step * g
        return proposal
