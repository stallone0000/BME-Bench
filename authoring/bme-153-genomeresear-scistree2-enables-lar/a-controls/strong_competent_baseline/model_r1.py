class Monitor:
    """D-optimal personalized panel with a persistent founder and plug-in filtering."""
    def __init__(self, G):
        self.G = G
        self.n = G.shape[1]
        self.base = G.mean(1)

    def design(self, capacity, error, depth):
        self.error, self.depth = error, depth
        X = self.G - self.base[:, None]
        C = X @ X.T / self.n
        self.noise = (error + 0.05)*40/depth
        return self.choose(C, self.noise, capacity)

    @staticmethod
    def choose(C, noise, count):
        result = []
        for _ in range(count):
            gains = C.diagonal() / noise
            gains[result] = -1
            j = int(gains.argmax())
            result.append(j)
            C -= np.outer(C[j], C[j]) / (C[j,j]+noise[j])
        return result

    def select(self, first, count, renewal, lag, purity, switch):
        if first:
            self.w = np.full(self.n, 1/self.n)
            self.x = self.z = self.base
        self.prior = self.w*(1-switch) + switch/self.n
        self.r, self.l = renewal, lag
        self.a = (1-2*self.error)*purity/2
        self.background = lag*self.z+(1-lag)*(1-renewal)*self.x
        self.step = renewal*(1-lag)
        avg = self.G[self.panel] @ self.prior
        X = self.G[self.panel] - avg[:, None]
        C = (X*self.prior) @ X.T
        p = self.error[self.panel]+self.a[self.panel]*(self.background[self.panel]+avg*self.step)
        noise = p*(1-p)/(self.depth[self.panel]*(self.a[self.panel]*self.step)**2)
        self.idx = self.panel[self.choose(C, noise, count)]
        return self.idx

    def update(self, alt, total):
        j = self.idx
        p = self.error[j,None]+self.a[j,None]*(self.background[j,None]+self.step*self.G[j])
        score = (alt @ np.log(p) + (total-alt) @ np.log1p(-p)) + np.log(self.prior)
        self.w = np.exp(score-score.max())
        self.w /= self.w.sum()
        self.x = (1-self.r)*self.x + self.r*(self.G @ self.w)
        self.z = self.l*self.z + (1-self.l)*self.x
        return self.w
