class Transport:
    """Work in slowness coordinates so shared paths are linear."""

    def __init__(self, c):
        self.c = c
        self.alpha, velocity, self.spread = c["cal"]
        tree = c["tree"]
        parent = c["parent"]
        self.g = g = c["group"].max() + 1
        lengths = np.linalg.norm(tree[1:, :3] - tree[parent, :3], axis=1)
        self.path = np.zeros((len(tree), g))
        for j, (i, b) in enumerate(zip(parent, c["group"]), 1):
            self.path[j] = self.path[i]
            self.path[j, b] += lengths[j - 1] / (velocity * tree[j, 3])
        self.p = np.r_[np.ones(g), 0.08, 0.115, 10.0]
        self.low = np.r_[np.full(g, 0.5), -0.03, 0.055, 5.0]
        self.high = np.r_[np.full(g, 2.5), 0.23, 0.21, 16.0]
        self.limits = np.r_[np.full(g, 0.35), 0.04, 0.025, 2.0]

    def params(self):
        return np.r_[1 / self.p[:-3], self.p[-3:]]

    def signal(self, jacobian=False):
        a = self.alpha
        start, beta, gain = self.p[-3:]
        travel = self.path @ self.p[:-3]
        end = np.argmax(travel)
        m = travel[end]
        stretch = 1 + self.spread * travel / m
        u = self.c["time"][:, None] - start - travel
        rel = np.maximum(u, 0) / (beta * stretch)
        val = gain * (np.maximum(u, 0) / (a * beta * (1 + self.spread))) ** a * np.exp(a - rel)
        if not jacobian:
            return val
        ds = val * (rel - a) / np.maximum(u, 1.0e-9)
        dg = val * rel * self.spread / (stretch * m)
        J = np.empty((*val.shape, len(self.p)))
        J[:, :, :-3] = (ds + dg)[:, :, None] * self.path - (dg * travel / m)[:, :, None] * self.path[end]
        J[:, :, -3] = ds
        J[:, :, -2] = val * (rel - a) / beta
        J[:, :, -1] = val / gain
        return val, J

    def update(self, grad, hess, noise):
        # A weak flow prior regularizes poorly visualized terminal branches.
        lam = (noise / 0.34) ** 2
        hess.flat[:: len(grad) + 1] += np.r_[np.full(self.g, lam), 1.0, 1.0, 0.1]
        grad[: self.g] += lam * (1 - self.p[: self.g])
        step = np.linalg.solve(hess, grad)
        step /= max(1.0, np.max(np.abs(step) / self.limits))
        self.p = np.clip(self.p + step, self.low, self.high)


def fit(case):
    return Transport(case)
