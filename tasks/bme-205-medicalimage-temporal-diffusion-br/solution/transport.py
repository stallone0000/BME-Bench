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
        self.prior = np.r_[np.ones(g), 0.08, 0.115, 10.0]
        self.p = self.prior.copy()
        self.ends = np.pad(self.path[~np.isin(np.arange(len(tree)), parent)], ((0, 0), (0, 3)))
        self.low = np.r_[np.full(g, 0.5), -0.03, 0.055, 5.0]
        self.high = np.r_[np.full(g, 2.5), 0.23, 0.21, 16.0]
        self.limits = np.r_[np.full(g, 0.35), 0.04, 0.025, 2.0]

    def initialize(self, correlations, gram):
        """Profile integer translation and common gain over plausible bolus curves."""
        # Start at nominal branch speeds. Try the full timing range before
        # differentiating the transport model near any particular arrival.
        start, beta = np.meshgrid(np.linspace(self.low[-3], self.high[-3], 7),
                                  np.geomspace(self.low[-2], self.high[-2], 8))
        travel = self.path.sum(axis=1)
        curves = self.enhancement(travel, start.reshape(-1, 1, 1), beta.reshape(-1, 1, 1))
        # Each view may move independently, but the accumulated evidence
        # must explain one injection and one exposure scale across the cine.
        corr = (curves.transpose(1, 0, 2) @ correlations).max(axis=2).sum(axis=0)
        energy = np.sum((curves @ gram) * curves, axis=(1, 2))
        gain = np.clip(corr / np.maximum(energy, 1e-12), self.low[-1], self.high[-1])
        best = np.argmax(gain * (2 * corr - gain * energy))
        self.p[-3:] = start.flat[best], beta.flat[best], gain[best]

    def enhancement(self, travel, start, beta):
        a = self.alpha
        stretch = 1 + self.spread * travel / travel.max()
        elapsed = np.maximum(self.c["time"][:, None] - start - travel, 0)
        return (elapsed / (a * beta * (1 + self.spread))) ** a * np.exp(
            a - elapsed / (beta * stretch)
        )

    def params(self):
        return np.r_[1 / self.p[:-3], self.p[-3:]]

    def signal(self, jacobian=False):
        a = self.alpha
        start, beta, gain = self.p[-3:]
        travel = self.path @ self.p[:-3]
        end = np.argmax(travel)
        m = travel[end]
        val = gain * self.enhancement(travel, start, beta)
        if not jacobian:
            return val
        stretch = 1 + self.spread * travel / m
        u = self.c["time"][:, None] - start - travel
        rel = np.maximum(u, 0) / (beta * stretch)
        ds = val * (rel - a) / np.maximum(u, 1.0e-9)
        dg = val * rel * self.spread / (stretch * m)
        J = np.empty((*val.shape, len(self.p) + 1))
        J[:, :, :-4] = (ds + dg)[:, :, None] * self.path
        J[:, :, -4] = ds
        J[:, :, -3] = val * (rel - a) / beta
        J[:, :, -2] = val / gain
        J[:, :, -1] = -dg * travel / m
        return val, J

    def alternate_arrivals(self, projection):
        """Check other last-arriving leaves when their projections overlap."""
        paths = self.ends[:, :self.g]
        # Only vary edges unique to a terminal so the shared path is fixed.
        unique = paths * (np.count_nonzero(paths, axis=0) == 1)
        travel = paths @ self.p[:self.g]
        last = travel.argmax()
        support = projection @ ((self.path > 0) @ (unique > 0).T).astype(float)
        support /= np.maximum(np.linalg.norm(support, axis=0), 1e-12)
        overlap = support[:, last] @ support
        for i in np.argsort(-overlap):
            if i == last or overlap[i] < 0.35:
                continue
            length = unique[i].sum()
            if length == 0 or travel[last] - travel[i] > 0.65 * length:
                continue
            trial = self.p.copy()
            delay = (travel[last] - travel[i]) / length + 0.15
            trial[:self.g] += delay * (unique[i] > 0)
            yield np.minimum(trial, self.high)

    def update(self, grad, hess, noise):
        # Treat the maximum arrival as an auxiliary variable. Each possible
        # last terminal defines a different tangent plane of the constraint.
        reg = (noise / np.r_[np.full(self.g, 0.24), 0.052, 0.027, 1.65]) ** 2
        hess.flat[:: len(grad) + 1] += np.r_[reg, 1.0]
        grad[:-1] += reg * (self.prior - self.p)
        inv = np.linalg.inv(hess)
        full = inv @ grad
        planes = np.column_stack((self.ends, -np.ones(len(self.ends))))
        arrival = self.ends @ self.p
        direction = planes @ inv
        amount = (planes @ full + arrival - arrival.max()) / np.sum(planes * direction, axis=1)
        steps = (full - amount[:, None] * direction)[:, :-1]
        steps = np.vstack((steps, full[:-1]))
        steps = np.clip(steps, -self.limits, self.limits)
        candidates = np.clip(
            self.p + steps[:, None, :] * np.array([1.0, 0.65, 0.3, 0.1])[:, None], self.low, self.high
        ).reshape(-1, len(self.p))
        latest = np.max(candidates @ self.ends.T, axis=1)
        trial = np.column_stack((candidates - self.p, latest - arrival.max()))
        loss = ((trial @ hess) * trial).sum(axis=1) / 2 - trial @ grad
        self.p = candidates[loss.argmin()]


def fit(case):
    return Transport(case)
