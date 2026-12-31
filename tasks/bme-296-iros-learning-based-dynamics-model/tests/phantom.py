import numpy as np
from scipy.spatial.transform import Rotation

# drag, restoring stiffness, momentum, routing, load, reference bandwidth
PROFILES = np.array([
    [.12,.22,.34,.06,.30,.82],
    [.32,.16,.43,.08,.42,.94],
    [.21,.14,.62,.09,.68,.92],
    [.17,.20,.54,.18,.48,1.03],
    [.26,.18,.41,.13,.90,1.10],
    [.22,.13,.68,.10,.72,1.05],
    [.14,.24,.55,.12,.55,1.23],
    [.33,.17,.57,.16,.64,1.12],
    [.28,.19,.62,.14,.95,.86],
    [.20,.14,.49,.19,.89,1.19],
    [.30,.21,.54,.11,.78,1.30],
    [.25,.16,.63,.15,.98,1.22]])
N = 24
B = len(PROFILES)*N
M = np.kron(np.eye(3), [[1., -.5, -.5], [0., np.sqrt(.75), -np.sqrt(.75)]])


def geometry(q):
    pairs = q.reshape(-1, 3, 2)/18
    p = np.zeros((len(pairs), 3))
    R = Rotation.identity(len(pairs))
    for x, y in pairs.transpose(1, 2, 0):
        a = np.hypot(x, y)
        b = .5*np.sinc(a/(2*np.pi))**2
        p += R.apply(256*np.stack([x*b, y*b, np.sinc(a/np.pi)], 1))
        R = R * Rotation.from_rotvec(np.stack([-y, x, np.zeros_like(x)], 1))
    return np.hstack([p, R.as_matrix().reshape(-1, 9)]).reshape(*q.shape[:-1], 12)


def project(l):
    return l @ M.T / 1.5


class Bench:
    def __init__(self, seed):
        rng = self.rng = np.random.default_rng(seed)
        self.order = rng.permutation(B)
        params = np.repeat(PROFILES, N, 0)[self.order]
        d, k, m, c, w, f = params.T[:, :, None, None]
        self.d, self.w, self.f = d, w, f
        def vary(s):
            return rng.uniform(-s, s, (B, 1, 6))
        self.k = k * (1 + vary(.14))
        self.m = m + vary(.05)
        self.g = (.90 + vary(.13))
        self.pressure = .16 + vary(.09)
        self.drag = d * (1 + vary(.23))
        self.coupling = c*rng.uniform(-1, 1, (B, 6, 6)) * (
            np.kron([[0, 1, .5], [1, 0, 1], [.5, 1, 0]], np.ones((2, 2))))
        self.sag = vary(.105)
        self.creep = .14 + vary(.09)
        self.shear = vary(.035)

    def reset(self, n):
        self.l, self.v, self.fast, self.slow, self.relax, self.slip = np.zeros((6, B, n, 9))
        self.q, self.prev = np.zeros((2, B, n, 6))
        self.err = np.zeros_like(self.q)
        return np.zeros((B, n, 30))

    def step(self, u, w):
        v = self.v = .59*self.v + .41*u
        l = self.l = self.l + .02*v
        self.fast = .48*self.fast + .52*np.tanh(v/2.2)
        self.slow = .87*self.slow + .13*np.tanh(v/1.1 + .675*self.slow)
        self.relax = .962*self.relax + .038*np.tanh(l/2.5)
        # Additional distributed sliding friction with a compliant stop.
        self.slip = np.clip(self.slip + .02*v, -.16, .16)
        a, b = project(l), project(self.slow)
        eq = self.g*a + a @ self.coupling - w*(self.pressure*a + self.sag)
        eq -= self.drag*((.32 + .34*w)*project(self.fast) + .62*b)
        eq += self.creep*project(self.relax) + self.shear*a*np.abs(a)
        eq -= (.075 + .06*w)*project(self.slip)
        dq = (self.m + .09*w)*(self.q - self.prev) + self.k*(eq - self.q)
        self.prev, self.q = self.q, self.q + dq
        noise = self.rng.normal(0., .0015, size=self.q.shape)
        obs = np.concatenate([l, v, self.q + noise, self.prev + self.err], -1)
        self.err = noise
        return obs

    def excite(self, n, t, testing):
        rng = self.rng
        shape = (B, n, 1, 6)
        i = np.arange(t)[None, None, :, None]
        rate = rng.uniform(.052, .19, shape)
        u = 2.9*np.sin(rate*i + rng.uniform(-np.pi, np.pi, shape))
        u += 1.2*np.sin(.038*i + rng.uniform(0, 6.28, shape))
        k = 11 if testing else 7
        u += rng.normal(size=(B, n, t//k+1, 6)).repeat(k, 2)[:, :, :t]*1.15
        u = u @ M
        u /= np.maximum(1, np.abs(u).max(-1, keepdims=True)/9.8)
        w = rng.uniform(0, 1, (B, n, t//23+1, 1)).repeat(23, 2)[:, :, :t]
        if testing:
            w = .55*w + .45*self.w[:, :, None]
        obs = [self.reset(n)]
        truth = []
        for j in range(t):
            obs.append(self.step(u[:, :, j], w[:, :, j]))
            truth.append(self.q)
        return (np.stack(obs, 2), u, w), np.stack(truth, 2)

    def path(self):
        # Smooth scans with different phase relations, axes and reversal rates.
        i = np.arange(1, 136)[None, :, None]
        phase = self.rng.uniform(-np.pi, np.pi, (B, 1, 6))
        r = self.rng.uniform(.041, .077, phase.shape) * self.f
        q = .64*np.sin(r*i + phase) + .23*np.cos(1.82*r*i - phase)
        q *= np.sin(np.minimum(1, i/32)*np.pi/2)**2
        w = self.w*(.68 + .25*np.sin(.097*i + phase[:, :, :1]))
        w = np.where((i > 48) & (i < 91), 1-w*.7, w)
        return geometry(q), w
