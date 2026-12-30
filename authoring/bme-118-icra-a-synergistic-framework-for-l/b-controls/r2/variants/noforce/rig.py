"""Private phantom: queued drive, guides, sleeves, heat and exposure (hidden verifier)."""
import numpy as np

RATE = np.tile([1.6, 0.72, 0.72], 3)
TRAVEL = np.tile([9.4, 5.5, 5.5], 3)
TOL = 1e-7
NOISE = np.array([0.17, 0.20, 0.33])
BENCH_NOISE = 0.105
SLEEVE_GAIN = np.array([0.12, 0.035, 0.035])
CABLES = np.array([1, 2, 4, 5, 7, 8])


def jrot(a):
    return np.array([-a[1], a[0]])


def route(e, z, m, gain):
    """Effective nine-vector (mm) from encoder e, transmission z, relaxed guide m."""
    x = e - m
    u = gain * (0.45 * e + 0.55 * z)
    q = u.copy()
    for p in range(3):
        q[3 * p + 1:3 * p + 3] -= 0.145 * x[3 * p + 1:3 * p + 3]
    q[4:6] += -0.21 * jrot(e[1:3]) - x[0] * np.array([0.027, -0.020])
    q[7:9] += 0.24 * jrot(e[4:6]) - 0.11 * e[1:3] - x[3] * np.array([-0.025, 0.028])
    return q


def clearance(P, center, radius):
    """Minimum distance from center to the 30 closed segments of P, minus radius."""
    a = P[:-1]
    v = P[1:] - a
    w = center - a
    t = np.clip((w * v).sum(1) / (v * v).sum(1), 0.0, 1.0)
    return float(np.sqrt(((w - v * t[:, None]) ** 2).sum(1)).min() - radius)


class Plant:
    """One run of the commissioning phantom, following the public transition exactly."""

    def __init__(self, sim, scen):
        self.sim = sim
        self.s = scen
        self.b = scen['play']
        self.gain = scen['gain']
        self.resp = scen['response']
        self.w = scen['weight']
        self.c = np.zeros(9)
        self.l = np.zeros(9)
        self.e = np.zeros(9)
        self.z = np.zeros(9)
        self.m = np.zeros(9)
        self.r = np.zeros((2, 3))
        self.a = np.zeros((2, 3))
        self.W = np.zeros(2)
        self.H = np.zeros(2)
        self.T = np.zeros(2)
        self.D = np.zeros(2)
        self.P = self.shape(np.zeros(9), 0)

    def load(self, k):
        F = self.s['force'][k]
        return (float(F[0]), float(F[1]), -self.w)

    def shape(self, q, k):
        self.sim.set_loads(self.load(k), (0.0, 0.0, -1.0))
        return self.sim.shape(np.asarray(q, float) * 1e-3)[0] * 1e3

    def step(self, d, k):
        """Apply increment d at sample k. Returns dict of post-update quantities."""
        sc = self.s
        self.c, c_old = self.c + d, self.c
        self.l = 0.52 * self.l + 0.48 * c_old
        self.e = self.e + self.resp * (self.l - self.e)
        self.z = np.clip(self.z, self.e - self.b, self.e + self.b)
        self.m = 0.86 * self.m + 0.14 * self.e
        q = route(self.e, self.z, self.m, self.gain)
        for j in range(2):
            rj = self.r[j]
            q[3 * j:3 * j + 3] -= SLEEVE_GAIN * np.clip(np.array([rj[2], rj[0], rj[1]]), -3.0, 3.0)
            q[3 * j] -= 0.62 * self.T[j] + 0.006 * min(self.D[j], 80.0)
        Pn = self.shape(q, k + 1)
        sleeves = sc['sleeves'][k]
        zones = sc['zones'][k]
        L = np.zeros(2)
        G = np.zeros(2)
        for j in range(2):
            n = 10 * (j + 1)
            self.r[j] = Pn[n] - sleeves[j] - self.a[j]
            self.a[j] = self.a[j] + 0.16 * self.r[j]
            L[j] = float((self.r[j] ** 2).sum())
            G[j] = clearance(Pn, zones[j, :3], zones[j, 3])
        self.W = self.W + L
        self.H = 0.71 * self.H + 0.29 * (np.exp((8.0 - np.maximum(0.0, G)) / 3.0) + 0.105 * L)
        T_old = self.T
        self.T = 0.80 * T_old + 0.02 * T_old[::-1] + 0.18 * self.H
        self.D = self.D + (np.maximum(0.0, self.T - 0.55) / 0.45) ** 2
        S = G - 0.035 * self.D
        self.P = Pn
        return dict(P=Pn, L=L, G=G, S=S, T=self.T.copy(), D=self.D.copy(), W=self.W.copy(), q=q)

    def markers(self, rng, k):
        mk = self.P[[10, 20, 30]] + rng.normal(0.0, 1.0, (3, 3)) * NOISE[:, None]
        drop = self.s['dropout'][k]
        for i in range(2):
            if drop[i]:
                mk[i] = np.nan
        return mk


def bench(sim, scen, rng):
    """Calibration fixture: independent zero internal state, no guides, queue or sleeves."""
    out = np.zeros((14, 3, 3))
    for i, e in enumerate(scen['bench_q']):
        z = np.clip(np.zeros(9), e - scen['play'], e + scen['play'])
        u = scen['gain'] * (0.45 * e + 0.55 * z)
        sim.set_loads((0.0, 0.0, -scen['weight']), (0.0, 0.0, -1.0))
        P = sim.shape(u * 1e-3)[0] * 1e3
        out[i] = P[[10, 20, 30]] + rng.normal(0.0, BENCH_NOISE, (3, 3))
    return out
