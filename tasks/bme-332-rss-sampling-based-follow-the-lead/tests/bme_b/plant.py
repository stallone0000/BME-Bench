"""Hidden tendon transmission (independent fixture design from CONTRACT.md).

Per channel i, tick t >= 1 (all states start at zero at index 0):
  v_t      = C u_t                                   linear cross-channel coupling
  g_t      = g_{t-1} + a_i (v_t - g_{t-1})            first-order lagging guide
  drive_t  = k_i (1 - gl_i L_t) s_i tanh(v_t / s_i)   load-sensitive gain, smooth loss at large travel
             - fr_i tanh((v_t - v_{t-1}) / er_i)       friction on signed motor change (saturating)
             - fg_i (1 + kl_i L_t) tanh((v_t - g_t)/eg_i)  friction vs lagging guide, load sensitive
  th_t     = th_{t-1} + al_i (drive_t - th_{t-1})     first-order channel relaxation
  A_t      = th_t + rep_t                              deterministic repeatability error (~1e-3 rad)
"""
import numpy as np


class Transmission:
    def __init__(self, rng, regime="nominal"):
        n = 6
        hard = regime in ("friction", "saturation")
        C = np.eye(n)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                same = (i // 2) == (j // 2)
                lim = 0.05 if same else 0.03
                if regime == "friction":
                    lim *= 1.3
                C[i, j] = rng.uniform(-lim, lim)
        self.C = C
        self.k = rng.uniform(0.88, 1.08, n)
        self.gl = rng.uniform(0.05, 0.16, n)
        self.s = rng.uniform(2.5, 3.3, n) if regime != "saturation" else rng.uniform(2.2, 2.6, n)
        self.al = rng.uniform(0.45, 0.8, n)
        self.a = rng.uniform(0.08, 0.25, n)
        fmul = 1.5 if regime == "friction" else 1.0
        self.fr = fmul * rng.uniform(0.008, 0.025, n)
        self.er = rng.uniform(0.02, 0.05, n)
        self.fg = fmul * rng.uniform(0.012, 0.035, n)
        self.kl = rng.uniform(0.3, 1.0, n)
        self.eg = rng.uniform(0.05, 0.15, n)
        self.hard = hard

    def repeatability(self, rng, T):
        e = rng.normal(0.0, 1.0, (T, 6))
        r = np.zeros((T, 6))
        for t in range(1, T):
            r[t] = 0.7 * r[t - 1] + e[t]
        r[0] = 0.0
        sd = r[1:].std()
        return 0.0009 * r / (sd if sd > 0 else 1.0)

    def run(self, u, L, rep):
        u = np.asarray(u, float)
        L = np.asarray(L, float)
        T = len(u)
        A = np.zeros((T, 6))
        th = np.zeros(6)
        g = np.zeros(6)
        vp = self.C @ u[0]
        g = vp.copy()
        for t in range(1, T):
            v = self.C @ u[t]
            g = g + self.a * (v - g)
            drive = (self.k * (1 - self.gl * L[t]) * self.s * np.tanh(v / self.s)
                     - self.fr * np.tanh((v - vp) / self.er)
                     - self.fg * (1 + self.kl * L[t]) * np.tanh((v - g) / self.eg))
            th = th + self.al * (drive - th)
            A[t] = th + rep[t]
            vp = v
        return A
