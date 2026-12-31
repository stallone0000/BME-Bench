"""Control 3: Decoupled homogeneous/static baseline ignoring bleed, carry, capture bias, and rank variation."""
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
from .geometry import Geometry


class Transport(Geometry):
    def fit_distance_function(self, data):
        g, n = self.score.shape
        t = int(data["epoch"])
        if t == 0:
            self._exposure = np.zeros(len(data["dose"]), dtype=np.float64)
            self._history = []
            self._last = np.zeros((g, len(data["dose"]), n), dtype=np.float64)
            self._q_mean = self.score.mean(axis=1)  # (g,)

        self._exposure = float(data["retain"]) * self._exposure + float(data["pulse"]) * data["dose"]
        dt = float(data["dt"])
        frac = float(data["fraction"])
        mix = data["mix"]  # (3, 5)

        # Estimate detector 0 bin centers
        e0 = data["edge"][:, 0, :]  # (g, 23)
        dx = np.median(np.diff(e0, axis=1), axis=1, keepdims=True)
        centers = np.concatenate([e0[:, :1] - 0.5 * dx, 0.5 * (e0[:, :-1] + e0[:, 1:]), e0[:, -1:] + 0.5 * dx], axis=1)

        # Naive offset from reference sample mean alone (ignores capture weights w_i)
        ref0 = data["reference"][:, 0, :].astype(np.float64)
        ref_mean = (ref0 * centers).sum(axis=1) / ref0.sum(axis=1)
        o0_hat = ref_mean - self._q_mean

        # Naive well means from detector 0 alone (ignores bleed, carry, capture bias, detector 1)
        cnt0 = data["counts"][:, :, 0, :].astype(np.float64)  # (g, 3, 24)
        well_mean = (cnt0 * centers[:, None, :]).sum(axis=2) / cnt0.sum(axis=2)
        s_well_obs = np.clip(well_mean - self._q_mean[:, None] - o0_hat[:, None], 0.0, 3.0)

        self._history.append((np.log(self._exposure), dt, frac, mix, s_well_obs))

        # Fit homogeneous gate-level (k, C, h, tau) per gate to well means
        out = np.zeros((g, len(data["dose"]), n), dtype=np.float64)
        for gi in range(g):
            def resid(u):
                k = np.exp(u[0])
                mid = u[1]
                h = np.exp(u[2])
                tau = np.exp(u[3])
                a = np.zeros(5)
                I = np.zeros(5)
                r_list = []
                for logc, dt_i, fr_i, mx_i, y_obs in self._history:
                    F = expit((logc[::2] - mid) * h)
                    u_r = dt_i * fr_i
                    er = np.exp(-u_r / tau)
                    Ir = I + u_r * F + (a - F) * tau * (1.0 - er)
                    sr = 3.0 * (1.0 - np.exp(-k * Ir))
                    r_list.append(mx_i @ sr - y_obs[gi])
                    ed = np.exp(-dt_i / tau)
                    I = I + dt_i * F + (a - F) * tau * (1.0 - ed)
                    a = F + (a - F) * ed
                prior = (u - np.array([np.log(0.5), 0.0, np.log(1.5), np.log(0.55)])) / np.array([0.4, 0.5, 0.3, 0.4])
                return np.concatenate(r_list + [0.15 * prior])

            sol = least_squares(
                resid,
                np.array([np.log(0.5), 0.0, np.log(1.5), np.log(0.55)]),
                bounds=(np.array([-2.5, -2.5, -1.0, -2.5]), np.array([1.5, 2.5, 2.0, 1.5])),
                max_nfev=35,
            )
            k, mid, h, tau = np.exp(sol.x[0]), sol.x[1], np.exp(sol.x[2]), np.exp(sol.x[3])
            a = np.zeros(len(data["dose"]))
            I = np.zeros(len(data["dose"]))
            for logc, dt_i, _fr, _mx, _y in self._history:
                F = expit((logc - mid) * h)
                ed = np.exp(-dt_i / tau)
                I = I + dt_i * F + (a - F) * tau * (1.0 - ed)
                a = F + (a - F) * ed
            s_end = 3.0 * (1.0 - np.exp(-k * I))
            out[gi] = np.clip(s_end[:, None], 0.0, 3.0)

        self._last = np.maximum(self._last, out)
        return self._last.copy()
