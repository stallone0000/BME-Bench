"""Solid material kernels. NumPy specialization. MIT notice accompanies distribution."""
import numpy as np

PARAMS = dict(a_0=0.059, b_0=8.023, a_f=18.472, b_f=16.026,
              a_s=2.481, b_s=11.12, a_fs=0.216, b_fs=11.436, k_fib=100.)


class activestress_activation:
    def __init__(self, params, act_curve):
        self.params = params
        self.sigma0 = self.params["sigma0"]
        self.alpha_max = self.params["alpha_max"]
        self.alpha_min = self.params["alpha_min"]
        self.act_curve = act_curve

    def ua(self, actcurve):
        return actcurve * self.alpha_max + (1.0 - actcurve) * self.alpha_min

    # Backward-Euler integration of active stress
    def tau_act(self, tau_a_old, dt, lam=None, amp_old=None):
        uabs = abs(self.ua(self.act_curve))
        uabs_plus = np.maximum(self.ua(self.act_curve), 0)

        # amplification/weighting factor
        amp = 1.0
        return (tau_a_old + amp * self.sigma0 * uabs_plus * dt) / (1.0 + uabs * dt)


class materiallaw:
    def __init__(self, C, Cdot):
        self.C = C
        self.Cdot = Cdot
        self.dim = 3
        self.Ic = np.trace(C, axis1=-2, axis2=-1)
        self.IIIc = np.linalg.det(C)
        self.J = np.sqrt(self.IIIc)
        self.Ic_bar = self.IIIc ** (-1.0 / self.dim) * self.Ic
        self.Edot = 0.5 * Cdot

    def energy(self, f0, s0, params=PARAMS):
        # Direction vectors have trailing axis 3. Leading axes broadcast.
        def dot(x, y):
            return np.sum(x * y, axis=-1)
        Cf = np.einsum('...ij,...j->...i', self.C, f0)
        Cs = np.einsum('...ij,...j->...i', self.C, s0)
        I4 = dot(Cf, f0)
        I6 = dot(Cs, s0)
        I8 = dot(Cs, f0)
        I8 -= dot(f0, s0)
        a_0, b_0 = params["a_0"], params["b_0"]
        a_f, b_f = params["a_f"], params["b_f"]
        a_s, b_s = params["a_s"], params["b_s"]
        a_fs, b_fs = params["a_fs"], params["b_fs"]

        k = params["k_fib"]
        a_f_c = a_f * 1.0 / (1.0 + np.exp(-k * (I4 - 1.0)))
        a_s_c = a_s * 1.0 / (1.0 + np.exp(-k * (I6 - 1.0)))
        Psi_dev = (
            a_0 / (2.0 * b_0) * (np.exp(b_0 * (self.Ic_bar - self.dim)) - 1.0)
            + a_f_c / (2.0 * b_f) * (np.exp(b_f * (I4 - 1.0) ** 2.0) - 1.0)
            + a_s_c / (2.0 * b_s) * (np.exp(b_s * (I6 - 1.0) ** 2.0) - 1.0)
            + a_fs / (2.0 * b_fs) * (np.exp(b_fs * I8**2.0) - 1.0)
        )
        return Psi_dev

    def visco_green(self, eta):
        return self.Edot * eta

    def active_fiber(self, tau, f0):
        S = tau[..., None, None] * np.einsum('...i,...j->...ij', f0, f0)
        return S, None

    def response(self, p, fraction, dt):
        C = self.C
        Cdot = self.Cdot
        B, T = C.shape[:2]
        p = np.asarray(p, dtype=np.float64)
        fraction = np.asarray(fraction, dtype=np.float64)
        dt_f = float(dt)

        Ic = self.Ic
        IIIc = self.IIIc
        Ic_bar = self.Ic_bar
        Cinv = np.linalg.inv(C)
        eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]

        a_0, b_0 = PARAMS["a_0"], PARAMS["b_0"]
        a_f, b_f = PARAMS["a_f"], PARAMS["b_f"]
        a_s, b_s = PARAMS["a_s"], PARAMS["b_s"]
        a_fs, b_fs = PARAMS["a_fs"], PARAMS["b_fs"]
        k = PARAMS["k_fib"]

        dIc_bar_dC = (IIIc ** (-1.0 / 3.0))[..., None, None] * (eye3 - (Ic / 3.0)[..., None, None] * Cinv)
        S_iso = a_0 * np.exp(b_0 * (Ic_bar - 3.0))[..., None, None] * dIc_bar_dC
        t = (np.arange(T, dtype=np.float64) + 1.0) * dt_f

        def ply(theta_deg, mult, sigma0, shift_ms):
            th = np.deg2rad(theta_deg)
            ct, st = np.cos(th), np.sin(th)
            f0 = np.stack([ct, st, np.zeros_like(ct)], axis=-1)[:, None, :]
            s0 = np.stack([st, -ct, np.zeros_like(ct)], axis=-1)[:, None, :]
            Cf = np.einsum("...ij,...j->...i", C, f0)
            Cs = np.einsum("...ij,...j->...i", C, s0)
            I4 = np.sum(Cf * f0, axis=-1)
            I6 = np.sum(Cs * s0, axis=-1)
            I8 = np.sum(Cs * f0, axis=-1)

            x4 = I4 - 1.0
            sig4 = 1.0 / (1.0 + np.exp(np.clip(-k * x4, -500.0, 500.0)))
            exp4 = np.exp(b_f * x4 * x4)
            c4 = a_f * sig4 * ((k * (1.0 - sig4) / b_f) * (exp4 - 1.0) + 2.0 * x4 * exp4)

            x6 = I6 - 1.0
            sig6 = 1.0 / (1.0 + np.exp(np.clip(-k * x6, -500.0, 500.0)))
            exp6 = np.exp(b_s * x6 * x6)
            c6 = a_s * sig6 * ((k * (1.0 - sig6) / b_s) * (exp6 - 1.0) + 2.0 * x6 * exp6)

            c8 = a_fs * I8 * np.exp(b_fs * I8 * I8)

            ff = np.einsum("...i,...j->...ij", f0, f0)
            ss = np.einsum("...i,...j->...ij", s0, s0)
            fs_sym = np.einsum("...i,...j->...ij", f0, s0) + np.einsum("...i,...j->...ij", s0, f0)
            S_el = mult[:, None, None, None] * (
                S_iso + c4[..., None, None] * ff + c6[..., None, None] * ss + c8[..., None, None] * fs_sym
            )

            u = t[None, :] - (shift_ms[:, None] * 1e-3)
            act_c = 0.25 * (1.0 + np.tanh((u - 0.160) / 0.012)) * (1.0 - np.tanh((u - 0.484) / 0.012))
            ua = act_c * 5.0 + (1.0 - act_c) * (-30.0)
            uabs = np.abs(ua)
            uplus = np.maximum(ua, 0.0)
            tau = np.empty((B, T), dtype=np.float64)
            tp = np.zeros(B, dtype=np.float64)
            for i in range(T):
                tp = (tp + sigma0 * uplus[:, i] * dt_f) / (1.0 + uabs[:, i] * dt_f)
                tau[:, i] = tp
            S_act, _ = self.active_fiber(tau, f0)
            return S_el + S_act

        w0 = fraction[:, None, None, None]
        S = w0 * ply(p[:, 0], p[:, 2], p[:, 4], p[:, 6]) + (1.0 - w0) * ply(p[:, 1], p[:, 3], p[:, 5], p[:, 7])
        S = S + self.visco_green(p[:, 8][:, None, None, None])
        return np.ascontiguousarray(np.stack([S[..., 0, 0], S[..., 1, 1], S[..., 0, 1]], axis=-1), dtype=np.float64)
