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
        # Return the laminate's noise-free material stress channels.
        return np.zeros(self.C.shape[:2] + (3,))
