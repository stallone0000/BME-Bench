import numpy as np
from detector import Response


class CTReconstructor:
    """Paired fan-beam reconstruction using a calibrated response."""
    def __init__(self, data):
        self.data = data
        self.sino_img = data['y']
        self.response = Response(data)
        self.gamma = 1.
        self.eps = 1e-8

    def A(self, f):
        return self.response.project(f)

    def AT(self, g):
        return self.response.backproject(g)

    def apply_data_consistency(self, x, stage):
        """Return updated volume, shifts, offsets, token and guidance."""
        return x, self.response.d, self.response.b, 0, 1.

    def A_cg(self, x):
        """CG system operator: (A^T A + gamma*I)."""
        return self.AT(self.A(x)) + self.gamma * x

    def CG(self, A_fn, b_cg, x, n_inner=10):
        """Conjugate Gradient solver."""
        r = b_cg - A_fn(x)
        p = r
        rs_old = np.vdot(r, r)
        for i in range(n_inner):
            Ap = A_fn(p)
            a = rs_old / np.vdot(p, Ap)
            x += a * p
            r -= a * Ap
            rs_new = np.vdot(r, r)
            if np.sqrt(rs_new) < self.eps:
                break
            p = r + (rs_new / rs_old) * p
            rs_old = rs_new
        return x
