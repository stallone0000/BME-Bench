"""Segmented inverse problem. Positions in mm, moments in nA m², fields in pT."""
import numpy as np
import torch
from .field_model import ForwardModel
from ..signal.whitening import get_whitening_matrix


class InverseSolver:
    def __init__(self, r_sensors, axis_mask, noise):
        self.device = device = "cpu"
        r_sensors = torch.as_tensor(r_sensors / 1000, dtype=torch.float64)
        # initialize axis masking for removing non-recorded field components
        if axis_mask is None:
            axis_mask = torch.ones((16, 3), dtype=torch.bool, device=self.device)
        if not isinstance(axis_mask, torch.Tensor):
            axis_mask = torch.tensor(axis_mask, dtype=torch.bool, device=self.device)
        axis_mask = axis_mask.to(torch.bool)
        self.axis_mask = axis_mask
        #assert axis_mask.shape == (16, 3)

        # initialize forward model
        if not isinstance(r_sensors, torch.Tensor):
            r_sensors = torch.tensor(r_sensors, dtype=torch.float32, device=device)
        self.forward_model = ForwardModel(r_sensors, device=device, axis_mask=axis_mask)
        self.noise = noise
        self.whitening_matrix = get_whitening_matrix(noise, eps=1e-12)

    def lead(self, r):
        """(K,2,3) mm -> (K,C,6) pT per nA m², unwhitened."""
        pos = torch.as_tensor(r / 1000, dtype=torch.float64)
        return self.forward_model.forward_linear(pos, as_numpy=True) * 1e-3

    def initialize_parameters(self, r, field_true, rcond=1e-8):
        """Minimum norm initialization for any batch of blocks."""
        F = self.whitening_matrix @ self.lead(r)
        field_for_init = self.whitening_matrix @ field_true.transpose(0, 2, 1)
        F_inv = np.linalg.pinv(F, rcond=rcond)
        return (F_inv @ field_for_init).transpose(0, 2, 1)

    def solve(self, field):
        from scipy.signal import butter, sosfiltfilt
        n, length, channels = field.shape
        W = np.broadcast_to(self.whitening_matrix, (n, channels, channels)).copy()
        C = np.cov(self.noise.T)
        weights = np.ones((n, channels))
        r = np.tile([[0.0, 83.0, 0.0], [0.0, 118.0, 198.0]], (n, 1, 1))
        lo = np.array([[-60.0, 53.0, -50.0], [-70.0, 75.0, 145.0]])
        hi = np.array([[60.0, 115.0, 50.0], [70.0, 170.0, 256.0]])
        tr = lambda x: x.swapaxes(-1, -2)
        d = np.diff(np.eye(n), axis=0)
        prior = np.kron(d.T @ d, np.diag([0.045] * 3 + [0.065] * 3))
        filt = butter(4, 46, fs=250, output="sos")
        data = sosfiltfilt(filt, field, axis=1)
        for it in range(13):
            probes = r + np.concatenate((np.zeros((1, 1, 2, 3)), np.eye(6).reshape(6, 1, 2, 3) * 0.003))
            mats = self.lead(probes.reshape(-1, 2, 3)).reshape(7, n, channels, 6)
            A = W @ mats[0]
            P = np.linalg.pinv(A)
            X = W @ tr(data)
            U = P @ X
            resid = X - A @ U
            J = (W @ ((mats[1:] - mats[0]) / 0.003)).transpose(1, 0, 2, 3)
            J -= A[:, None] @ (P[:, None] @ J)
            jac = (J @ U[:, None]).reshape(n, 6, -1)
            rhs = (jac @ resid.reshape(n, -1, 1)).ravel()
            H = np.zeros((n, 6, n, 6))
            H[np.arange(n), :, np.arange(n)] = jac @ tr(jac)
            factor = 8 if it < 4 else 1
            reg = prior * factor
            step = np.linalg.solve(H.reshape(6 * n, 6 * n) + reg + np.eye(6 * n) * 0.002, rhs - reg @ r.ravel()).reshape(r.shape)
            r = np.clip(r + np.clip(step, -17, 17), lo, hi)
            if it in (3, 6, 9):
                B = self.lead(r)
                for _ in range(5):
                    A = W @ B
                    Q = W - A @ (np.linalg.pinv(A) @ W)
                    err = tr(Q) @ (Q @ tr(field))
                    z = np.max(abs(err), axis=2) / np.sqrt((Q ** 2).sum(1) + 1e-20)
                    bad = np.where((z.max(1) > 6.0) & (weights.sum(1) > channels - 6))[0]
                    if not len(bad):
                        break
                    for i in bad:
                        weights[i, z[i].argmax()] = 0
                        keep = weights[i] > 0
                        W[i] = 0
                        W[i][np.ix_(keep, keep)] = np.linalg.inv(np.linalg.cholesky(C[np.ix_(keep, keep)]))
            if it >= 10 and np.max(abs(step)) < 0.003:
                break
        return r, W
