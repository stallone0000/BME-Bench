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
        import scipy.optimize as spo
        K, N, C = field.shape
        W = self.whitening_matrix
        yw = field.reshape(K * N, C) @ W.T
        Ck = (yw.T @ yw) / (K * N)
        ev, U = np.linalg.eigh(Ck)
        top = min(8, C)
        V = U[:, -top:] * np.sqrt(np.maximum(ev[-top:], 0.0))[None, :]
        rs_m = self.forward_model.r_sensors.detach().cpu().numpy()
        mask_flat = self.axis_mask.detach().cpu().numpy().ravel()
        eye3 = np.eye(3, dtype=np.float64)[None, None, :, :]

        def fast_lead(r6):
            rd = r6.reshape(2, 3) * 1e-3
            diff = rs_m[:, None, :] - rd[None, :, :]
            dist = np.linalg.norm(diff, axis=-1, keepdims=True)
            r_hat = diff / dist
            outer = r_hat[..., :, None] * r_hat[..., None, :]
            A = 1e-4 * (3.0 * outer - eye3) / (dist[..., None] ** 3)
            return A.transpose(0, 2, 1, 3).reshape(48, 6)[mask_flat]

        def loss(r6):
            Q, _ = np.linalg.qr(W @ fast_lead(r6), mode="reduced")
            p = Q.T @ V
            return -float(np.sum(p * p))

        bounds = [(-60.0, 60.0), (53.0, 115.0), (-50.0, 50.0), (-70.0, 70.0), (75.0, 170.0), (145.0, 256.0)]
        res = spo.minimize(loss, np.array([0.0, 82.0, 0.0, 0.0, 115.0, 190.0]), method="L-BFGS-B", bounds=bounds, options={"maxiter": 40})
        r = np.tile(res.x.reshape(1, 2, 3), (K, 1, 1)).astype(np.float64)
        return r, None
