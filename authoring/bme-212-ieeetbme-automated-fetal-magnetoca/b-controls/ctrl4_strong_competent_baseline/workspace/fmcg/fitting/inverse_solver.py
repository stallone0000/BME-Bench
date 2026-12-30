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
        import scipy.signal as sps

        K, N, C = field.shape
        T = K * N
        W = self.whitening_matrix
        y = field.reshape(T, C).copy()
        y_med = sps.medfilt(y, kernel_size=(5, 1))
        diff_y = y - y_med
        mad = np.maximum(1.4826 * np.median(np.abs(diff_y), axis=0), 1e-6)
        y = np.where(np.abs(diff_y) > 6.0 * mad[None, :], y_med, y)

        yw = (y @ W.T).reshape(K, N, C)
        V_list = []
        for k in range(K):
            Ck = (yw[k].T @ yw[k]) / N
            ev, U = np.linalg.eigh(Ck)
            top = min(8, C)
            V_list.append(U[:, -top:] * np.sqrt(np.maximum(ev[-top:], 0.0))[None, :])
        Ct = sum(V @ V.T for V in V_list) / K
        ev, U = np.linalg.eigh(Ct)
        top = min(8, C)
        V_tot = U[:, -top:] * np.sqrt(np.maximum(ev[-top:], 0.0))[None, :]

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

        def loss(r6, V):
            Q, _ = np.linalg.qr(W @ fast_lead(r6), mode="reduced")
            p = Q.T @ V
            return -float(np.sum(p * p))

        bounds = [(-60.0, 60.0), (53.0, 115.0), (-50.0, 50.0), (-70.0, 70.0), (75.0, 170.0), (145.0, 256.0)]
        starts = [
            np.array([0.0, 82.0, 0.0, 0.0, 115.0, 190.0]),
            np.array([-30.0, 75.0, -20.0, 35.0, 105.0, 175.0]),
            np.array([30.0, 95.0, 20.0, -35.0, 140.0, 225.0]),
        ]
        best_x, best_val = starts[0], 1e30
        for x0 in starts:
            res = spo.minimize(loss, x0, args=(V_tot,), method="L-BFGS-B", bounds=bounds, options={"maxiter": 60, "ftol": 1e-12})
            if res.fun < best_val:
                best_val, best_x = res.fun, res.x

        r_est = np.zeros((K, 6), dtype=np.float64)
        prev = best_x.copy()
        for k in range(K):
            rk = spo.minimize(loss, prev, args=(V_list[k],), method="L-BFGS-B", bounds=bounds, options={"maxiter": 50, "ftol": 1e-12})
            r_est[k] = rk.x
            prev = rk.x
        return np.ascontiguousarray(r_est.reshape(K, 2, 3), dtype=np.float64), y.reshape(K, N, C)
