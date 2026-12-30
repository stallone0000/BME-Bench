"""Strong competent baseline denoiser: exact panel GP-LVM, exact Binomial+mix likelihoods,
exact 1->0 reverse-diffusion inversion, exact recoil cancellation — BUT sequential/decoupled
passes with OLS scan shears (no joint cross-pass R/U/theta1/theta2/V/depletion MAP).
"""
import numpy as np
import torch
from torch import nn
from models.sampling import NoiseModel
from models.self_attention import SelfAttention


def _phi_t(v):
    return torch.stack(
        [torch.ones_like(v), torch.sin(6.0 * v), torch.cos(6.0 * v), torch.sin(12.0 * v)],
        dim=-1,
    )


def _apply_shear_t(xy, theta):
    xp = xy[:, 0] + _phi_t(xy[:, 1]) @ theta[0]
    yp = xy[:, 1] + _phi_t(xp) @ theta[1]
    return torch.stack([xp, yp], dim=-1)


def _inv_shear_t(xy, theta):
    y = xy[:, 1] - _phi_t(xy[:, 0]) @ theta[1]
    x = xy[:, 0] - _phi_t(y) @ theta[0]
    return torch.stack([x, y], dim=-1)


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.self_attn = SelfAttention(data)
        self.origin = data["anchor"].mean(axis=0).astype(np.float64)
        self.M = len(data["anchor"])
        self.Q = len(data["x"]) - self.M
        self.nm = NoiseModel(8)
        s0 = torch.tensor([[0]])
        t1 = torch.tensor([[1]])
        self.a01 = float((self.nm.get_alpha_pos_ts(s0, t1) * self.nm.get_sigma_pos_sq_ratio(s0, t1)).item())
        self.b01 = float(self.nm.get_positions_prefactor(s0, t1).item())
        self.grid = torch.linspace(-0.6, 0.6, 24, dtype=torch.float64)
        self.Phi_g = _phi_t(self.grid)
        self.iu = torch.triu_indices(self.Q, self.Q, offset=1)

        self.r_panel = None
        self.b_hat = None
        self.th1_ols = None
        self.lv1 = None
        self.c_hat = None
        self.r_final = None

    def _cap_nll(self, Y, e, cap):
        c_u = torch.tensor(cap["count"][self.iu[0].numpy(), self.iu[1].numpy()], dtype=torch.float64)
        n_bins = float(cap["bins"])
        rate = float(cap["rate"])
        amb = float(cap["ambient"])
        rad = float(cap["radius"])
        T = torch.tensor(cap["mix"], dtype=torch.float64)
        d = Y.unsqueeze(1) - Y.unsqueeze(0)
        d2 = (d * d).sum(-1)
        S = rate * (e.unsqueeze(1) * e.unsqueeze(0)) * torch.exp(-d2 / (2.0 * rad * rad))
        S = S - torch.diag(torch.diag(S))
        lam = amb + T @ S @ T.T
        lam_u = lam[self.iu[0], self.iu[1]].clamp(min=1e-12)
        q_u = lam_u / n_bins
        p_u = (-torch.expm1(-q_u)).clamp(min=1e-12)
        return -(c_u * torch.log(p_u) - (n_bins - c_u) * q_u).sum()

    def _solve_broad(self, cap):
        scan1 = torch.tensor(cap["scan"], dtype=torch.float64)
        self.th1_ols = torch.linalg.lstsq(self.Phi_g, scan1).solution.T
        R_fix = torch.tensor(self.r_panel, dtype=torch.float64)
        eff1 = torch.tensor(cap["efficiency"], dtype=torch.float64)
        sigma = float(cap["slip"])

        B_var = _apply_shear_t(R_fix, self.th1_ols).detach().clone().requires_grad_(True)
        lv_var = torch.zeros(self.Q, dtype=torch.float64, requires_grad=True)

        opt = torch.optim.LBFGS([B_var, lv_var], lr=1.0, max_iter=60, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            U_c = _inv_shear_t(B_var, self.th1_ols) - R_fix
            e1 = eff1 * torch.exp(lv_var) * 0.85
            loss = (
                0.5 * (U_c * U_c).sum() / (sigma * sigma)
                + 0.5 * (lv_var * lv_var).sum() / (0.28 ** 2)
                + self._cap_nll(B_var, e1, cap)
            )
            loss.backward()
            return loss

        opt.step(closure)
        self.b_hat = B_var.detach().numpy().copy()
        self.lv1 = lv_var.detach().clone()

    def _solve_narrow(self, cap2):
        scan2 = torch.tensor(cap2["scan"], dtype=torch.float64)
        th2_ols = torch.linalg.lstsq(self.Phi_g, scan2).solution.T
        R_fix = torch.tensor(self.r_panel, dtype=torch.float64)
        B_fix = torch.tensor(self.b_hat, dtype=torch.float64)
        eff2 = torch.tensor(cap2["efficiency"], dtype=torch.float64)
        sigma = float(cap2["slip"])
        recoil = float(cap2["recoil"])

        x1 = _inv_shear_t(B_fix, self.th1_ols)
        U_est = x1 - R_fix
        C_var = _apply_shear_t(R_fix - recoil * U_est, th2_ols).detach().clone().requires_grad_(True)
        lv2_var = self.lv1.detach().clone().requires_grad_(True)

        opt = torch.optim.LBFGS([C_var, lv2_var], lr=1.0, max_iter=60, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            x2 = _inv_shear_t(C_var, th2_ols)
            Uc = (R_fix - x2) / recoil
            e2 = eff2 * torch.exp(lv2_var) * 0.55
            loss = (
                0.5 * ((Uc - U_est) ** 2).sum() / (0.25 * sigma * sigma)
                + 0.5 * (lv2_var * lv2_var).sum() / (0.28 ** 2)
                + self._cap_nll(C_var, e2, cap2)
            )
            loss.backward()
            return loss

        opt.step(closure)
        self.c_hat = C_var.detach().numpy().copy()
        with torch.no_grad():
            x2 = _inv_shear_t(C_var.detach(), th2_ols)
            self.r_final = ((recoil * x1 + x2) / (1.0 + recoil)).numpy().copy()

    def forward(self, frame):
        t = frame.t
        if t == 8:
            self.r_panel = self.self_attn.encode(frame.node_features)
            return np.clip(self.r_panel, -1.0, 1.0)
        if t in (7, 6, 5):
            if self.b_hat is None:
                self._solve_broad(frame.captures[0])
            return np.clip(self.b_hat, -1.0, 1.0)
        if t in (4, 3, 2):
            if self.c_hat is None:
                self._solve_narrow(frame.captures[1])
            return np.clip(self.c_hat, -1.0, 1.0)
        # t == 1: exact 1->0 reverse-diffusion inversion
        y1 = frame.positions[0, self.M :].detach().numpy()
        p1 = self.origin + (self.r_final - self.origin - self.a01 * (y1 - self.origin)) / self.b01
        return np.clip(p1, -1.0, 1.0)
