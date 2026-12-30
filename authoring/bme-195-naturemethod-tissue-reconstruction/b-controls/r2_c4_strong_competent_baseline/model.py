"""Control 4 (Round-2 strong competent baseline denoiser):
Full Round-2 sequential filter implementation:
- Exact GP-LVM panel MAP for R_panel (SelfAttention)
- Exact Binomial + barcode spill mix T + carry memory likelihoods on all 3 passes
- Exact optical fringe likelihood (T @ [cos, sin], scatter) on all 3 passes
- Exact OLS scan shear H_j and inverse H_j^-1 on all 3 passes
- Exact 3-pass (R, U, W) linear weighted least-squares recovery
- Exact 1->0 reverse-diffusion inversion for F
BUT uses sequential per-pass optimization with fixed OLS shears & myopic aiming
(no joint multi-pass coupled (R, U, W, theta1..3, V, reservoir) MAP optimization).
"""
import math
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
        self.focus = float(data["focus"])
        self.nm = NoiseModel(8)
        s0, t1 = torch.tensor([[0]]), torch.tensor([[1]])
        self.a01 = float((self.nm.get_alpha_pos_ts(s0, t1) * self.nm.get_sigma_pos_sq_ratio(s0, t1)).item())
        self.b01 = float(self.nm.get_positions_prefactor(s0, t1).item())
        self.grid = torch.linspace(-0.6, 0.6, 24, dtype=torch.float64)
        self.Phi_g = _phi_t(self.grid)
        self.iu = torch.triu_indices(self.Q, self.Q, offset=1)

        self.r_panel = None
        self.th1 = None
        self.th2 = None
        self.th3 = None
        self.b_hat = None
        self.c_hat = None
        self.d_hat = None
        self.lv = None
        self.M1 = None
        self.M2 = None
        self.r_final = None

    def _pair_signal(self, Y, e, cap):
        rate = float(cap["rate"])
        rad = float(cap["radius"])
        d = Y.unsqueeze(1) - Y.unsqueeze(0)
        d2 = (d * d).sum(-1)
        S = rate * (e.unsqueeze(1) * e.unsqueeze(0)) * torch.exp(-d2 / (2.0 * rad * rad))
        return S - torch.diag(torch.diag(S))

    def _cap_and_fringe_nll(self, Y, e, cap, prev_M=None):
        c_u = torch.tensor(cap["count"][self.iu[0].numpy(), self.iu[1].numpy()], dtype=torch.float64)
        n_bins = float(cap["bins"])
        amb = float(cap["ambient"])
        carry = float(cap["carry"])
        T = torch.tensor(cap["mix"], dtype=torch.float64)
        S = self._pair_signal(Y, e, cap)
        M_cur = S if prev_M is None else S + carry * prev_M
        lam = amb + T @ M_cur @ T.T
        lam_u = lam[self.iu[0], self.iu[1]].clamp(min=1e-12)
        q_u = lam_u / n_bins
        p_u = (-torch.expm1(-q_u)).clamp(min=1e-12)
        nll_c = -(c_u * torch.log(p_u) - (n_bins - c_u) * q_u).sum()

        # Optical fringe Gaussian likelihood
        axis = torch.tensor(cap["axis"], dtype=torch.float64)
        fringe = torch.tensor(cap["fringe"], dtype=torch.float64)
        period = float(cap["period"])
        scatter = float(cap["scatter"])
        phase = (2.0 * math.pi / period) * (Y * axis).sum(dim=1)
        Z = torch.stack([torch.cos(phase), torch.sin(phase)], dim=1)
        pred_f = T @ Z
        nll_f = 0.5 * ((fringe - pred_f) ** 2).sum() / (scatter * scatter)
        return nll_c + nll_f, M_cur

    def _solve_broad(self, cap1):
        scan1 = torch.tensor(cap1["scan"], dtype=torch.float64)
        self.th1 = torch.linalg.lstsq(self.Phi_g, scan1).solution.T
        R_fix = torch.tensor(self.r_panel, dtype=torch.float64)
        eff1 = torch.tensor(cap1["efficiency"], dtype=torch.float64)
        sigma = float(cap1["slip"])

        B_var = _apply_shear_t(R_fix, self.th1).detach().clone().requires_grad_(True)
        lv_var = torch.zeros(self.Q, dtype=torch.float64, requires_grad=True)

        # Stage 1: proximity-only warm start (avoids optical fringe cycle slips)
        opt1 = torch.optim.LBFGS([B_var, lv_var], lr=1.0, max_iter=35, history_size=15, line_search_fn="strong_wolfe")
        c_u = torch.tensor(cap1["count"][self.iu[0].numpy(), self.iu[1].numpy()], dtype=torch.float64)
        n_bins = float(cap1["bins"])
        amb = float(cap1["ambient"])
        T = torch.tensor(cap1["mix"], dtype=torch.float64)

        def closure1():
            opt1.zero_grad()
            U_c = _inv_shear_t(B_var, self.th1) - R_fix
            e1 = eff1 * torch.exp(lv_var) * 0.85
            S = self._pair_signal(B_var, e1, cap1)
            lam_u = (amb + T @ S @ T.T)[self.iu[0], self.iu[1]].clamp(min=1e-12)
            q_u = lam_u / n_bins
            p_u = (-torch.expm1(-q_u)).clamp(min=1e-12)
            nll_c = -(c_u * torch.log(p_u) - (n_bins - c_u) * q_u).sum()
            loss = 0.5 * (U_c * U_c).sum() / (sigma * sigma) + 0.5 * (lv_var * lv_var).sum() / (0.28 ** 2) + nll_c
            loss.backward()
            return loss

        opt1.step(closure1)

        # Stage 2: refine with proximity + optical fringe
        opt2 = torch.optim.LBFGS([B_var, lv_var], lr=1.0, max_iter=35, history_size=15, line_search_fn="strong_wolfe")

        def closure2():
            opt2.zero_grad()
            U_c = _inv_shear_t(B_var, self.th1) - R_fix
            e1 = eff1 * torch.exp(lv_var) * 0.85
            nll, _ = self._cap_and_fringe_nll(B_var, e1, cap1, prev_M=None)
            loss = 0.5 * (U_c * U_c).sum() / (sigma * sigma) + 0.5 * (lv_var * lv_var).sum() / (0.28 ** 2) + nll
            loss.backward()
            return loss

        opt2.step(closure2)
        self.b_hat = B_var.detach().numpy().copy()
        self.lv = lv_var.detach().clone()
        with torch.no_grad():
            e1 = eff1 * torch.exp(self.lv) * 0.85
            self.M1 = self._pair_signal(B_var.detach(), e1, cap1)

    def _solve_narrow(self, cap2):
        scan2 = torch.tensor(cap2["scan"], dtype=torch.float64)
        self.th2 = torch.linalg.lstsq(self.Phi_g, scan2).solution.T
        R_fix = torch.tensor(self.r_panel, dtype=torch.float64)
        B_fix = torch.tensor(self.b_hat, dtype=torch.float64)
        eff2 = torch.tensor(cap2["efficiency"], dtype=torch.float64)
        sigma = float(cap2["slip"])
        recoil = float(cap2["recoil"])

        x1 = _inv_shear_t(B_fix, self.th1)
        U_est = x1 - R_fix
        C_prior = R_fix - recoil * U_est
        C_var = _apply_shear_t(C_prior, self.th2).detach().clone().requires_grad_(True)
        lv_var = self.lv.detach().clone().requires_grad_(True)
        # Prior std on x2 = R - k*U + W given x1, R_panel: W has std 0.032, plus R_panel uncertainty
        prior_var = 0.032 ** 2 + (1.0 + recoil) ** 2 * (0.025 ** 2)

        opt1 = torch.optim.LBFGS([C_var, lv_var], lr=1.0, max_iter=35, history_size=15, line_search_fn="strong_wolfe")
        c_u = torch.tensor(cap2["count"][self.iu[0].numpy(), self.iu[1].numpy()], dtype=torch.float64)
        n_bins = float(cap2["bins"])
        amb = float(cap2["ambient"])
        carry = float(cap2["carry"])
        T = torch.tensor(cap2["mix"], dtype=torch.float64)

        def closure1():
            opt1.zero_grad()
            x2 = _inv_shear_t(C_var, self.th2)
            e2 = eff2 * torch.exp(lv_var) * 0.55
            S = self._pair_signal(C_var, e2, cap2)
            M2 = S + carry * self.M1
            lam_u = (amb + T @ M2 @ T.T)[self.iu[0], self.iu[1]].clamp(min=1e-12)
            q_u = lam_u / n_bins
            p_u = (-torch.expm1(-q_u)).clamp(min=1e-12)
            nll_c = -(c_u * torch.log(p_u) - (n_bins - c_u) * q_u).sum()
            loss = 0.5 * ((x2 - C_prior) ** 2).sum() / prior_var + 0.5 * (lv_var * lv_var).sum() / (0.28 ** 2) + nll_c
            loss.backward()
            return loss

        opt1.step(closure1)

        opt2 = torch.optim.LBFGS([C_var, lv_var], lr=1.0, max_iter=35, history_size=15, line_search_fn="strong_wolfe")

        def closure2():
            opt2.zero_grad()
            x2 = _inv_shear_t(C_var, self.th2)
            e2 = eff2 * torch.exp(lv_var) * 0.55
            nll, _ = self._cap_and_fringe_nll(C_var, e2, cap2, prev_M=self.M1)
            loss = 0.5 * ((x2 - C_prior) ** 2).sum() / prior_var + 0.5 * (lv_var * lv_var).sum() / (0.28 ** 2) + nll
            loss.backward()
            return loss

        opt2.step(closure2)
        self.c_hat = C_var.detach().numpy().copy()
        self.lv = lv_var.detach().clone()
        with torch.no_grad():
            e2 = eff2 * torch.exp(self.lv) * 0.55
            self.M2 = self._pair_signal(C_var.detach(), e2, cap2) + carry * self.M1

    def _solve_recovery(self, cap3):
        scan3 = torch.tensor(cap3["scan"], dtype=torch.float64)
        self.th3 = torch.linalg.lstsq(self.Phi_g, scan3).solution.T
        R_fix = torch.tensor(self.r_panel, dtype=torch.float64)
        B_fix = torch.tensor(self.b_hat, dtype=torch.float64)
        C_fix = torch.tensor(self.c_hat, dtype=torch.float64)
        eff3 = torch.tensor(cap3["efficiency"], dtype=torch.float64)
        recoil = float(cap3["recoil"])

        x1 = _inv_shear_t(B_fix, self.th1)
        x2 = _inv_shear_t(C_fix, self.th2)
        U_est = x1 - R_fix
        W_est = x2 - R_fix + recoil * U_est
        D_prior = R_fix + 0.40 * U_est - 1.25 * W_est
        D_var = _apply_shear_t(D_prior, self.th3).detach().clone().requires_grad_(True)
        lv_var = self.lv.detach().clone().requires_grad_(True)
        prior_var = 0.04 ** 2

        opt1 = torch.optim.LBFGS([D_var, lv_var], lr=1.0, max_iter=30, history_size=15, line_search_fn="strong_wolfe")
        c_u = torch.tensor(cap3["count"][self.iu[0].numpy(), self.iu[1].numpy()], dtype=torch.float64)
        n_bins = float(cap3["bins"])
        amb = float(cap3["ambient"])
        carry = float(cap3["carry"])
        T = torch.tensor(cap3["mix"], dtype=torch.float64)

        def closure1():
            opt1.zero_grad()
            x3 = _inv_shear_t(D_var, self.th3)
            e3 = eff3 * torch.exp(lv_var) * 0.34
            S = self._pair_signal(D_var, e3, cap3)
            M3 = S + carry * self.M2
            lam_u = (amb + T @ M3 @ T.T)[self.iu[0], self.iu[1]].clamp(min=1e-12)
            q_u = lam_u / n_bins
            p_u = (-torch.expm1(-q_u)).clamp(min=1e-12)
            nll_c = -(c_u * torch.log(p_u) - (n_bins - c_u) * q_u).sum()
            loss = 0.5 * ((x3 - D_prior) ** 2).sum() / prior_var + 0.5 * (lv_var * lv_var).sum() / (0.28 ** 2) + nll_c
            loss.backward()
            return loss

        opt1.step(closure1)

        opt2 = torch.optim.LBFGS([D_var, lv_var], lr=1.0, max_iter=35, history_size=15, line_search_fn="strong_wolfe")

        def closure2():
            opt2.zero_grad()
            x3 = _inv_shear_t(D_var, self.th3)
            e3 = eff3 * torch.exp(lv_var) * 0.34
            nll, _ = self._cap_and_fringe_nll(D_var, e3, cap3, prev_M=self.M2)
            loss = 0.5 * ((x3 - D_prior) ** 2).sum() / prior_var + 0.5 * (lv_var * lv_var).sum() / (0.28 ** 2) + nll
            loss.backward()
            return loss

        opt2.step(closure2)
        self.d_hat = D_var.detach().numpy().copy()

        # Exact linear elimination of (U, W) from x1 = R + U, x2 = R - kU + W, x3 = R + 0.4U - 1.25W
        # 1.25 * x2 + x3 = 2.25 * R + (0.4 - 1.25 * k) * U
        # Multiply x1 by (1.25 * k - 0.4) and add:
        # (1.25 * k - 0.4) * x1 + 1.25 * x2 + x3 = (1.85 + 1.25 * k) * R
        with torch.no_grad():
            x3 = _inv_shear_t(D_var.detach(), self.th3)
            c1 = 1.25 * recoil - 0.40
            c2 = 1.25
            c3 = 1.0
            denom = c1 + c2 + c3
            self.r_final = ((c1 * x1 + c2 * x2 + c3 * x3) / denom).numpy().copy()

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
        if self.r_final is None:
            self._solve_recovery(frame.captures[2])
        y1 = frame.positions[0, self.M :].detach().numpy()
        p1 = self.origin + (self.r_final - self.origin - self.a01 * (y1 - self.origin)) / self.b01
        return np.clip(p1, -1.0, 1.0)
