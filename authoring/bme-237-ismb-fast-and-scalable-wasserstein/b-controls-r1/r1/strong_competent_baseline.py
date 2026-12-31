"""Control 4: Strong competent 2-step / myopic classical baseline.

A clean, bug-free, physically valid solver typical of a strong classical attempt:
- Uses Geometry (self.score, self.direction) and exact rank ordering.
- Analytically inverts 2x2 partner barcode bleed (B^{-1} Q_hat).
- Analytically inverts acquisition carryover empirically: H_hat = (L_hat - carry * H_{t-1}) / (1 - carry).
- Fits smooth cosine-basis rank profiles (modes 0..2) with exact Hill + ODE + Gaussian-CDF
  histograms on BOTH detectors, using myopic empirical-deconvolution loss per epoch (not joint
  multi-epoch raw-count likelihood and using 3 cosine modes + simplified early-read approximation).
- Strictly projects outputs onto all physical invariants (bounds, dose/time/rank monotonicity).
"""
import numpy as np
import torch
from .geometry import Geometry


class Transport(Geometry):
    def fit_distance_function(self, data):
        t = int(data["epoch"])
        if t == 0:
            self._init_plate(data)

        # 1. Empirical 2x2 barcode de-bleed
        counts = data["counts"].astype(np.float64)
        totals = np.maximum(counts.sum(axis=-1, keepdims=True), 1.0)
        Q_hat = counts / totals
        bleed = data["bleed"]
        G = self._G
        L_hat = np.empty_like(Q_hat)
        for m in range(G // 2):
            g0, g1 = 2 * m, 2 * m + 1
            b0, b1 = bleed[g0], bleed[g1]
            det = max(1.0 - b0 - b1, 1e-6)
            L_hat[g0] = ((1.0 - b1) * Q_hat[g0] - b0 * Q_hat[g1]) / det
            L_hat[g1] = (-b1 * Q_hat[g0] + (1.0 - b0) * Q_hat[g1]) / det

        # 2. Sequential empirical de-carry
        carry = float(data["carry"])
        if t == 0 or carry == 0.0:
            H_hat = L_hat
        else:
            H_hat = (L_hat - carry * self._H_prev) / max(1.0 - carry, 1e-4)
        H_hat = np.clip(H_hat, 1e-8, 1.0)
        H_hat /= H_hat.sum(axis=-1, keepdims=True)
        self._H_prev = H_hat

        eff_w = totals[..., 0] * ((1.0 - carry) ** 2)
        self._hist.append({
            "pulse": float(data["pulse"]),
            "retain": float(data["retain"]),
            "dt": float(data["dt"]),
            "fraction": float(data["fraction"]),
            "mix": torch.tensor(data["mix"], dtype=torch.float64),
            "H_hat": torch.tensor(H_hat, dtype=torch.float64),
            "eff_w": torch.tensor(eff_w, dtype=torch.float64),
        })

        # 3. Fit myopic 2-step smooth cosine (m=0..2) kinetic model against deconvolved H_hat
        #    using only current epoch (plus weak warm-start anchor to previous theta)
        th_prev = self._thetas.clone().detach()
        th = th_prev.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([th], lr=1.0, max_iter=35, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss, _ = self._loss_myopic(th, th_prev, t)
            loss.backward()
            return loss

        opt.step(closure)
        self._thetas = th.detach()

        with torch.no_grad():
            _, s_end_ord = self._loss_myopic(self._thetas, th_prev, t)
            se_np = s_end_ord.numpy()

        # Map back to original cell order & project onto hard physical constraints
        out = np.zeros((G, 9, self._N), dtype=np.float64)
        for g in range(G):
            sg = np.clip(se_np[g], 0.0, 3.0)
            sg = np.maximum.accumulate(sg, axis=0)
            if t > 0:
                sg = np.maximum(sg, self._prev_ord[g])
            # Enforce rank-order monotonicity of q_ord + s_ord
            qg = self._q_ord_np[g]
            for d in range(9):
                scores = qg + sg[d]
                scores = np.maximum.accumulate(scores)
                sg[d] = np.clip(scores - qg, 0.0, 3.0)
            sg = np.maximum.accumulate(sg, axis=0)
            if t > 0:
                sg = np.maximum(sg, self._prev_ord[g])
            self._prev_ord[g] = sg
            out[g, :, self._orders[g]] = sg.T
        return np.ascontiguousarray(out, dtype=np.float64)

    def _init_plate(self, data):
        G, N, _ = data["x"].shape
        self._G = G
        self._N = N
        self._M = 3  # constant + 2 cosine modes
        self._dose = torch.tensor(data["dose"], dtype=torch.float64)
        r_grid = (np.arange(N) + 0.5) / N
        self._basis = torch.tensor(
            np.stack([np.cos(m * np.pi * r_grid) for m in range(self._M)], axis=0),
            dtype=torch.float64,
        )
        q_np, v_np = self.score, self.direction
        self._orders = [np.lexsort((np.arange(N), q_np[g])) for g in range(G)]
        self._q_ord_np = np.stack([q_np[g, self._orders[g]] for g in range(G)])
        self._q_ord = torch.tensor(self._q_ord_np, dtype=torch.float64)
        rx_b = np.einsum("gnd,gd->gn", data["x"], data["reporter"]) + data["bias"][:, None]
        rv = np.einsum("gnd,gd->gn", v_np, data["reporter"])
        self._rx_ord = torch.tensor(np.stack([rx_b[g, self._orders[g]] for g in range(G)]), dtype=torch.float64)
        self._rv_ord = torch.tensor(np.stack([rv[g, self._orders[g]] for g in range(G)]), dtype=torch.float64)
        self._sigma = torch.tensor(data["sigma"], dtype=torch.float64)
        self._edge = torch.tensor(data["edge"], dtype=torch.float64)
        self._mu0 = torch.tensor([np.log(0.5), np.log(1.0), np.log(1.5), np.log(0.55)], dtype=torch.float64)
        self._thetas = torch.zeros((G, 4, self._M), dtype=torch.float64)
        self._thetas[:, :, 0] = self._mu0[None, :]
        self._hist = []
        self._H_prev = None
        self._prev_ord = np.zeros((G, 9, N), dtype=np.float64)

    def _loss_myopic(self, th, th_prev, cur_t):
        G, N = self._G, self._N
        lp = torch.matmul(th, self._basis)  # (G, 4, N)
        k = torch.exp(lp[:, 0].clamp(-4, 3))[:, None, :]
        C = torch.exp(lp[:, 1].clamp(-4, 4))[:, None, :]
        h = torch.exp(lp[:, 2].clamp(-2, 3))[:, None, :]
        tau = torch.exp(lp[:, 3].clamp(-4, 3))[:, None, :]

        D = torch.zeros_like(self._dose)
        a0 = torch.zeros((G, 9, N), dtype=torch.float64)
        I0 = torch.zeros((G, 9, N), dtype=torch.float64)
        inv_sqrt2 = 1.0 / np.sqrt(2.0)

        # Propagate ODE state to current epoch, evaluate loss only on current deconvolved H_hat
        for u in range(cur_t + 1):
            pk = self._hist[u]
            D = pk["retain"] * D + pk["pulse"] * self._dose
            F = 1.0 / (1.0 + (C / D[None, :, None]) ** h)
            if u == cur_t:
                u_r = pk["fraction"] * pk["dt"]
                Ir = I0 + u_r * F + (a0 - F) * tau * (1.0 - torch.exp(-u_r / tau))
                sr = 3.0 * (1.0 - torch.exp(-k * Ir))
            ex_e = torch.exp(-pk["dt"] / tau)
            a_end = F + (a0 - F) * ex_e
            I_end = I0 + pk["dt"] * F + (a0 - F) * tau * (1.0 - ex_e)
            if u == cur_t:
                s_end_cur = 3.0 * (1.0 - torch.exp(-k * I_end))
            a0, I0 = a_end, I_end

        pk = self._hist[cur_t]
        s_even = sr[:, 0::2, :]
        mu0 = self._q_ord[:, None, :] + s_even
        mu1 = self._rx_ord[:, None, :] + self._rv_ord[:, None, :] * s_even
        c0 = 0.5 * (1.0 + torch.erf(((self._edge[:, 0, None, None, :] - mu0[..., None]) / self._sigma[:, 0, None, None, None]) * inv_sqrt2)).mean(dim=2)
        c1 = 0.5 * (1.0 + torch.erf(((self._edge[:, 1, None, None, :] - mu1[..., None]) / self._sigma[:, 1, None, None, None]) * inv_sqrt2)).mean(dim=2)
        p0 = torch.cat([c0[..., :1], c0[..., 1:] - c0[..., :-1], 1.0 - c0[..., -1:]], dim=-1)
        p1 = torch.cat([c1[..., :1], c1[..., 1:] - c1[..., :-1], 1.0 - c1[..., -1:]], dim=-1)
        H0 = torch.einsum("wd,gdb->gwb", pk["mix"], p0)
        H1 = torch.einsum("wd,gdb->gwb", pk["mix"], p1)
        H_pred = torch.stack([H0, H1], dim=2).clamp(min=1e-12)

        # Cross-entropy against deconvolved H_hat weighted by effective count
        loss_data = -(pk["eff_w"][..., None] * pk["H_hat"] * torch.log(H_pred)).sum()

        # Prior + temporal smoothness anchor to th_prev (myopic filtering instead of joint history)
        diff0 = th[:, :, 0] - self._mu0[None, :]
        reg_prior = 0.5 * (0.5 * (diff0 ** 2).sum() + 30.0 * (th[:, :, 1] ** 2).sum() + 100.0 * (th[:, :, 2] ** 2).sum())
        reg_anchor = 25.0 * ((th - th_prev) ** 2).sum() if cur_t > 0 else 0.0
        return loss_data + reg_prior + reg_anchor, s_end_cur
