"""Control 3: Decoupled/static-rank solver (exact ODE/carry/bleed, constant params per gate)."""
import numpy as np
import torch
from .geometry import Geometry


class Transport(Geometry):
    def fit_distance_function(self, data):
        t = int(data["epoch"])
        if t == 0:
            self._init_plate(data)

        self._hist.append({
            "pulse": float(data["pulse"]),
            "retain": float(data["retain"]),
            "dt": float(data["dt"]),
            "fraction": float(data["fraction"]),
            "mix": torch.tensor(data["mix"], dtype=torch.float64),
            "carry": float(data["carry"]),
            "bleed": torch.tensor(data["bleed"], dtype=torch.float64),
            "counts": torch.tensor(data["counts"], dtype=torch.float64),
        })

        th = self._thetas.clone().detach().requires_grad_(True)
        opt = torch.optim.LBFGS([th], lr=1.0, max_iter=30, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss, _ = self._forward(th, t + 1)
            loss.backward()
            return loss

        opt.step(closure)
        self._thetas = th.detach()
        with torch.no_grad():
            _, se = self._forward(self._thetas, t + 1)
            out = se.numpy()

        out = np.clip(out, 0.0, 3.0)
        if t > 0:
            out = np.maximum(out, self._prev_s)
        out = np.maximum.accumulate(out, axis=1)
        self._prev_s = out
        return np.ascontiguousarray(out, dtype=np.float64)

    def _init_plate(self, data):
        G, N, _ = data["x"].shape
        self._G = G
        self._N = N
        self._dose = torch.tensor(data["dose"], dtype=torch.float64)
        self._q = torch.tensor(self.score, dtype=torch.float64)
        rx_b = np.einsum("gnd,gd->gn", data["x"], data["reporter"]) + data["bias"][:, None]
        rv = np.einsum("gnd,gd->gn", self.direction, data["reporter"])
        self._rx = torch.tensor(rx_b, dtype=torch.float64)
        self._rv = torch.tensor(rv, dtype=torch.float64)
        self._sigma = torch.tensor(data["sigma"], dtype=torch.float64)
        self._edge = torch.tensor(data["edge"], dtype=torch.float64)
        self._partner = torch.tensor([g + 1 if g % 2 == 0 else g - 1 for g in range(G)], dtype=torch.long)
        self._mu0 = torch.tensor([np.log(0.5), np.log(1.0), np.log(1.5), np.log(0.55)], dtype=torch.float64)
        # Only constant mode per gate (no rank variation!)
        self._thetas = self._mu0[None, :].repeat(G, 1).clone()
        self._hist = []
        self._prev_s = np.zeros((G, len(data["dose"]), N), dtype=np.float64)

    def _forward(self, th, T_len):
        G, N = self._G, self._N
        k = torch.exp(th[:, 0].clamp(-4, 3))[:, None, None]
        C = torch.exp(th[:, 1].clamp(-4, 4))[:, None, None]
        h = torch.exp(th[:, 2].clamp(-2, 3))[:, None, None]
        tau = torch.exp(th[:, 3].clamp(-4, 3))[:, None, None]

        D = torch.zeros_like(self._dose)
        a0 = torch.zeros((G, 9, N), dtype=torch.float64)
        I0 = torch.zeros((G, 9, N), dtype=torch.float64)
        nll = torch.tensor(0.0, dtype=torch.float64)
        H_prev = None
        s_end_last = None
        inv_sqrt2 = 1.0 / np.sqrt(2.0)

        for u in range(T_len):
            pk = self._hist[u]
            D = pk["retain"] * D + pk["pulse"] * self._dose
            F = 1.0 / (1.0 + (C / D[None, :, None]) ** h)
            u_r = pk["fraction"] * pk["dt"]
            Ir = I0 + u_r * F + (a0 - F) * tau * (1.0 - torch.exp(-u_r / tau))
            sr = 3.0 * (1.0 - torch.exp(-k * Ir))

            ex_e = torch.exp(-pk["dt"] / tau)
            a_end = F + (a0 - F) * ex_e
            I_end = I0 + pk["dt"] * F + (a0 - F) * tau * (1.0 - ex_e)
            if u == T_len - 1:
                s_end_last = 3.0 * (1.0 - torch.exp(-k * I_end))
            a0, I0 = a_end, I_end

            s_even = sr[:, 0::2, :]
            mu0 = self._q[:, None, :] + s_even
            mu1 = self._rx[:, None, :] + self._rv[:, None, :] * s_even
            c0 = 0.5 * (1.0 + torch.erf(((self._edge[:, 0, None, None, :] - mu0[..., None]) / self._sigma[:, 0, None, None, None]) * inv_sqrt2)).mean(dim=2)
            c1 = 0.5 * (1.0 + torch.erf(((self._edge[:, 1, None, None, :] - mu1[..., None]) / self._sigma[:, 1, None, None, None]) * inv_sqrt2)).mean(dim=2)
            p0 = torch.cat([c0[..., :1], c0[..., 1:] - c0[..., :-1], 1.0 - c0[..., -1:]], dim=-1)
            p1 = torch.cat([c1[..., :1], c1[..., 1:] - c1[..., :-1], 1.0 - c1[..., -1:]], dim=-1)
            H0 = torch.einsum("wd,gdb->gwb", pk["mix"], p0)
            H1 = torch.einsum("wd,gdb->gwb", pk["mix"], p1)
            H_u = torch.stack([H0, H1], dim=2)
            L_u = H_u if (u == 0 or pk["carry"] == 0.0) else ((1.0 - pk["carry"]) * H_u + pk["carry"] * H_prev)
            H_prev = H_u
            b = pk["bleed"][:, None, None, None]
            Q_u = (1.0 - b) * L_u + b * L_u[self._partner]
            nll = nll - (pk["counts"] * torch.log(Q_u.clamp(min=1e-12))).sum()

        reg = 0.25 * ((th - self._mu0[None, :]) ** 2).sum()
        return nll + reg, s_end_last
