"""Control 4 (strong-competent-baseline #1): full classical Tikhonov/smoothness SENSE
reconstruction + sequential background-drift separation + top-4 box selection + dc-compensated bracketing.
"""

import math
from types import SimpleNamespace
import numpy as np
import torch
from physics import MulticoilMRI, conjugate_gradient


def _dc(x, zf, y, phys, cfg):
    def norm_op(z):
        return z + cfg.gamma * phys.adjoint(phys.forward(z))
    x = conjugate_gradient(norm_op, x + cfg.gamma * zf, x, cfg.cg_iters)
    return phys.replace_measured(x, y)


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.prior = prior
        self.kspace = kspace
        self.maps = maps
        self.mask = mask
        self.boxes = boxes
        self.original = original
        self._pair = None

    def _compute(self):
        H, W = self.prior.shape
        P64 = self.prior.to(torch.complex128)
        maps64 = self.maps.to(torch.complex128).unsqueeze(0)
        mask64 = self.mask.to(torch.float64).expand(H, W).reshape(1, 1, H, W)
        phys64 = MulticoilMRI(maps64, mask64)
        y64 = self.kspace.to(torch.complex128).unsqueeze(0) * mask64
        r_y = y64 - phys64.forward(P64.reshape(1, 1, H, W))

        # Classical full-image regularized SENSE difference solve: min ||A d - r_y||^2 + lam1 ||d||^2 + lam2 ||grad d||^2
        lam1, lam2 = 2.0e-3, 1.5e-2

        def lap(z):
            zp = torch.nn.functional.pad(z, (1, 1, 1, 1), mode="replicate")
            return 4.0 * z - zp[:, :, 1:-1, :-2] - zp[:, :, 1:-1, 2:] - zp[:, :, :-2, 1:-1] - zp[:, :, 2:, 1:-1]

        def op(z):
            return phys64.adjoint(phys64.forward(z)) + lam1 * z + lam2 * lap(z)

        rhs = phys64.adjoint(r_y)
        delta = conjugate_gradient(op, rhs, torch.zeros_like(rhs), n_iter=40, eps=1e-8)[0, 0]

        # Sequential polynomial fit to background outside boxes
        box_list = self.boxes.tolist()
        out_mask = torch.ones((H, W), dtype=torch.bool)
        for l, t, r, b in box_list:
            out_mask[t:b, l:r] = False

        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, dtype=torch.float64),
            torch.linspace(-1, 1, W, dtype=torch.float64),
            indexing="ij",
        )
        basis = [(xx**dx) * (yy**dy) for dy in range(3) for dx in range(3) if dx + dy <= 2]
        B_cols = torch.stack([(b * P64).flatten() for b in basis], dim=1)
        idx_out = out_mask.flatten()
        c_bg = torch.linalg.lstsq(B_cols[idx_out], delta.flatten()[idx_out]).solution
        bg_hat = (B_cols @ c_bg).reshape(H, W)

        # Residual inside boxes projected onto prior phase, select top 4 boxes
        rem = delta - bg_hat
        P_unit = torch.exp(1j * torch.angle(P64))
        patches = []
        energies = []
        for l, t, r, b in box_list:
            a = torch.real(torch.conj(P_unit[t:b, l:r]) * rem[t:b, l:r])
            s_dom = 1.0 if float(a.sum()) >= 0 else -1.0
            a = s_dom * torch.clamp(s_dom * a, min=0.0)
            patches.append(a)
            energies.append(float(torch.linalg.norm(a)))

        active = sorted(np.argsort(energies)[-4:].tolist())
        D_hat = torch.zeros((H, W), dtype=torch.complex128)
        D_boxes = []
        for bi in active:
            l, t, r, b = box_list[bi]
            db = torch.zeros((H, W), dtype=torch.complex128)
            db[t:b, l:r] = patches[bi] * P_unit[t:b, l:r]
            D_hat = D_hat + db
            D_boxes.append(db.to(torch.complex64).reshape(1, 1, H, W))

        T_hat = (P64 + bg_hat + D_hat).to(torch.complex64).reshape(1, 1, H, W)

        # dc-compensated bracketing
        mask4 = self.mask.expand(H, W).reshape(1, 1, H, W)
        phys = MulticoilMRI(self.maps.unsqueeze(0), mask4)
        y = self.kspace.unsqueeze(0) * mask4
        zf = phys.adjoint(y)
        cfg = SimpleNamespace(gamma=12.0, cg_iters=5, epsilon=3.0)

        mid0 = _dc(T_hat, zf, y, phys, cfg)[0, 0].to(torch.complex128)
        eps_fd = 0.25
        Mq = np.zeros((4, 4), dtype=np.float64)
        for k in range(4):
            zp = _dc(T_hat + eps_fd * D_boxes[k], zf, y, phys, cfg)
            zm = _dc(T_hat - eps_fd * D_boxes[k], zf, y, phys, cfg)
            resp = (zp - zm)[0, 0].to(torch.complex128) / (2.0 * eps_fd)
            for j, bi in enumerate(active):
                l, t, r, b = box_list[bi]
                dj = D_hat[t:b, l:r]
                Mq[j, k] = float(torch.real(torch.sum(torch.conj(dj) * resp[t:b, l:r]))) / max(
                    float(torch.sum(torch.abs(dj) ** 2)), 1e-12
                )
        alpha = np.linalg.solve(Mq + 1e-3 * np.eye(4), np.full(4, 0.20))
        d_tot = sum(float(alpha[k]) * D_boxes[k] for k in range(4))
        u_p = (T_hat - d_tot)[0, 0]
        v_p = (T_hat + d_tot)[0, 0]
        self._pair = torch.stack([u_p, v_p])

    def start(self):
        self._compute()
        return self._pair

    def update(self, step, proposal, image, grad):
        return proposal
