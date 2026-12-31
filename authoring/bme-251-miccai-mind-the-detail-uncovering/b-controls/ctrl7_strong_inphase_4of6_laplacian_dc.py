"""Control 7 (strong-competent-baseline #4): joint polynomial B + in-phase real box D +
4-of-6 active-box selection + 1st-order Laplacian smoothness + dc-compensated bracketing
(standard non-parametric regularized SENSE + counterfactual bracketing).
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

    def start(self):
        H, W = self.prior.shape
        P64 = self.prior.to(torch.complex128)
        maps64 = self.maps.to(torch.complex128).unsqueeze(0)
        mask64 = self.mask.to(torch.float64).expand(H, W).reshape(1, 1, H, W)
        phys64 = MulticoilMRI(maps64, mask64)
        y64 = self.kspace.to(torch.complex128).unsqueeze(0) * mask64
        r_y = y64 - phys64.forward(P64.reshape(1, 1, H, W))

        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, H, dtype=torch.float64),
            torch.linspace(-1, 1, W, dtype=torch.float64),
            indexing="ij",
        )
        basis = [(xx**dx) * (yy**dy) for dy in range(4) for dx in range(4) if dx + dy <= 3]
        Q_mat, _ = torch.linalg.qr(torch.stack([(b * P64).flatten() for b in basis], dim=1), mode="reduced")
        M = Q_mat.shape[1]
        P_unit = torch.exp(1j * torch.angle(P64))
        box_list = self.boxes.tolist()

        def lap(a):
            ap = torch.nn.functional.pad(a, (1, 1, 1, 1), mode="constant", value=0.0)
            return 4.0 * a - ap[:, 1:-1, :-2] - ap[:, 1:-1, 2:] - ap[:, :-2, 1:-1] - ap[:, 2:, 1:-1]

        def solve_j(act, lam_d, lam_g, n_cg=75):
            na = len(act)
            def fwd(c, a):
                img = (Q_mat @ c).reshape(H, W)
                for i, bi in enumerate(act):
                    l, t, r, b = box_list[bi]
                    img[t:b, l:r] = img[t:b, l:r] + a[i] * P_unit[t:b, l:r]
                return phys64.forward(img.reshape(1, 1, H, W))
            def adj(k):
                ai = phys64.adjoint(k)[0, 0]
                gc = Q_mat.conj().T @ ai.flatten()
                ga = torch.zeros((na, 15, 15), dtype=torch.float64)
                for i, bi in enumerate(act):
                    l, t, r, b = box_list[bi]
                    ga[i] = torch.real(torch.conj(P_unit[t:b, l:r]) * ai[t:b, l:r])
                return gc, ga
            def mv(c, a):
                gc, ga = adj(fwd(c, a))
                return gc + 2e-4 * c, ga + lam_d * a + lam_g * lap(a)
            bc, ba = adj(r_y)
            c = torch.zeros(M, dtype=torch.complex128)
            a = torch.zeros((na, 15, 15), dtype=torch.float64)
            rc, ra = bc.clone(), ba.clone()
            pc, pa = rc.clone(), ra.clone()
            rs = (torch.vdot(rc, rc).real + torch.sum(ra * ra)).item()
            for _ in range(n_cg):
                if rs < 1e-18:
                    break
                Apc, Apa = mv(pc, pa)
                den = (torch.vdot(pc, Apc).real + torch.sum(pa * Apa)).item()
                if den <= 1e-18:
                    break
                al = rs / den
                c = c + al * pc
                a = a + al * pa
                rc = rc - al * Apc
                ra = ra - al * Apa
                rs2 = (torch.vdot(rc, rc).real + torch.sum(ra * ra)).item()
                pc = rc + (rs2 / rs) * pc
                pa = ra + (rs2 / rs) * pa
                rs = rs2
            return c, a

        c6, a6 = solve_j(list(range(6)), 4e-4, 4e-3, 55)
        act = sorted(np.argsort([float(torch.linalg.norm(a6[i])) for i in range(6)])[-4:].tolist())
        c4, a4 = solve_j(act, 2e-4, 4e-3, 85)
        bg = (Q_mat @ c4).reshape(H, W)
        D_hat = torch.zeros((H, W), dtype=torch.complex128)
        D_boxes = []
        for i, bi in enumerate(act):
            l, t, r, b = box_list[bi]
            s_dom = 1.0 if float(a4[i].sum()) >= 0 else -1.0
            db = torch.zeros((H, W), dtype=torch.complex128)
            db[t:b, l:r] = (s_dom * torch.clamp(s_dom * a4[i], min=0.0)) * P_unit[t:b, l:r]
            D_hat = D_hat + db
            D_boxes.append(db.to(torch.complex64).reshape(1, 1, H, W))
        T_hat = (P64 + bg + D_hat).to(torch.complex64).reshape(1, 1, H, W)

        mask4 = self.mask.expand(H, W).reshape(1, 1, H, W)
        phys = MulticoilMRI(self.maps.unsqueeze(0), mask4)
        y = self.kspace.unsqueeze(0) * mask4
        zf = phys.adjoint(y)
        cfg = SimpleNamespace(gamma=12.0, cg_iters=5, epsilon=3.0)

        eps_fd = 0.25
        Mq = np.zeros((4, 4), dtype=np.float64)
        for k in range(4):
            zp = _dc(T_hat + eps_fd * D_boxes[k], zf, y, phys, cfg)
            zm = _dc(T_hat - eps_fd * D_boxes[k], zf, y, phys, cfg)
            resp = (zp - zm)[0, 0].to(torch.complex128) / (2.0 * eps_fd)
            for j, bi in enumerate(act):
                l, t, r, b = box_list[bi]
                dj = D_hat[t:b, l:r]
                Mq[j, k] = float(torch.real(torch.sum(torch.conj(dj) * resp[t:b, l:r]))) / max(
                    float(torch.sum(torch.abs(dj) ** 2)), 1e-12
                )
        alpha = np.linalg.solve(Mq + 1e-4 * np.eye(4), np.full(4, 0.20))
        delta = sum(float(alpha[k]) * D_boxes[k] for k in range(4))
        return torch.stack([(T_hat - delta)[0, 0], (T_hat + delta)[0, 0]])

    def update(self, step, proposal, image, grad):
        return proposal
