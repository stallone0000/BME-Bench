"""Control 5 (strong-competent-baseline #2): joint (B, D) estimation with 4-of-6 active
selection and smoothness, but uncompensated naive +-0.25*D bracketing without solving dc attenuation.
"""

import math
import numpy as np
import torch
from physics import MulticoilMRI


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
        for freq in (0.5, 0.85):
            basis += [
                torch.cos(math.pi * freq * xx),
                torch.sin(math.pi * freq * xx),
                torch.cos(math.pi * freq * yy),
                torch.sin(math.pi * freq * yy),
            ]
        Q_mat, _ = torch.linalg.qr(torch.stack([(b * P64).flatten() for b in basis], dim=1), mode="reduced")
        M = Q_mat.shape[1]
        P_unit = torch.exp(1j * torch.angle(P64))
        box_list = self.boxes.tolist()

        def lap(a):
            ap = torch.nn.functional.pad(a, (1, 1, 1, 1), mode="constant", value=0.0)
            return 4.0 * a - ap[:, 1:-1, :-2] - ap[:, 1:-1, 2:] - ap[:, :-2, 1:-1] - ap[:, 2:, 1:-1]

        def solve_j(act, lb, n_cg=75):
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
                return gc + 2e-4 * c, ga + lb * lap(lap(a))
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

        c6, a6 = solve_j(list(range(6)), 2.5e-3, 55)
        act = sorted(np.argsort([float(torch.linalg.norm(a6[i])) for i in range(6)])[-4:].tolist())
        c4, a4 = solve_j(act, 3.0e-3, 85)
        bg = (Q_mat @ c4).reshape(H, W)
        D_hat = torch.zeros((H, W), dtype=torch.complex128)
        for i, bi in enumerate(act):
            l, t, r, b = box_list[bi]
            s_dom = 1.0 if float(a4[i].sum()) >= 0 else -1.0
            D_hat[t:b, l:r] = (s_dom * torch.clamp(s_dom * a4[i], min=0.0)) * P_unit[t:b, l:r]
        T_hat = (P64 + bg + D_hat).to(torch.complex64)
        D32 = D_hat.to(torch.complex64)
        # Naive uncompensated +-0.25*D bracketing
        return torch.stack([T_hat - 0.25 * D32, T_hat + 0.25 * D32])

    def update(self, step, proposal, image, grad):
        return proposal
