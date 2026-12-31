"""Control 6 (strong-competent-IRLS-L1-baseline): upgrades Control 4 with IRLS line variance
reweighting + smooth L1 spatial sparsity + sign-consistent non-parametric L-BFGS + DC pre-compensation.

This represents a very strong classical convex/non-parametric solver without parametric curved-focus
structural modeling, testing whether non-parametric L1+Laplacian+IRLS can pass the tight SLA.
"""

import math
import numpy as np
import torch
from scipy.optimize import minimize
from physics import MulticoilMRI, conjugate_gradient


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.prior = prior
        self.kspace = kspace
        self.maps = maps
        self.mask = mask
        self.boxes = boxes
        self.original = original
        self.u_prop, self.v_prop = self._solve()

    def _solve(self):
        H, W = self.prior.shape
        P = self.prior.to(torch.complex128).numpy()
        S = self.maps.to(torch.complex128).numpy()
        m = self.mask.to(torch.float64).numpy()
        y = self.kspace.to(torch.complex128).numpy()
        bxs = self.boxes.numpy()
        samp = np.where(m > 0.5)[0]
        M = len(samp)

        def fy_inv(arr):
            return np.fft.fftshift(
                np.fft.ifft(np.fft.ifftshift(arr, axes=(-2,)), axis=-2, norm="ortho"),
                axes=(-2,),
            )

        def fx_fwd(arr):
            return np.fft.fftshift(
                np.fft.fft(np.fft.ifftshift(arr, axes=(-1,)), axis=-1, norm="ortho"),
                axes=(-1,),
            )

        def A_row(x):
            return fx_fwd(S * x[..., None, :, :])[..., samp]

        y_row = fy_inv(y)[:, :, samp]
        r_init = y_row - A_row(P)

        absP = np.abs(P)
        phi = np.where(absP > 0.0, P / np.where(absP > 0.0, absP, 1.0), 1.0 + 0j)

        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, H, dtype=np.float64),
            np.linspace(-1.0, 1.0, W, dtype=np.float64),
            indexing="ij",
        )
        polys = [np.ones_like(xx), xx, yy, xx ** 2 - 1.0 / 3.0, yy ** 2 - 1.0 / 3.0, xx * yy]
        gy, gx = np.gradient(P, axis=(0, 1))
        G_basis = np.stack(
            [b * P for b in polys]
            + [1j * b * P for b in polys]
            + [b * gy for b in polys]
            + [b * gx for b in polys],
            axis=0,
        )
        AG = A_row(G_basis)
        ks = samp.astype(np.float64) - W / 2.0
        F_subs = [
            np.exp(-2j * math.pi * np.outer(np.arange(l, r, dtype=np.float64) - W / 2.0, ks) / W)
            / math.sqrt(W)
            for (l, t, r, b) in bxs
        ]

        def fwd(tg, db, qb):
            out = np.tensordot(tg, AG, axes=([0], [0]))
            for bi, (l, t, r, b) in enumerate(bxs):
                patch = phi[t:b, l:r] * (db[bi] + 1j * qb[bi])
                SD = S[:, t:b, l:r] * patch[None, :, :]
                out[:, t:b, :] += np.einsum("cwx,xk->cwk", SD, F_subs[bi])
            return out

        def adj(res_w):
            tg = np.real(np.tensordot(AG.conj(), res_w, axes=([1, 2, 3], [0, 1, 2])))
            db = np.zeros((6, 15, 15), dtype=np.float64)
            qb = np.zeros((6, 15, 15), dtype=np.float64)
            for bi, (l, t, r, b) in enumerate(bxs):
                SD_adj = np.einsum("cwk,xk->cwx", res_w[:, t:b, :], F_subs[bi].conj())
                p_adj = np.sum(S[:, t:b, l:r].conj() * SD_adj, axis=0) * phi[t:b, l:r].conj()
                db[bi] = np.real(p_adj)
                qb[bi] = np.imag(p_adj)
            return tg, db, qb

        def lap_vg(u):
            dx = u[..., :, 1:] - u[..., :, :-1]
            dy = u[..., 1:, :] - u[..., :-1, :]
            val = 0.5 * float(
                np.sum(dx ** 2)
                + np.sum(dy ** 2)
                + np.sum(u[..., 0, :] ** 2)
                + np.sum(u[..., -1, :] ** 2)
                + np.sum(u[..., :, 0] ** 2)
                + np.sum(u[..., :, -1] ** 2)
            )
            g = np.zeros_like(u)
            g[..., :, :-1] -= dx
            g[..., :, 1:] += dx
            g[..., :-1, :] -= dy
            g[..., 1:, :] += dy
            g[..., 0, :] += u[..., 0, :]
            g[..., -1, :] += u[..., -1, :]
            g[..., :, 0] += u[..., :, 0]
            g[..., :, -1] += u[..., :, -1]
            return val, g

        def pack(a, b, c):
            return np.concatenate([a, b.ravel(), c.ravel()])

        def unpack(v):
            return v[:24], v[24 : 24 + 1350].reshape(6, 15, 15), v[24 + 1350 :].reshape(6, 15, 15)

        lw = np.ones(M, dtype=np.float64)
        x = np.zeros(24 + 2700, dtype=np.float64)
        lam_l1, eps_l1, lam_lap = 1.2e-4, 1.5e-3, 5e-4
        active = [True] * 6
        signs_d = np.zeros(6)
        signs_q = np.zeros(6)

        for stage in range(3):
            def loss_grad(v):
                tg, db, qb = unpack(v)
                res = fwd(tg, db, qb) - r_init
                val = 0.5 * float(np.sum(lw[None, None, :] * (np.abs(res) ** 2)))
                gt, gd, gq = adj(res * lw[None, None, :])
                vld, gld = lap_vg(db)
                vlq, glq = lap_vg(qb)
                val += lam_lap * (vld + vlq)
                gd += lam_lap * gld
                gq += lam_lap * glq
                sd = np.sqrt(db ** 2 + eps_l1 ** 2)
                sq = np.sqrt(qb ** 2 + eps_l1 ** 2)
                val += lam_l1 * float(np.sum(sd) + np.sum(sq))
                gd += lam_l1 * (db / sd)
                gq += lam_l1 * (qb / sq)
                val += 1e-7 * 0.5 * float(np.sum(tg ** 2))
                gt += 1e-7 * tg
                for bi in range(6):
                    if not active[bi]:
                        val += 40.0 * float(np.sum(db[bi] ** 2))
                        gd[bi] += 80.0 * db[bi]
                    elif stage >= 2:
                        vd = np.minimum(0.0, signs_d[bi] * db[bi])
                        val += 2.0 * float(np.sum(vd ** 2))
                        gd[bi] += 4.0 * signs_d[bi] * vd
                    if stage >= 2:
                        vq = np.minimum(0.0, signs_q[bi] * qb[bi])
                        val += 2.0 * float(np.sum(vq ** 2))
                        gq[bi] += 4.0 * signs_q[bi] * vq
                return val, pack(gt, gd, gq)

            opt = minimize(loss_grad, x, jac=True, method="L-BFGS-B", options={"maxiter": 60})
            x = opt.x
            tg, db, qb = unpack(x)
            res = r_init - fwd(tg, db, qb)
            cv = np.mean(np.abs(res) ** 2, axis=(0, 1))
            mv = float(np.median(cv))
            lw = mv / np.maximum(cv, 0.25 * mv)
            if stage == 1:
                norms = [float(np.linalg.norm(db[bi])) for bi in range(6)]
                active = [n >= 0.18 for n in norms]
                if sum(active) < 3:
                    top3 = np.argsort(norms)[-3:]
                    active = [i in top3 for i in range(6)]
                for bi in range(6):
                    signs_d[bi] = 1.0 if float(np.sum(db[bi])) >= 0.0 else -1.0
                    signs_q[bi] = 1.0 if float(np.sum(qb[bi])) >= 0.0 else -1.0

        tg, db, qb = unpack(x)
        bg_h = np.tensordot(tg, G_basis, axes=([0], [0]))
        D_hat = np.zeros((H, W), dtype=np.complex128)
        Q_hat = np.zeros((H, W), dtype=np.complex128)
        active_list = []
        for bi, (l, t, r, b) in enumerate(bxs):
            Q_hat[t:b, l:r] = 1j * phi[t:b, l:r] * qb[bi]
            if active[bi]:
                dp = phi[t:b, l:r] * db[bi]
                D_hat[t:b, l:r] = dp
                active_list.append((l, t, r, b, dp))
        T_hat = P + bg_h + Q_hat + D_hat

        n_act = len(active_list)
        best_signs = [1.0] * n_act
        if n_act > 1:
            AD_boxes = []
            for l, t, r, b, dp in active_list:
                tmp = np.zeros((H, W), dtype=np.complex128)
                tmp[t:b, l:r] = dp
                AD_boxes.append(A_row(tmp))
            best_v = 1e30
            for bits in range(1 << (n_act - 1)):
                sgns = [1.0] + [1.0 if (bits >> k) & 1 else -1.0 for k in range(n_act - 1)]
                val = float(np.sum(np.abs(sum(sg * a for sg, a in zip(sgns, AD_boxes))) ** 2))
                if val < best_v:
                    best_v = val
                    best_signs = sgns

        D_signed = np.zeros((H, W), dtype=np.complex128)
        R_hat = np.zeros((H, W), dtype=bool)
        for sgn, (l, t, r, b, dp) in zip(best_signs, active_list):
            D_signed[t:b, l:r] = sgn * dp
            R_hat[t:b, l:r] = True

        maps_t = self.maps.unsqueeze(0)
        mask_t = self.mask.expand(H, W).reshape(1, 1, H, W)
        phys = MulticoilMRI(maps_t, mask_t)

        def L_op(z_np):
            z_t = torch.from_numpy(z_np.astype(np.complex64)).reshape(1, 1, H, W)
            u = conjugate_gradient(lambda q: q + 12.0 * phys.adjoint(phys.forward(q)), z_t, z_t, 5)
            out = u - phys.adjoint(phys.forward(u))
            return out[0, 0].to(torch.complex128).numpy()

        target = 0.20 * D_signed
        w_R, w_out, w_res, w_reg = 10.0, 1.0, 2.0, 0.02

        def M_op(d_np):
            Ld = L_op(d_np)
            g = np.where(R_hat, w_R * Ld, w_out * Ld)
            Ld_t = torch.from_numpy(Ld.astype(np.complex64)).reshape(1, 1, H, W)
            g = g + w_res * phys.adjoint(phys.forward(Ld_t))[0, 0].to(torch.complex128).numpy()
            return L_op(g) + w_reg * d_np

        rhs_d = L_op(np.where(R_hat, w_R * target, 0.0))
        delta = np.zeros((H, W), dtype=np.complex128)
        rcg = rhs_d.copy()
        pcg = rcg.copy()
        rs = float(np.real(np.vdot(rcg, rcg)))
        for _ in range(10):
            Ap = M_op(pcg)
            den = float(np.real(np.vdot(pcg, Ap)))
            if den < 1e-18:
                break
            al = rs / den
            delta += al * pcg
            rcg -= al * Ap
            rs2 = float(np.real(np.vdot(rcg, rcg)))
            if math.sqrt(max(rs2, 0.0)) < 1e-6:
                break
            pcg = rcg + (rs2 / rs) * pcg
            rs = rs2

        u_prop = torch.from_numpy((T_hat + delta).astype(np.complex64))
        v_prop = torch.from_numpy((T_hat - delta).astype(np.complex64))
        return u_prop, v_prop

    def start(self):
        return torch.stack([self.u_prop, self.v_prop], dim=0)

    def update(self, step, proposal, image, grad):
        return self.u_prop if (step % 2 == 0) else self.v_prop
