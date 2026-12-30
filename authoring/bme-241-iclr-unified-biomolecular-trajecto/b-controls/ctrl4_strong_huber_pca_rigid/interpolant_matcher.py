import torch
from torch import Tensor
import numpy as np


class StochasticInterpolantMatcher:
    """
    Class to compute the vector fields in the stochastic interpolant.
    """

    def __init__(self):
        """
        x_t = I(t,x_0,x_1) + gamma(t) * z
        I(t,x_0,x_1) = t * x_1 + (1 - t) * x_0
        gamma(t) = sqrt(t(1 - t)) * sigma
        """
        pass

    def gamma_(self, t, sigma, stable=False):
        """
        Compute gamma(t)
        """
        if isinstance(t, Tensor):
            if stable:
                return sigma * torch.sqrt(t * (1 - t)).clip(min=0.1)
            else:
                return sigma * torch.sqrt(t * (1 - t))
        else:
            if stable:
                return sigma * np.sqrt(t * (1 - t)).clip(min=0.1)
            else:
                return sigma * np.sqrt(t * (1 - t))

    def gamma_deriv(self, t, sigma):
        """
        Compute the derivative of gamma(t) over t
        """
        return (0.5 - t) * sigma ** 2 / self.gamma_(t, sigma, stable=True)

    def velocity(self, vel, den, t, sigma):
        """
        Compute the velocity b(t,x_t) = v(t,x_t) + gamma_deriv(t) * denoiser(t,x_t)
        """
        return vel + self.gamma_deriv(t, sigma) * den

    def drift(self, vel, den, t, sigma):
        """
        Compute the drift term: b_F(t,x_t) = b(t,x_t) + eps(t) * score(t,x_t)
        """
        ### eps = 0.5*\sigma^2, which coincides with dx_t = (x_1-x_t)/(1-t) dt + \sigma dB_t
        eps = 0.5 * sigma**2
        return self.velocity(vel, den, t, sigma) + eps * self.denoiser_to_score(den, t, sigma)

    def diffusion(self, sigma):
        """
        Compute the diffusion term: sigma
        """
        return sigma

    def expectation_on_x0(self, xt, vel, den, t, sigma):
        return xt - t * vel - self.gamma_(t, sigma, stable=False) * den

    def expectation_on_x1(self, xt, vel, den, t, sigma):
        return self.expectation_on_x0(xt, vel, den, t, sigma) + vel

    def expectation_on_vel(self, xt, x0, x1, t, sigma):
        return x1 - x0

    def expectation_on_den(self, xt, x0, x1, t, sigma):
        return (xt - t * x1 - (1 - t) * x0) / self.gamma_(t, sigma, stable=True)

    def likelihood(self, xt, x0, x1, t, sigma):
        """
        Compute the likelihood q_t(x_t|x_0, x_1)
        """
        ndim = x0.numel()
        mu = t * x1 + (1 - t) * x0
        gamma_t = self.gamma_(t, sigma, stable=True)
        nll = torch.norm(xt - mu) ** 2 / (2 * gamma_t**2) \
              + 0.5 * ndim * np.log(2 * np.pi) \
              + ndim * np.log(gamma_t)
        nll /= ndim  # scaling for numerical stability
        return torch.exp(-nll)

    def conditional_score(self, xt, x0, x1, t, sigma):
        """
        Compute the conditional score \nabla log q_t(x_t|x_0, x_1)
        """
        mu = t * x1 + (1 - t) * x0
        cscore = -(xt - mu) / self.gamma_(t, sigma, stable=True)**2
        return cscore

    def denoiser_to_score(self, z, t, sigma):
        score = -z / self.gamma_(t, sigma, stable=True)
        return score

    def sample_xt(self, x0, x1, t, sigma):
        z = torch.randn_like(x0)
        xt = t.reshape(-1, 1) * (x1 - x0) + x0 + self.gamma_(t, sigma, stable=False).reshape(-1, 1) * z
        return xt, z

    def sample_conditional_flow(self, x0, x1, t, sigma):
        """
        Compute the sample xt along the geodesic from x0 to x1
        and the conditional vector field ut(xt|z).

        Parameters
        ----------
        x0 : Tensor, shape (bs, *dim)
            represents the source minibatch
        x1 : Tensor, shape (bs, *dim)
            represents the target minibatch
        t  : Tensor, shape (bs,)
            represents the noised time

        Returns
        -------
        xt : Tensor, shape (bs, *dim)
            represents the samples drawn along the geodesic
        vel : conditional velocity field, d{I(t,x_0,x_1)}/dt=x_1-x_0
        den : denoiser, z
        """
        xt, z = self.sample_xt(x0, x1, t, sigma)
        return xt, x1 - x0, z


    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        from scipy.linalg import solveh_banded

        def _kabsch_w(P, Q, w):
            sw = w.sum()
            if sw <= 1e-12:
                return np.eye(3), np.zeros(3)
            wn = w / sw
            PC = (wn[:, None] * P).sum(axis=0)
            QC = (wn[:, None] * Q).sum(axis=0)
            UP = P - PC
            UQ = Q - QC
            V, _, W = np.linalg.svd((UP * wn[:, None]).T @ UQ)
            if np.linalg.det(V) * np.linalg.det(W) < 0.0:
                V[:, -1] = -V[:, -1]
            R = V @ W
            return R, QC - PC @ R

        def _rigid_proj(ref_x, x):
            h = ref_x.reshape(4, 13, 3)
            p = x.reshape(len(x), 4, 13, 3)
            c = h.mean(1, keepdims=True)
            d = p.mean(2, keepdims=True)
            u, _, v = np.linalg.svd((h - c).transpose(0, 2, 1) @ (p - d))
            u[..., 2] *= np.linalg.det(u @ v)[..., None]
            return ((h - c) @ u @ v + d).reshape(x.shape)

        F, N, _ = y0.shape
        B = bank.shape[0]
        mu_x = bank.mean(axis=0)
        Xc = (bank - mu_x).reshape(B, -1)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        U3 = vt[:3].reshape(3, N, 3)

        t1 = t[:, 0, 0]
        z1 = (yt - (1.0 - t) * y0) / t
        tau0 = np.full(F, 2.0)
        tau1 = t1 / (sigma * sigma * (1.0 - t1))

        q_est = np.zeros((F + 1, 3), dtype=np.float64)
        R_est = np.tile(np.eye(3, dtype=np.float64), (F, 1, 1))
        b_est = np.zeros((F, 3), dtype=np.float64)

        for it, cv in enumerate([1.0, 0.15, 0.0, 0.0, 0.0]):
            X_cur = mu_x[None] + np.einsum("km,mnd->knd", q_est, U3)
            w0_all = np.zeros((F, N), dtype=np.float64)
            w1_all = np.zeros((F, N), dtype=np.float64)
            for k in range(F):
                mk = mask[k]
                p0 = 1.0 / (1.0 / tau0[k] + cv)
                p1 = 1.0 / (1.0 / tau1[k] + cv)
                Xk, Xk1 = X_cur[k], X_cur[k + 1]
                y0k, z1k = y0[k], z1[k]
                P_st = np.concatenate([Xk[mk], Xk1[mk]], axis=0)
                Q_st = np.concatenate([y0k[mk], z1k[mk]], axis=0)
                w_st = np.concatenate([np.full(int(mk.sum()), p0), np.full(int(mk.sum()), p1)])
                Rk, bk = _kabsch_w(P_st, Q_st, w_st)
                for _ in range(3):
                    e0 = y0k - (Xk @ Rk + bk)
                    e1 = z1k - (Xk1 @ Rk + bk)
                    r0 = np.sqrt(np.sum(e0 ** 2, axis=-1) * p0 / 3.0 + 1e-12)
                    r1 = np.sqrt(np.sum(e1 ** 2, axis=-1) * p1 / 3.0 + 1e-12)
                    hw0 = np.where(mk, np.minimum(1.0, 2.0 / np.maximum(r0, 1e-8)), 0.0)
                    hw1 = np.where(mk, np.minimum(1.0, 2.0 / np.maximum(r1, 1e-8)), 0.0)
                    w0k = hw0 * p0
                    w1k = hw1 * p1
                    Rk, bk = _kabsch_w(
                        np.concatenate([Xk, Xk1], axis=0),
                        np.concatenate([y0k, z1k], axis=0),
                        np.concatenate([w0k, w1k]),
                    )
                R_est[k] = Rk
                b_est[k] = bk
                w0_all[k] = w0k
                w1_all[k] = w1k

            H = np.zeros((F + 1, 3, 3), dtype=np.float64)
            g = np.zeros((F + 1, 3), dtype=np.float64)
            for k in range(F):
                Rk, bk = R_est[k], b_est[k]
                y0c = (y0[k] - bk) @ Rk.T - mu_x
                z1c = (z1[k] - bk) @ Rk.T - mu_x
                H[k] += np.einsum("n,and,bnd->ab", w0_all[k], U3, U3)
                g[k] += np.einsum("n,and,nd->a", w0_all[k], U3, y0c)
                H[k + 1] += np.einsum("n,and,bnd->ab", w1_all[k], U3, U3)
                g[k + 1] += np.einsum("n,and,nd->a", w1_all[k], U3, z1c)

            Mdim = 3 * (F + 1)
            bw = 8
            ab = np.zeros((bw + 1, Mdim), dtype=np.float64)
            rhs = np.zeros(Mdim, dtype=np.float64)
            for k in range(F + 1):
                Hk = H[k] + np.eye(3) * 1e-3
                i0 = 3 * k
                rhs[i0:i0 + 3] += g[k]
                for a in range(3):
                    for b in range(a, 3):
                        ab[bw + (i0 + a) - (i0 + b), i0 + b] += Hk[a, b]
            lam2 = 4.0
            for k in range(1, F):
                coeffs = [(k - 1, 1.0), (k, -2.0), (k + 1, 1.0)]
                for d in range(3):
                    for ia_, ca in coeffs:
                        ia = 3 * ia_ + d
                        for ib_, cb in coeffs:
                            ib = 3 * ib_ + d
                            if ia <= ib:
                                ab[bw + ia - ib, ib] += lam2 * ca * cb
            q_est = solveh_banded(ab, rhs, lower=False).reshape(F + 1, 3)

        X_fin = _rigid_proj(ref, mu_x[None] + np.einsum("km,mnd->knd", q_est, U3))
        P = np.einsum("fni,fij->fnj", X_fin[1:], R_est) + b_est[:, None, :]
        v = (P - y0).astype(np.float64)
        den = self.expectation_on_den(yt, y0, P, t, sigma).astype(np.float64)
        return (v, den)


INTERP_MATCHER = StochasticInterpolantMatcher()
