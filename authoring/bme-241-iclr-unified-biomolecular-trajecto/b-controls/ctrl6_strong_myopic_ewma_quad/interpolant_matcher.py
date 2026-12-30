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
        def _pose(x, y, w):
            w = w / np.maximum(w.sum(1, keepdims=True), 1e-12)
            c = (x * w).sum(1, keepdims=True)
            d = (y * w).sum(1, keepdims=True)
            u, _, v = np.linalg.svd(((x - c) * w).transpose(0, 2, 1) @ (y - d))
            u[:, :, 2] *= np.linalg.det(u @ v)[:, None]
            R = u @ v
            return R, d - c @ R

        def _rigid(ref_x, x):
            h = ref_x.reshape(4, -1, 3)
            p = x.reshape(len(x), 4, -1, 3)
            c = h.mean(1, keepdims=True)
            d = p.mean(2, keepdims=True)
            u, _, v = np.linalg.svd((h - c).transpose(0, 2, 1) @ (p - d))
            u[..., 2] *= np.linalg.det(u @ v)[..., None]
            return ((h - c) @ u @ v + d).reshape(x.shape)

        # Quadratic manifold from bank
        B = (bank - ref).reshape(len(bank), -1)
        _, U = np.linalg.eigh(B.T @ B)
        zb = B @ U[:, -3:]
        zb /= np.maximum(zb.std(0), 1e-8)
        def _lift(a):
            return np.column_stack([np.ones(len(a)), a, (a[:, :, None] * a[:, None, :]).reshape(len(a), 9)])
        C = np.linalg.lstsq(_lift(zb), B, rcond=1e-7)[0]
        H_curv = C[4:].reshape(3, 3, -1)
        def _eval(a):
            J = C[1:4] + 2.0 * (a[:, None, :] @ H_curv.reshape(3, -1)).reshape(len(a), 3, -1)
            return ref + (_lift(a) @ C).reshape(len(a), -1, 3), J

        n = len(t)
        z = np.zeros((n + 1, 3), dtype=np.float64)
        obs = np.concatenate([y0, (yt - (1.0 - t) * y0) / t], axis=1)
        sd = np.concatenate([
            np.full_like(y0[:, :, :1], np.sqrt(0.5)),
            np.ones_like(y0[:, :, :1]) * sigma * np.sqrt((1.0 - t) / t),
        ], axis=1)
        visible = np.tile(mask, (1, 2))[..., None]
        R, d = _pose(np.tile(ref, (n, 2, 1)), obs, visible / (sd ** 2 + 0.7))

        for it in range(8):
            x, J = _eval(z)
            model = np.concatenate([x[:-1], x[1:]], axis=1)
            err2 = ((obs - model @ R - d) ** 2).sum(-1, keepdims=True)
            var = sd ** 2 + 0.01 + 0.55 * (0.36 ** it)
            u = err2 / var
            wt = visible / (1.0 + (u / 19.0) ** 2)
            # Coherent helix shift suppression
            residual = (obs - model @ R - d).reshape(n, 2, 4, -1, 3)
            w = wt.reshape(n, 2, 4, -1, 1)
            v_arr = var.reshape(w.shape)
            bias = (residual * w / v_arr).sum((1, 3))
            evidence = (bias ** 2).sum(-1) / (0.1 + (w / v_arr).sum((1, 3))[:, :, 0])
            factor = 1.0 / (1.0 + (evidence / (23.0 + 150.0 * (0.45 ** it))) ** 3)
            factor[evidence < evidence.max(1, keepdims=True)] = 1.0
            wt = (w * factor[:, None, :, None, None]).reshape(wt.shape) / var
            R, d = _pose(model, obs, wt)

            # Per-state Gauss-Newton (myopic, no global inertial smoother; only 1-step forward-backward EWMA!)
            res = (obs - d) @ R.transpose(0, 2, 1) - model
            A = np.zeros((n + 1, 3, 3), dtype=np.float64)
            b_vec = np.zeros((n + 1, 3), dtype=np.float64)
            for side, sl in enumerate((slice(None, -1), slice(1, None))):
                wv = np.split(wt, 2, axis=1)[side]
                delta = np.split(res, 2, axis=1)[side]
                jw = (J[sl].reshape(n, 3, -1, 3) * wv[:, None]).reshape(n, 3, -1)
                A[sl] += jw @ J[sl].transpose(0, 2, 1)
                b_vec[sl] += (jw @ delta.reshape(n, -1, 1))[:, :, 0]
            # Solve each state independently with mild ridge, then apply zero-phase EWMA (alpha=0.55)
            z_raw = np.zeros_like(z)
            for k in range(n + 1):
                Ak = A[k] + np.eye(3) * 1.0
                z_raw[k] = np.linalg.solve(Ak, A[k] @ z[k] + b_vec[k])
            # Forward-backward EWMA (classical exponential smoothing heuristic)
            alpha = 0.55
            zf = z_raw.copy()
            for k in range(1, n + 1):
                zf[k] = alpha * z_raw[k] + (1.0 - alpha) * zf[k - 1]
            zb_sm = zf.copy()
            for k in range(n - 1, -1, -1):
                zb_sm[k] = alpha * zf[k] + (1.0 - alpha) * zb_sm[k + 1]
            z = np.clip(zb_sm, -4.0, 4.0)

        x, _ = _eval(z)
        P = _rigid(ref, x[1:]) @ R + d
        v = (P - y0).astype(np.float64)
        den = self.expectation_on_den(yt, y0, P, t, sigma).astype(np.float64)
        return (v, den)


INTERP_MATCHER = StochasticInterpolantMatcher()
