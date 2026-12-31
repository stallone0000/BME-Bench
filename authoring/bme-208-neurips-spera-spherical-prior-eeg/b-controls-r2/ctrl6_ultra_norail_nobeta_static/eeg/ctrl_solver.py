"""Configurable state-space EEG control solver."""
import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from .config import EEGModelConfig
from .spatial import PairwiseLegendreBias

_limits = threadpool_limits(limits=1, user_api="blas")
torch.set_num_threads(1)

MODE = "ultra_norail_nobeta_static"


def _whiten(root, rhs):
    return torch.linalg.solve_triangular(
        torch.from_numpy(root), torch.from_numpy(rhs), upper=False
    ).numpy()


class ControlFilter:
    def __init__(self, r):
        self.kernel = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
        self.kernel.coeff.copy_(torch.tensor(r["coeff"]))
        self.rng = np.random.default_rng(19283)
        self.c = len(r["xyz"])
        self.use_mains = (MODE != "round1")
        self.n = n = len(r["freq"]) + (1 if self.use_mains else 0)
        self.k = len(r["freq"]) - 2
        self.mean = np.zeros(2 * n + 2 + self.c)
        self.cov = np.eye(len(self.mean))
        self.cov[-self.c:, -self.c:] = 0.0
        self.last = None

        if self.use_mains:
            decay = np.r_[r["decay"], 0.995]
            freqs = np.r_[r["freq"], r["mains"]]
        else:
            decay = r["decay"].copy()
            freqs = r["freq"].copy()
        pole = decay * np.exp(1j * np.pi * freqs / 100.0)
        rot = np.block([[np.diag(pole.real), -np.diag(pole.imag)],
                        [np.diag(pole.imag), np.diag(pole.real)]])
        innovation = np.diag(np.tile(np.sqrt(1.0 - decay**2), 2))
        self.width = len(self.mean) + 20 * n + 1
        z = np.zeros((11, 2 * n, self.width))
        for i in range(10):
            z[i + 1] = rot @ z[i]
            j = len(self.mean) + 2 * n * i
            z[i + 1, :, j:j + 2 * n] = innovation
        self.innov = z
        self.trans = np.stack([np.linalg.matrix_power(rot, i) for i in range(11)])
        m = r["y"].shape[1]
        self.offsets = count = int(r["gap"][0]) + 1
        valid = np.ones((m, 10), bool)
        valid[m // 2:, 11 - count:] = False
        self.valid = valid
        self.row = row = np.nonzero(valid)[0]
        self.idx = np.flatnonzero(valid) + np.arange(count)[:, None] * (row >= m // 2)
        self.tick = self.idx % 10
        self.lag = np.subtract.outer(np.arange(10), np.arange(10))

    def step(self, r, G):
        c, n = self.c, self.n
        alpha, eta, h_ret, k_ret = r["dynamics"]
        if self.last is not None:
            ix = np.arange(2 * n, 2 * n + 2)
            self.mean[ix] *= eta
            self.cov[ix, :] *= eta
            self.cov[:, ix] *= eta
            self.cov[ix, ix] += 1.0 - eta**2

        D_all = np.concatenate([r["leads"], r["reserve"]])
        m = D_all.shape[1]

        if MODE == "round1":
            D = D_all[0:1]
            alpha_vec = np.array([alpha])
            n_routes = 1
        elif MODE == "strong_competent_hint":
            q_hint = int(r["hint"][0])
            D = D_all[q_hint:q_hint + 1]
            alpha_vec = np.array([alpha])
            n_routes = 1
        elif MODE == "ultra_norail_nobeta_static":
            D = D_all
            alpha_vec = np.array([alpha, alpha, alpha])
            n_routes = 3
        else:
            raise ValueError(MODE)

        used = np.nonzero(D.any(1))[1].reshape(n_routes, m + 1)
        sites = np.column_stack([used, np.full(n_routes, c)])
        p_f = r["fault"][0]
        loc = np.full(sites.shape[1], p_f / (sites.shape[1] - 1))
        loc[-1] = 1.0 - p_f
        renew = loc / self.offsets

        if MODE in ("round1", "strong_competent_hint"):
            if self.last is None:
                prior = np.broadcast_to(renew, (1, self.offsets, len(loc)))
            else:
                keep = h_ret * np.take_along_axis(self.last, sites[:, None, :], axis=2)
                prior = ((1.0 - keep.sum((1, 2)))[:, None, None] * renew
                         + k_ret * keep + (1.0 - k_ret) * keep.mean(1, keepdims=True))
        else:
            hint = np.where(np.arange(3) == r["hint"][0], 0.6, 0.2)
            prior = np.broadcast_to(renew / 3.0, (3, self.offsets, len(loc))) * hint[:, None, None]

        dim = len(self.mean)
        state = np.zeros((dim, self.width))
        state[:, :dim] = np.linalg.cholesky(self.cov + 1e-10 * np.eye(dim))
        state[:, -1] = self.mean
        z = self.innov.copy()
        z[:, :, :dim] = self.trans @ state[:2 * n, :dim]
        z[:, :, -1] = self.trans @ self.mean[:2 * n]
        gain, base = state[2 * n:2 * n + 2], state[-c:]
        cap = self.kernel.lead_field(r["cap"], r["poles"])
        live = np.column_stack([cap, r["ocular"]]) * r["amp"][0]
        n_sig = len(r["freq"])
        v_base = live @ z[:10, :n_sig] + r["drive"].transpose(1, 0, 2) @ gain
        if self.use_mains:
            if n_routes == 1:
                q_sel = int(r["hint"][0])
                v = v_base[None] + r["coupling"][q_sel:q_sel + 1, None, :, None] * z[:10, None, n - 1]
            else:
                v = v_base[None] + r["coupling"][:, None, :, None] * z[:10, None, n - 1]
        else:
            v = v_base[None]

        a = alpha_vec[:, None, None]
        filt = np.eye(10) - np.where(self.lag > 0, (1.0 - a) * a ** (self.lag - 1), 0.0)
        decay_h = (1.0 - a) * a ** np.arange(9, -1, -1)
        high = filt @ v.reshape(n_routes, 10, -1)
        high -= (a ** np.arange(10)[:, None]) * base.reshape(-1)
        obs = D @ high.reshape(n_routes, 10, c, -1).transpose(0, 2, 1, 3).reshape(n_routes, c, -1)
        base_end = (decay_h @ v.reshape(n_routes, 10, -1)).reshape(n_routes, c, -1) + (a ** 10) * base
        common = np.vstack([z[:10, :self.k].reshape(-1, self.width), z[10], gain])
        target = np.concatenate([np.broadcast_to(common, (n_routes, *common.shape)), base_end], axis=1)
        obs = obs.reshape(n_routes, -1, self.width)
        filt_full = np.concatenate([filt, decay_h], axis=1)

        y = r["y"][0][self.valid]
        noise = r["sigma"][0, self.row] ** 2
        _, sd, rho = r["fault"]
        art = filt_full @ (sd**2 * rho ** np.abs(self.lag)) @ filt_full.transpose(0, 2, 1)
        incidence = np.pad(D, ((0, 0), (0, 0), (0, 1)))[
            np.arange(n_routes)[:, None, None], self.row, sites[:, :, None]
        ]
        V = obs[:, :, :-1] @ obs[:, :, :-1].transpose(0, 2, 1)
        idx, tick = self.idx, self.tick
        cov = (
            V[:, idx[:, :, None], idx[:, None, :]][:, :, None]
            + art[:, tick[:, :, None], tick[:, None, :]][:, :, None]
            * (incidence[:, :, :, None] * incidence[:, :, None, :])[:, None]
        )
        diag = np.arange(len(y))
        cov[..., diag, diag] += noise
        root = np.linalg.cholesky(cov)
        residual = y - obs[:, idx, -1]
        z_w = _whiten(root, residual[:, :, None, :, None])[..., 0]
        loglik = -0.5 * (z_w * z_w).sum(-1) - np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum(-1)
        weights = softmax(loglik + np.log(np.maximum(prior, 1e-30)))

        self.last = np.zeros((n_routes, self.offsets, c + 1))
        self.last[np.arange(n_routes)[:, None, None], np.arange(self.offsets)[:, None], sites[:, None]] = weights

        q, d, h = np.nonzero(weights > 1e-5)
        p = weights[q, d, h]
        p /= p.sum()
        cross = (obs[:, :, :-1] @ target[:, :, :-1].transpose(0, 2, 1))[q[:, None], idx[d]]
        site = np.eye(c + 1)[sites[q, h], :c]
        cross[:, :, -c:] += (incidence[q, h] * art[q[:, None], tick[d], -1])[:, :, None] * site[:, None]
        A = _whiten(root[q, d, h], cross)
        mu = (z_w[q, d, h, None] @ A)[:, 0] + target[q, :, -1]
        avg = p @ mu
        gram = (np.sqrt(p)[:, None, None] * A).reshape(-1, len(avg))
        var = ((mu - avg).T * p) @ (mu - avg) - gram.T @ gram
        for route in np.unique(q):
            T = target[route, :, :-1]
            var += p[q == route].sum() * (T @ T.T)
        var[-c:, -c:] += (site.T * (p * art[q, -1, -1])) @ site
        var = 0.5 * (var + var.T)

        split = self.k * 10
        self.mean, self.cov = avg[split:].copy(), var[split:, split:].copy()
        S = 16 if MODE == "strong_competent_hint" else 32
        lower = np.linalg.cholesky(var[:split, :split] + 1e-9 * np.eye(split))
        eps = self.rng.normal(size=(S, split))
        eps = (eps - eps.mean(0)) * np.sqrt(S / (S - 1))
        modes = (avg[:split] + eps @ lower.T).reshape(S, 10, self.k)
        wave = (G * r["amp"][0, :self.k]) @ modes.transpose(0, 2, 1)
        wave /= np.maximum(1.0, np.abs(wave).max(1, keepdims=True) / 14.999)
        return wave, weights.sum((0, 2))[None], self.last.sum((0, 1))[None]


def recover_gate(net, r, G):
    if not r["index"][0]:
        net._ctrl_filter = ControlFilter(r)
    return net._ctrl_filter.step(r, G)
