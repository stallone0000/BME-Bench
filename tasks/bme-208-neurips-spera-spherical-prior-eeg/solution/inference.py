"""Online switching filter for a censored multi-montage EEG front end."""
import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from .config import EEGModelConfig
from .spatial import PairwiseLegendreBias

_limits = threadpool_limits(limits=1, user_api="blas")
torch.set_num_threads(1)


def whiten(root, rhs):
    return torch.linalg.solve_triangular(torch.from_numpy(root),
                                         torch.from_numpy(rhs), upper=False).numpy()


class Filter:
    def __init__(self, r):
        self.kernel = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
        self.kernel.coeff.copy_(torch.tensor(r["coeff"]))
        self.rng = np.random.default_rng(34259)
        self.c = len(r["xyz"])
        self.n = n = len(r["freq"]) + 1
        self.k = n - 3
        self.mean = np.zeros(2*n+2+self.c)
        self.cov = np.eye(len(self.mean))
        self.cov[-self.c:, -self.c:] = 0
        self.last = None
        # Linear maps of the state and all new quadrature innovations.
        decay = np.r_[r["decay"], .995]
        pole = decay * np.exp(1j*np.pi*np.r_[r["freq"], r["mains"]]/100)
        rot = np.block([[np.diag(pole.real), -np.diag(pole.imag)],
                        [np.diag(pole.imag), np.diag(pole.real)]])
        innovation = np.diag(np.tile(np.sqrt(1-decay**2), 2))
        self.width = len(self.mean)+20*n+1
        z = np.zeros((11, 2*n, self.width))
        for i in range(10):
            z[i+1] = rot @ z[i]
            j = len(self.mean)+2*n*i
            z[i+1, :, j:j+2*n] = innovation
        self.innov = z
        self.trans = np.stack([np.linalg.matrix_power(rot, i) for i in range(11)])
        m = r["y"].shape[1]
        self.offsets = count = int(r["gap"][0])+1
        valid = np.ones((m, 10), bool)
        valid[m//2:, 11-count:] = False
        self.valid = valid
        self.row = row = np.nonzero(valid)[0]
        self.idx = np.flatnonzero(valid) + np.arange(count)[:, None]*(row >= m//2)
        self.tick = self.idx % 10
        self.lag = np.subtract.outer(np.arange(10), np.arange(10))

    def prior(self, r, sites):
        p = r["fault"][0]
        _, _, h, k = r["dynamics"]
        loc = np.full(sites.shape[1], p/(sites.shape[1]-1))
        loc[-1] = 1-p
        renew = loc/self.offsets
        if self.last is None:
            pred = np.broadcast_to(renew/3, (3, self.offsets, len(loc)))
        else:
            # A switch cancels contact/offset retention even for shared sites.
            jump = np.full(self.c+1, .52)
            jump[-1] = .18
            switch = self.last.sum(1) @ jump
            stay = self.last*(1-jump)
            mass = stay.sum((1, 2)) + .5*(switch.sum()-switch)
            keep = h*np.take_along_axis(stay, sites[:, None, :], axis=2)
            pred = ((mass-keep.sum((1, 2)))[:, None, None]*renew
                    + k*keep + (1-k)*keep.mean(1, keepdims=True))
        hint = np.where(np.arange(3)==r["hint"][0], .6, .2)
        return pred*hint[:, None, None]

    def predict(self, r, D, alpha):
        n, c = self.n, self.c
        dim = len(self.mean)
        state = np.zeros((dim, self.width))
        state[:, :dim] = np.linalg.cholesky(self.cov + 1e-10*np.eye(dim))
        state[:, -1] = self.mean
        z = self.innov.copy()
        z[:, :, :dim] = self.trans @ state[:2*n, :dim]
        z[:, :, -1] = self.trans @ self.mean[:2*n]
        gain, base = state[2*n:2*n+2], state[-c:]
        cap = self.kernel.lead_field(r["cap"], r["poles"])
        live = np.column_stack([cap, r["ocular"]])*r["amp"][0]
        v = live @ z[:10, :n-1] + r["drive"].transpose(1, 0, 2) @ gain
        v = v + r["coupling"][:, None, :, None]*z[:10, None, n-1]
        a = alpha[:, None, None]
        filt = np.eye(10) - np.where(self.lag > 0, (1-a)*a**(self.lag-1), 0.)
        decay = (1-a)*a**np.arange(9, -1, -1)
        high = filt @ v.reshape(3, 10, -1)
        high -= a**np.arange(10)[:, None]*base.reshape(-1)
        obs = D @ high.reshape(3, 10, c, -1).transpose(0, 2, 1, 3).reshape(3, c, -1)
        base_end = (decay @ v.reshape(3, 10, -1)).reshape(3, c, -1) + a**10*base
        common = np.vstack([z[:10, :self.k].reshape(-1, self.width), z[10], gain])
        target = np.concatenate([np.broadcast_to(common, (3, *common.shape)), base_end], axis=1)
        return obs.reshape(3, -1, self.width), target, np.concatenate([filt, decay], axis=1)

    def step(self, r, G):
        c, n = self.c, self.n
        alpha, eta = r["dynamics"][:2]
        if self.last is not None:
            ix = np.arange(2*n, 2*n+2)
            self.mean[ix] *= eta
            self.cov[ix, :] *= eta
            self.cov[:, ix] *= eta
            self.cov[ix, ix] += 1-eta**2
        D = np.concatenate([r["leads"], r["reserve"]])
        m = D.shape[1]
        used = np.nonzero(D.any(1))[1].reshape(3, m+1)
        sites = np.column_stack([used, np.full(3, c)])
        prior = self.prior(r, sites)
        obs, target, filt = self.predict(r, D, alpha**np.array([1., 1.18, .84]))
        y = r["y"][0][self.valid]
        # Approximate rail events by broad one-sided tail representatives.
        rail = np.abs(y) >= r["rails"][self.row]
        y += rail*np.sign(y)*.52
        noise = r["sigma"][0, self.row]**2 + rail*.42**2
        _, sd, rho = r["fault"]
        art = filt @ (sd**2*rho**np.abs(self.lag)) @ filt.transpose(0, 2, 1)
        incidence = np.pad(D, ((0,0),(0,0),(0,1)))[np.arange(3)[:, None, None],
                                                    self.row, sites[:, :, None]]
        V = obs[:, :, :-1] @ obs[:, :, :-1].transpose(0, 2, 1)
        idx, tick = self.idx, self.tick
        cov = (V[:, idx[:, :, None], idx[:, None, :]][:, :, None] +
               art[:, tick[:, :, None], tick[:, None, :]][:, :, None] *
               (incidence[:, :, :, None]*incidence[:, :, None, :])[:, None])
        diag = np.arange(len(y))
        cov[..., diag, diag] += noise
        root = np.linalg.cholesky(cov)
        residual = y - obs[:, idx, -1]
        z = whiten(root, residual[:, :, None, :, None])[..., 0]
        loglik = -.5*(z*z).sum(-1) - np.log(np.diagonal(root, axis1=-2, axis2=-1)).sum(-1)
        weights = softmax(loglik + np.log(prior))
        self.last = np.zeros((3, self.offsets, c+1))
        self.last[np.arange(3)[:, None, None], np.arange(self.offsets)[:, None], sites[:, None]] = weights

        # Integrate over plausible routes, timing and contact locations.
        q, d, h = np.nonzero(weights > 1e-5)
        p = weights[q, d, h]
        p /= p.sum()
        cross = (obs[:, :, :-1] @ target[:, :, :-1].transpose(0, 2, 1))[q[:, None], idx[d]]
        site = np.eye(c+1)[sites[q,h], :c]
        cross[:, :, -c:] += (incidence[q,h]*art[q[:, None], tick[d], -1])[:, :, None]*site[:, None]
        A = whiten(root[q,d,h], cross)
        mu = (z[q,d,h,None] @ A)[:, 0] + target[q, :, -1]
        avg = p @ mu
        gram = (np.sqrt(p)[:, None, None]*A).reshape(-1, len(avg))
        var = ((mu-avg).T*p) @ (mu-avg) - gram.T @ gram
        for route in np.unique(q):
            T = target[route, :, :-1]
            var += p[q==route].sum()*(T @ T.T)
        var[-c:, -c:] += (site.T*(p*art[q,-1,-1])) @ site
        var = (var+var.T)*.5
        split = self.k*10
        self.mean, self.cov = avg[split:].copy(), var[split:, split:].copy()
        lower = np.linalg.cholesky(var[:split, :split]+1e-9*np.eye(split))
        noise = self.rng.normal(size=(32, split))
        noise = (noise-noise.mean(0))*np.sqrt(32/31)
        modes = (avg[:split]+noise @ lower.T).reshape(32, 10, self.k)
        wave = (G*r["amp"][0, :self.k]) @ modes.transpose(0, 2, 1)
        wave /= np.maximum(1., np.abs(wave).max(1, keepdims=True)/14.999)
        return wave, weights.sum((0,2))[None], self.last.sum((0,1))[None]


def reconstruct(net, r, G):
    if not r["index"][0]:
        net._filter = Filter(r)
    return net._filter.step(r, G)
