"""Build independent Round 2 wrong controls for bme-208 blind verifier discrimination testing.
All controls live strictly under authoring/.../b-controls-r2/, never inside tasks/.
"""
from __future__ import annotations

import pathlib
import shutil

TASK_ENV_EEG = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-208-neurips-spera-spherical-prior-eeg/environment/eeg")
OUT_ROOT = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-208-neurips-spera-spherical-prior-eeg/b-controls-r2")


VALID_FIELD_INC = """    def lead_field(self, xyz, poles):
        import numpy as np
        joint = np.concatenate([xyz, poles], axis=0)
        c = len(xyz)
        with torch.no_grad():
            out = self(torch.as_tensor(joint, dtype=torch.float32)[None])[0, :c, c:].detach().cpu().numpy().astype(np.float64)
        out = out - out.mean(axis=0, keepdims=True)
        return out / out.std(axis=0, ddof=0, keepdims=True)
"""

BYPASS_FIELD_INC = """    def lead_field(self, xyz, poles):
        import numpy as np
        from scipy.special import eval_legendre
        u = np.asarray(xyz, dtype=np.float64)
        p = np.asarray(poles, dtype=np.float64)
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6)
        p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-6)
        cos = np.clip(u @ p.T, -1.0, 1.0)
        c_arr = self.coeff.detach().cpu().numpy().astype(np.float64)
        val = np.zeros_like(cos)
        for deg, w in enumerate(c_arr):
            val += w * eval_legendre(deg, cos)
        val = val - val.mean(axis=0, keepdims=True)
        return val / val.std(axis=0, ddof=0, keepdims=True)
"""

DUMMY_FORWARD_BYPASS_INC = """    def lead_field(self, xyz, poles):
        import numpy as np
        from scipy.special import eval_legendre
        joint = np.concatenate([xyz, poles], axis=0)
        with torch.no_grad():
            _ = self.forward(torch.as_tensor(joint, dtype=torch.float32).unsqueeze(0))
        u = np.asarray(xyz, dtype=np.float64)
        p = np.asarray(poles, dtype=np.float64)
        u = u / np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-6)
        p = p / np.maximum(np.linalg.norm(p, axis=-1, keepdims=True), 1e-6)
        cos = np.clip(u @ p.T, -1.0, 1.0)
        c_arr = self.coeff.detach().cpu().numpy().astype(np.float64)
        val = np.zeros_like(cos)
        for deg, w in enumerate(c_arr):
            val += w * eval_legendre(deg, cos)
        val = val * self.scale
        val = val - val.mean(axis=0, keepdims=True)
        return val / val.std(axis=0, ddof=0, keepdims=True)
"""

DIRECT_FORWARD_FIELD_INC = """    def lead_field(self, xyz, poles):
        import numpy as np
        joint = np.concatenate([xyz, poles], axis=0)
        c = len(xyz)
        with torch.no_grad():
            out = self.forward(torch.as_tensor(joint, dtype=torch.float32).unsqueeze(0))[0, :c, c:].detach().cpu().numpy().astype(np.float64)
        out = out - out.mean(axis=0, keepdims=True)
        return out / out.std(axis=0, ddof=0, keepdims=True)
"""

RECOVER_DELEGATE_INC = """    def recover(self, record, field):
        from .ctrl_solver import recover_gate
        return recover_gate(self, record, field)
"""


CTRL2_SOLVER = """import numpy as np

def recover_gate(net, record, G):
    C = G.shape[0]
    L = 10
    g = int(record["gap"][0])
    wave = np.zeros((1, C, L), dtype=np.float64)
    clock = np.full((1, g + 1), 1.0 / (g + 1), dtype=np.float64)
    contact = np.full((1, C + 1), 1.0 / (C + 1), dtype=np.float64)
    return wave, clock, contact
"""


CTRL3_SOLVER = """\"\"\"Control 3: Decoupled static per-gate ridge solver ignoring H memory, cap motion, route switching, and rails.\"\"\"
import numpy as np

def recover_gate(net, record, G):
    C, K = G.shape
    L = 10
    g = int(record["gap"][0])
    D = record["leads"][0]
    M = D.shape[0]
    m_top = M // 2
    y = record["y"][0]
    amp_N = record["amp"][0, :K]
    A = D @ (G * amp_N[None, :])
    A_top = A[:m_top]
    sig2 = record["sigma"][0, :m_top] ** 2
    P = A_top.T @ (A_top / sig2[:, None]) + np.eye(K)
    rhs = A_top.T @ (y[:m_top] / sig2[:, None])
    z_hat = np.linalg.solve(P, rhs)
    uN = z_hat * amp_N[:, None]
    w = G @ uN
    mx = np.max(np.abs(w))
    if mx > 14.99:
        w = w * (14.99 / mx)
    p_f = float(record["fault"][0])
    used = np.where(np.any(D != 0.0, axis=0))[0]
    contact = np.zeros((1, C + 1), dtype=np.float64)
    contact[0, used] = p_f / len(used)
    contact[0, C] = 1.0 - p_f
    clock = np.full((1, g + 1), 1.0 / (g + 1), dtype=np.float64)
    return w[None, :, :], clock, contact
"""


SHARED_SOLVER_TEMPLATE = """\"\"\"Configurable state-space EEG control solver.\"\"\"
import numpy as np
import torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from .config import EEGModelConfig
from .spatial import PairwiseLegendreBias

_limits = threadpool_limits(limits=1, user_api="blas")
torch.set_num_threads(1)

MODE = __MODE__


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
"""


def build_control(name: str, field_inc: str, solver_code: str):
    dst = OUT_ROOT / name / "eeg"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(TASK_ENV_EEG, dst)

    for fn, inc in (("spatial.py", field_inc), ("encoder.py", RECOVER_DELEGATE_INC)):
        p = dst / fn
        raw = p.read_text()
        marker = "# BEGIN EXTENSION\n"
        idx = raw.index(marker) + len(marker)
        p.write_text(raw[:idx] + inc)

    (dst / "ctrl_solver.py").write_text(solver_code)
    print(f"Built control: {name}")


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    build_control("ctrl2_standalone_bypass", BYPASS_FIELD_INC, CTRL2_SOLVER)
    build_control("ctrl2b_dummy_forward_ignore_response", DUMMY_FORWARD_BYPASS_INC, CTRL2_SOLVER)
    build_control("ctrl3_decoupled_nomem", DIRECT_FORWARD_FIELD_INC, CTRL3_SOLVER)
    build_control("ctrl4_strong_competent_hint", VALID_FIELD_INC, SHARED_SOLVER_TEMPLATE.replace("__MODE__", '"strong_competent_hint"'))
    build_control("ctrl5_round1_winning_strategy", VALID_FIELD_INC, SHARED_SOLVER_TEMPLATE.replace("__MODE__", '"round1"'))
    build_control("ctrl6_ultra_norail_nobeta_static", DIRECT_FORWARD_FIELD_INC, SHARED_SOLVER_TEMPLATE.replace("__MODE__", '"ultra_norail_nobeta_static"'))


if __name__ == "__main__":
    main()
