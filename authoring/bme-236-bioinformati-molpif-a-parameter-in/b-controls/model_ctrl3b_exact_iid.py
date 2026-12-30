# SPDX-License-Identifier: GPL-3.0-only
# Modified 2026-12-30. CPU conditional inference with finite support.
import numpy as np
import torch
import torch.nn.functional as F
from .bridge import BFNBase
from .common import GaussianSmearing


class ScoreModel(BFNBase):
    num_classes = 13
    sigma1_coord = torch.tensor(0.009, dtype=torch.float64)

    def observe(self, t, ligand_pos, ligand_v, gen_flag_lig):
        K = self.num_classes
        ligand_v = F.one_hot(ligand_v, K).double()
        mu_coord = self.continuous_var_interpolation_update(
            t, x=ligand_pos, sigma1=self.sigma1_coord
        )
        theta = self.discrete_var_interpolation_update(
            t, x=ligand_v, K=K, sigma1=self.sigma1_coord
        )
        mu_coord = mu_coord * gen_flag_lig[..., None] + ligand_pos * (1.0 - gen_flag_lig[..., None])
        theta = theta * gen_flag_lig[..., None] + ligand_v * (1.0 - gen_flag_lig[..., None])
        return mu_coord, theta

    def reconstruct(self, case):
        dist = torch.cdist(torch.from_numpy(case["xyz"]), torch.from_numpy(case["pocket"]),
                           compute_mode="donot_use_mm_for_euclid_dist")
        contacts = GaussianSmearing().double()(dist)[:, 10].reshape(dist.shape).numpy()
        mass, bonds = self.interdependency_modeling(case)
        poses, labels = self.sample(case, contacts, mass, bonds)
        return dict(mass=np.asarray(mass), bonds=np.asarray(bonds),
                    poses=np.asarray(poses), labels=np.asarray(labels))

    def interdependency_modeling(self, case):
        import ctypes, os
        import numpy as np
        lib = _get_dp_lib()
        xyz = case["xyz"]; kinds = case["kinds"]; graph = case["graph"]
        prior = np.ascontiguousarray(case["prior"], dtype=np.float64)
        t = float(case["time"]); scale = float(case["scale"])
        obs = case["obs"]; simplex = case["simplex"]
        H, L, _ = xyz.shape; N = obs.shape[0]
        v = 0.009 ** t
        mean_pos = ((1.0 - v) / scale) * xyz[:, :N, :]
        diff = obs[None, :, None, :] - mean_pos[:, None, :, :]
        logL = -0.5 / v * np.sum(diff * diff, axis=-1) + ((1.0 - v) * np.log(simplex[:, kinds[:N]]))[None, :, :]
        logL = np.ascontiguousarray(logL, dtype=np.float64)
        adj = np.ascontiguousarray(graph[:N, :N], dtype=np.int32)
        mass = np.empty((H, N, N), dtype=np.float64)
        bonds = np.empty((N, N), dtype=np.float64)
        pprob = np.empty((H,), dtype=np.float64)
        lib.exact_posterior(
            H, N,
            logL.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            prior.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            adj.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            mass.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bonds.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pprob.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return mass, bonds

    def sample(self, case, contacts, mass, bonds):
        return _sample_impl(case, contacts, mass, bonds)


_DP_LIB = None
def _get_dp_lib():
    global _DP_LIB
    if _DP_LIB is None:
        import ctypes, os
        _DP_LIB = ctypes.CDLL("/workspace/_bctrl_dp.so")
        _DP_LIB.exact_posterior.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        _DP_LIB.exact_posterior.restype = ctypes.c_int
    return _DP_LIB

def _sample_impl(case, contacts, mass, bonds):
    import hashlib
    xyz = case["xyz"]; kinds = case["kinds"]; prior = case["prior"]
    t = float(case["time"]); scale = float(case["scale"])
    obs = case["obs"]; simplex = case["simplex"]
    H, L, _ = xyz.shape; N = obs.shape[0]
    v = 0.009 ** t
    mean_pos = ((1.0 - v) / scale) * xyz[:, :N, :]
    diff = obs[None, :, None, :] - mean_pos[:, None, :, :]
    logL = -0.5 / v * np.sum(diff * diff, axis=-1) + ((1.0 - v) * np.log(simplex[:, kinds[:N]]))[None, :, :]
    seed = int.from_bytes(hashlib.sha256(obs.tobytes() + simplex.tobytes()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    num_masks = 1 << N; full = num_masks - 1
    by_pop = [[] for _ in range(N + 1)]
    for s in range(num_masks): by_pop[s.bit_count()].append(s)
    F_all = []; W_all = []; logZ = np.empty(H)
    for h in range(H):
        Lh = logL[h]
        rmax = Lh.max(axis=1, keepdims=True)
        Wh = np.exp(Lh - rmax)
        F = np.zeros(num_masks); F[0] = 1.0
        for k in range(N):
            wrow = Wh[k]
            for s in by_pop[k]:
                fs = F[s]
                if fs == 0.0: continue
                avail = full ^ s
                while avail:
                    bit = avail & -avail; a = bit.bit_length() - 1
                    F[s | bit] += fs * wrow[a]; avail ^= bit
        F_all.append(F); W_all.append(Wh)
        logZ[h] = np.log(prior[h]) + float(rmax.sum()) + np.log(max(F[full], 1e-300))
    ph = np.exp(logZ - logZ.max()); ph /= ph.sum()
    poses = rng.choice(H, size=8, p=ph).astype(np.int64)
    labels = np.empty((8, N), dtype=np.int64)
    for m in range(8):
        h = int(poses[m]); F = F_all[h]; Wh = W_all[h]; s = full
        for k in range(N - 1, -1, -1):
            opts = []; wts = []; tmp = s
            while tmp:
                bit = tmp & -tmp; a = bit.bit_length() - 1
                opts.append(a); wts.append(F[s ^ bit] * Wh[k, a]); tmp ^= bit
            wts = np.array(wts); tot = wts.sum()
            a = opts[0] if tot <= 0 else opts[int(rng.choice(len(opts), p=wts / tot))]
            labels[m, k] = a; s ^= (1 << a)
    return poses, labels
