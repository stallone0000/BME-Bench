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

def _dirichlet_kl(q, r):
    from scipy.special import gammaln, digamma
    a1 = 0.64 * q + 0.36 / 13.0
    a2 = 0.64 * r + 0.36 / 13.0
    return np.sum(gammaln(a2) - gammaln(a1) + (a1 - a2) * digamma(a1), axis=-1)

def _targets(case, contacts, mass, bonds):
    N = case["obs"].shape[0]
    xyz_f = np.ascontiguousarray(case["xyz"][:, :N, :], dtype=np.float64)
    con_f = np.ascontiguousarray(contacts[:, :N, :], dtype=np.float64)
    kinds_f = np.ascontiguousarray(case["kinds"][:N], dtype=np.int32)
    onehot = np.eye(13, dtype=np.float64)[kinds_f]
    adj_i = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.int32)
    muX = np.ascontiguousarray(np.einsum("hia,had->id", mass, xyz_f), dtype=np.float64)
    varX = max(1e-8, float(np.einsum("hia,hiad->", mass, (xyz_f[:, None, :, :] - muX[None, :, None, :]) ** 2)))
    muY = np.ascontiguousarray(mass.sum(axis=0) @ onehot, dtype=np.float64)
    eye13 = np.eye(13, dtype=np.float64)
    varY = max(1e-8, float(np.sum(muY * _dirichlet_kl(eye13[None, :, :], muY[:, None, :]))))
    muB = np.ascontiguousarray(bonds, dtype=np.float64)
    varB = max(1e-8, float(np.sum(muB * (1.0 - muB))))
    muR = np.ascontiguousarray(np.einsum("hia,hap->ip", mass, con_f), dtype=np.float64)
    varR = max(1e-8, float(np.einsum("hia,hiap->", mass, (con_f[:, None, :, :] - muR[None, :, None, :]) ** 2)))
    return xyz_f, con_f, kinds_f, adj_i, muX, varX, muY, varY, muB, varB, muR, varR

def _greedy_init(mass):
    from scipy.optimize import linear_sum_assignment
    H, N, _ = mass.shape
    pose_p = mass.sum((1, 2)) / N
    raw = pose_p * 8.0
    counts = np.floor(raw).astype(int)
    rem = 8 - int(counts.sum())
    if rem > 0:
        counts[np.argsort(-(raw - counts))[:rem]] += 1
    poses = np.ascontiguousarray(np.repeat(np.arange(H), counts), dtype=np.int32)
    rem_m = mass.copy() * 8.0
    labels = np.zeros((8, N), dtype=np.int32)
    for s in range(8):
        _, col = linear_sum_assignment(-rem_m[poses[s]] - 0.1 * rem_m.sum(0))
        labels[s] = col
        for i in range(N):
            rem_m[poses[s], i, col[i]] -= 1.0
    return poses, labels

_SA_LIB = None
def _sample_impl(case, contacts, mass, bonds):
    global _SA_LIB
    import ctypes
    if _SA_LIB is None:
        _SA_LIB = ctypes.CDLL("/workspace/_bctrl_sa.so")
        _SA_LIB.sa_refine_ensemble.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ]
    H, N, _ = mass.shape; P = case["pocket"].shape[0]
    xyz_f, con_f, kinds_f, adj_i, muX, varX, muY, varY, muB, varB, muR, varR = _targets(case, contacts, mass, bonds)
    init_p, init_l = _greedy_init(mass)
    onehot = np.eye(13, dtype=np.float64)[kinds_f]
    adj_f = adj_i.astype(np.float64)
    best_obj = 1e30; best_p = None; best_l = None
    for r in range(2):
        poses = init_p.copy(); labels = init_l.copy()
        _SA_LIB.sa_refine_ensemble(
            H, N, P,
            xyz_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            con_f.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            kinds_f.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            adj_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            muX.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varX,
            muY.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varY,
            muB.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varB,
            muR.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), varR,
            225.4428341384863, 20.618556701030926, 26.17801047120419, 66.006600660066, 45000, 10007 + 7919 * r,
            poses.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            labels.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
        avgX = np.mean([xyz_f[poses[s], labels[s]] for s in range(8)], axis=0)
        avgY = np.mean([onehot[labels[s]] for s in range(8)], axis=0)
        avgB = np.mean([adj_f[np.ix_(labels[s], labels[s])] for s in range(8)], axis=0)
        avgR = np.mean([con_f[poses[s], labels[s]] for s in range(8)], axis=0)
        obj = (225.4428341384863 * float(np.sum((avgX - muX)**2)) / varX
             + 20.618556701030926 * float(np.sum(_dirichlet_kl(avgY, muY))) / varY
             + 26.17801047120419 * float(np.sum((avgB - muB)**2)) / varB
             + 66.006600660066 * float(np.sum((avgR - muR)**2)) / varR)
        if obj < best_obj:
            best_obj = obj; best_p = poses; best_l = labels
    return best_p, best_l
