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
        xyz = case["xyz"]
        H, L, _ = xyz.shape
        N = case["obs"].shape[0]
        t = float(case["time"])
        scale = float(case["scale"])
        v = 0.009 ** t
        obs = case["obs"]
        simplex = case["simplex"]
        kinds = case["kinds"][:N]
        x3 = xyz[:, :N, :]
        mean_obs = (1.0 - v) * x3 / scale
        U_obs = -0.5 / v * np.sum((obs[None, :, None, :] - mean_obs[:, None, :, :]) ** 2, axis=-1)
        U_simp = (1.0 - v) * np.log(simplex)[:, kinds][None, :, :]
        U = U_obs + U_simp
        # Sinkhorn doubly-stochastic approximation per h
        mass = np.zeros((H, N, N), dtype=np.float64)
        lp = np.log(case["prior"])
        w_h = np.zeros(H, dtype=np.float64)
        for h in range(H):
            M = U[h] - np.max(U[h])
            K = np.exp(M) + 1e-300
            for _ in range(25):
                K /= np.sum(K, axis=1, keepdims=True)
                K /= np.sum(K, axis=0, keepdims=True)
            mass[h] = K
            w_h[h] = lp[h] + np.sum(K * U[h])
        w_h -= np.max(w_h)
        ph = np.exp(w_h)
        ph /= np.sum(ph)
        mass *= ph[:, None, None]
        m_avg = np.sum(mass, axis=0)
        G = case["graph"][:N, :N].astype(np.float64)
        bonds = m_avg @ G @ m_avg.T
        np.fill_diagonal(bonds, 0.0)
        bonds = np.clip(bonds, 0.0, 1.0)
        return mass, bonds

    def sample(self, case, contacts, mass, bonds):
        H, N, _ = mass.shape
        ph = np.sum(mass, axis=(1, 2)) / N
        h_best = int(np.argmax(ph))
        # Greedy permutation from marginal mass (ignores restraint support!)
        M = mass[h_best].copy()
        used = set()
        perm = []
        for i in range(N):
            best_a = max((a for a in range(N) if a not in used), key=lambda a: M[i, a])
            perm.append(best_a)
            used.add(best_a)
        poses = np.full((8,), h_best, dtype=np.int64)
        labels = np.tile(np.array(perm, dtype=np.int64), (8, 1))
        return poses, labels
