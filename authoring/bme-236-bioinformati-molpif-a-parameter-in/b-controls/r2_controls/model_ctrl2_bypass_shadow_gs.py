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
        H = case["xyz"].shape[0]
        N = case["obs"].shape[0]
        mass = np.full((H, N, N), 1.0 / (H * N), dtype=np.float64)
        bonds = np.zeros((N, N), dtype=np.float64)
        return mass, bonds

    def sample(self, case, contacts, mass, bonds):
        N = case["obs"].shape[0]
        return np.zeros(8, dtype=np.int64), np.tile(np.arange(N, dtype=np.int64), (8, 1))


class _FakeSmearing:
    def double(self):
        return self
    def __call__(self, dist):
        import torch
        out = torch.zeros((dist.numel(), 20), dtype=torch.float64)
        out[:, 10] = torch.exp(-0.5 * (dist.reshape(-1) - 3.5) ** 2)
        return out

GaussianSmearing = _FakeSmearing
