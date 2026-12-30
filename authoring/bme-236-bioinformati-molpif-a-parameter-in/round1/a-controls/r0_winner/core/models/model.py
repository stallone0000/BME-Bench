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
        from .ensemble import infer

        mass, bonds, proposals, neighbors = infer(case)
        self._ensemble_proposals = (case, mass, proposals, neighbors)
        return mass, bonds

    def sample(self, case, contacts, mass, bonds):
        from .ensemble import infer, select

        cached = getattr(self, "_ensemble_proposals", None)
        self._ensemble_proposals = None
        if cached is not None and cached[0] is case and cached[1] is mass:
            _, _, proposals, neighbors = cached
        else:
            _, _, proposals, neighbors = infer(case)
        return select(case, contacts, mass, bonds, proposals, neighbors)
