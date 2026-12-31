# Modified for offline signal recovery. See NOTICE and LICENSE.
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class HierarchyConsistencyLoss(nn.Module):
    """
    Hierarchy Consistency Loss for hierarchical classification.

    Ensures predictions at finer granularity levels are consistent
    with predictions at coarser levels through KL-divergence constraints.

    Hierarchy:
      Level 1 (Binary):  Healthy vs Pathological
      Level 2 (Coarse):  Healthy vs Neuro vs Ortho
      Level 3 (Fine):    HS, CVA, PD, CIPN, RIL, KOA, HOA, ACL
    """

    # Label hierarchy mappings
    FINE_TO_COARSE = {
        0: 0,  # HS -> Healthy
        1: 1, 2: 1, 3: 1, 4: 1,  # CVA/PD/CIPN/RIL -> Neuro
        5: 2, 6: 2, 7: 2  # KOA/HOA/ACL -> Ortho
    }

    COARSE_TO_BINARY = {
        0: 0,  # Healthy -> Healthy
        1: 1, 2: 1  # Neuro/Ortho -> Pathological
    }

    def __init__(self, weight: float = 0.1):
        super().__init__()
        self.weight = weight

        # Create mapping matrices
        fine_to_coarse = torch.zeros(8, 3)
        for fine, coarse in self.FINE_TO_COARSE.items():
            fine_to_coarse[fine, coarse] = 1
        self.register_buffer('fine_to_coarse_mat', fine_to_coarse)

        coarse_to_binary = torch.zeros(3, 2)
        for coarse, binary in self.COARSE_TO_BINARY.items():
            coarse_to_binary[coarse, binary] = 1
        self.register_buffer('coarse_to_binary_mat', coarse_to_binary)

    def forward(
        self,
        binary_logits: torch.Tensor,
        coarse_logits: torch.Tensor,
        fine_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute bidirectional hierarchy consistency loss.

        1. Fine -> Coarse: marginalized fine probs should match coarse probs
        2. Coarse -> Binary: marginalized coarse probs should match binary probs
        """
        fine_probs = F.softmax(fine_logits, dim=-1)
        coarse_probs = F.softmax(coarse_logits, dim=-1)
        binary_probs = F.softmax(binary_logits, dim=-1)

        # Marginalize fine probs to coarse
        fine_to_coarse = torch.matmul(fine_probs, self.fine_to_coarse_mat)

        # Marginalize coarse probs to binary
        coarse_to_binary = torch.matmul(coarse_probs, self.coarse_to_binary_mat)

        # KL divergences (symmetrized)
        loss_fine_coarse = self._symmetric_kl(fine_to_coarse, coarse_probs)
        loss_coarse_binary = self._symmetric_kl(coarse_to_binary, binary_probs)

        return self.weight * (loss_fine_coarse + loss_coarse_binary)

    def _symmetric_kl(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Symmetrized KL divergence."""
        eps = 1e-10
        kl_pq = F.kl_div(
            torch.log(p + eps), q, reduction='batchmean'
        )
        kl_qp = F.kl_div(
            torch.log(q + eps), p, reduction='batchmean'
        )
        return 0.5 * (kl_pq + kl_qp)

    def reconcile(self, heads):
        """Return binary, coarse and fine probabilities for each window."""
        raise NotImplementedError
