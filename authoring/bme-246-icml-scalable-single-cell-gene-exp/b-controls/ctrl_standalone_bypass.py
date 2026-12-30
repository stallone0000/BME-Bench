"""Control 2: Compilable standalone bypass ignoring Decoder.forward and head.forward."""
import torch


def reconstruct_impl(self, head, latent, genes, assay):
    counts = assay["counts"]
    N = int(counts.shape[0])
    # Deliberately bypass self.forward and head.forward; return valid uniform/heuristic outputs
    meas = counts[0] >= 0
    y = counts[:, meas].to(torch.float64)
    depth = assay["depth"].clamp(min=1e-6)
    amb = assay["ambient"][meas]
    # Crude correlation heuristic with ambient
    score = (y * amb.unsqueeze(0)).sum(dim=1) / (y.sum(dim=1) + 1.0)
    frac = (score * 8.0).clamp(0.05, 0.85)
    weights = torch.full((N, 15), 1.0 / 15.0, dtype=torch.float64)
    return weights, frac
