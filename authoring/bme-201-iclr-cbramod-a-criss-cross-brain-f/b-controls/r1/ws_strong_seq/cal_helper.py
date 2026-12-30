"""Shared exact autograd calibration helper for Role B controls (blind to solution/)."""
from __future__ import annotations

import torch


def exact_pullback(encoder, embedded: torch.Tensor, probes: torch.Tensor) -> torch.Tensor:
    M = probes.shape[0]
    with torch.enable_grad():
        emb = embedded.detach().clone().requires_grad_(True)
        out = encoder(emb)[0]
        rows = []
        for m in range(M):
            g = torch.autograd.grad(out, emb, probes[m], retain_graph=(m < M - 1))[0][0]
            rows.append(g)
        return torch.stack(rows, dim=0).detach()


def exact_vgrad(patch_embedding, pilot: torch.Tensor, mask: torch.Tensor, cotangent: torch.Tensor) -> torch.Tensor:
    M = cotangent.shape[0]
    with torch.enable_grad():
        p = pilot.detach().clone().requires_grad_(True)
        emb = patch_embedding(p / 100.0, mask)[0]
        rows = []
        for m in range(M):
            g = torch.autograd.grad(emb, p, cotangent[m], retain_graph=(m < M - 1))[0][0]
            rows.append(g)
        return torch.stack(rows, dim=0).detach()
