"""Execution extension for one preplanned paired trajectory."""
from math import sqrt

import torch
from backbone import CrossAttentionBlock_cell


def attention_coefficients(block):
    scale = sqrt(block.feature_dim)
    return (
        (block.q_rna.weight.flatten() @ block.k_atac.weight.flatten()) / scale,
        (block.q_atac.weight.flatten() @ block.k_rna.weight.flatten()) / scale,
    )


def _update(query, key, receivers, senders, weights, coefficient, value_scale):
    destinations = receivers.expand(query.shape[0], -1)
    keys = key[:, senders]
    logits = coefficient * query[:, receivers] * keys + weights.log()
    # Segment the softmax and moment sums by receiver, using only the edges
    # in the certificate.
    maxima = torch.full_like(query, -torch.inf).scatter_reduce(
        1, destinations, logits, reduce="amax"
    )
    masses = (logits - maxima[:, receivers]).exp()
    zeros = torch.zeros_like(query)
    normalizer = zeros.scatter_add(1, destinations, masses)
    mean = zeros.scatter_add(1, destinations, masses * keys) / normalizer
    squared = (keys - mean[:, receivers]).square()
    variance = zeros.scatter_add(1, destinations, masses * squared) / normalizer
    return query + value_scale * mean, 1 + value_scale * coefficient * variance


class Cell(CrossAttentionBlock_cell):
    def sparse(self, rna, atac, mask):
        coefficient_rna, coefficient_atac = attention_coefficients(self)
        value_rna = self.trans_rna.weight.flatten() @ self.v_atac.weight.flatten()
        value_atac = self.trans_atac.weight.flatten() @ self.v_rna.weight.flatten()
        rna_edges, atac_edges = mask[0].nonzero(as_tuple=True)
        rna_state, rna_derivative = _update(
            rna, atac, rna_edges, atac_edges, mask[0, rna_edges, atac_edges],
            coefficient_rna, value_rna,
        )
        atac_state, atac_derivative = _update(
            atac, rna, atac_edges, rna_edges, mask[1, rna_edges, atac_edges],
            coefficient_atac, value_atac,
        )
        return rna_state, atac_state, rna_derivative, atac_derivative
