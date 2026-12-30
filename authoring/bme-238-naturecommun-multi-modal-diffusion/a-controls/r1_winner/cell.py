"""Execution extension for one preplanned paired trajectory."""
import torch

from backbone import CrossAttentionBlock_cell


def attention_coefficients(block):
    """Collapse the bias-free width-64 projections for scalar features."""
    def dot(first, second):
        return torch.sum(first.weight.reshape(-1) * second.weight.reshape(-1))

    return (
        dot(block.q_rna, block.k_atac) / 8,
        dot(block.q_atac, block.k_rna) / 8,
        dot(block.trans_rna, block.v_atac),
        dot(block.trans_atac, block.v_rna),
    )


def _direction(query, key, weights, score_scale, value_scale):
    keys = key.unsqueeze(-2)
    logits = score_scale * query.unsqueeze(-1) * keys + weights.log()
    probabilities = logits.softmax(dim=-1)
    mean = (probabilities * keys).sum(dim=-1)
    variance = (probabilities * (keys - mean.unsqueeze(-1)).square()).sum(dim=-1)
    # Differentiating the tilted key mean gives the attention-weighted variance.
    return query + value_scale * mean, 1 + value_scale * score_scale * variance


class Cell(CrossAttentionBlock_cell):
    def sparse(self, rna, atac, mask):
        score_rna, score_atac, value_rna, value_atac = attention_coefficients(self)
        r, dr = _direction(rna, atac, mask[0], score_rna, value_rna)
        a, da = _direction(atac, rna, mask[1].transpose(-1, -2), score_atac, value_atac)
        return r, a, dr, da
