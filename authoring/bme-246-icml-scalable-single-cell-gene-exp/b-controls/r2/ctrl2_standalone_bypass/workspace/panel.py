"""Compact frozen panel calibration and inference entry point."""

import torch
from nnets import Decoder
from counts import NegativeBinomialTransformerLayer


def checkpoint(seed):
    # Synthetic calibration weights. No training, file access or device moves.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return _assemble()


@torch.no_grad()
def _assemble():
    g, d, m = 96, 32, 12
    dec = Decoder(g, d, d, 1, 1, 0, 0, 0.0, False, 8, 1e-6, "layernorm", False).double()
    head = NegativeBinomialTransformerLayer(n_genes=g, shared_theta=True, n_embed=d).double()

    def noise(*shape):
        return torch.randn(*shape, dtype=torch.float64)

    # Each exemplar contains a fixed number of expression program tokens.
    z = noise(5, 3, m, d) * 0.035
    z[..., :m] += torch.eye(m) * 2
    levels = noise(5, 1, m) * 0.21 + noise(5, 3, m) * 0.12
    for i in range(5):
        levels[i, :, i] += 1.45
        levels[i, :, (i + 1) % 5] += 0.45
    levels[:, 1, 5:7] += 1.28
    levels[:, 2, 7:9] += 1.28
    levels[:, 0, 9] += 0.85
    z[..., m] = levels
    z[..., m + 1] = -levels
    z[..., -1] = 2.5
    z[..., -2] = -2.5
    emb = dec.gene_embedding.weight
    emb.copy_(noise(g + 1, d) * 0.16)
    emb[1:, :m] += torch.eye(m).repeat(8, 1)[torch.randperm(g)] * 2.2
    emb[1:, -1] = noise(g) * 0.85
    dec.decoder_latent_input[1].weight.copy_(torch.eye(d))
    block = dec.decoder_cross_attention
    att = block.attn
    att.c_attn.weight.zero_()
    att.c_attn.weight[:m, :m] = torch.eye(m) * 1.9
    att.c_attn.weight[d + d - 1, m : m + 2] = torch.tensor([0.48, -0.48])
    att.c_attn_q.weight.copy_(torch.eye(d) * 1.9)
    att.c_proj.weight.copy_(torch.eye(d))
    block.mlp.c_proj.weight.mul_(0.55)
    head.params.weight.zero_()
    head.params.weight[0, -1] = 1.0
    head.params.bias.zero_()
    head.theta.weight.copy_(noise(g + 1, 1).clamp(-2, 2) * 0.55 + 0.85)
    return dec.eval(), head.eval(), z.reshape(15, m, d)


def profiles(dec, head, latent, genes):
    q = genes.expand(len(latent), -1)
    return head(dec(latent, q), q, 1.0)


def run(seed, genes, assay):
    dec, head, latent = checkpoint(seed)
    return dec.reconstruct(head, latent, genes, assay)
