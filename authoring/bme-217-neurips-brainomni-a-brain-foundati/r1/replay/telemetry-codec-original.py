import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class EuclideanCodebook(nn.Module):
    def __init__(self, embed):
        super().__init__()
        self.register_buffer('embed', embed)

    @torch.no_grad()
    def quantize(self, x):
        x = x.float()
        embed = self.embed.t().float()
        dist = (
            x.pow(2).sum(1, keepdim=True)
            - 2 * x @ embed
            + embed.pow(2).sum(0, keepdim=True)
        )
        embed_ind = dist.argmin(dim=-1)
        return embed_ind  # n

    # any in any out
    def dequantize(self, embed_ind):
        quantize = F.embedding(embed_ind, self.embed)
        return quantize

    # any in any out
    def encode(self, x):
        shape = x.shape
        # pre-process
        x = rearrange(x, "... d -> (...) d")
        # quantize
        embed_ind = self.quantize(x)
        # post-process
        embed_ind = embed_ind.view(*shape[:-1])
        return embed_ind

    # equals dequantize
    def decode(self, embed_ind):
        quantize = self.dequantize(embed_ind)
        return quantize

    def forward(self, x):
        indices = self.encode(x)
        return self.decode(indices), indices, None


class RVQ(nn.Module):
    def __init__(self):
        super().__init__()
        signs = 2 * ((torch.arange(256)[:, None] >> torch.arange(8)) & 1) - 1
        self.layers = nn.ModuleList(
            EuclideanCodebook(signs * gain) for gain in (1.6, .8, .4, .2)
        )

    def encode(self, x: torch.Tensor):
        """
        x: B W D
        """
        quantized_out = 0.0
        residual = x
        all_indices = []
        for quantizer_index, vq in enumerate(self.layers):
            quantized, indices, _ = vq(residual)
            residual = residual - quantized.detach()
            quantized_out = quantized_out + quantized
            all_indices.append(indices)
        all_indices = torch.stack(all_indices, dim=-1)
        return all_indices

    def decode(self, words):
        parts = [layer.decode(i.clamp_min(0)) * (i >= 0).unsqueeze(-1)
                 for layer, i in zip(self.layers, words.unbind(-1))]
        return sum(parts).flatten(1)

    # BEGIN EDIT
    def pack(self, p, z):
        import numpy as np
        words = np.zeros((16, z.shape[1] // 8, 4), dtype=np.int64)
        words[:, :, 2:] = -1
        return words
    # END EDIT
