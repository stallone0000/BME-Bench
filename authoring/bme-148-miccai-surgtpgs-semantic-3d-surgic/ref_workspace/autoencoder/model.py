"""Upgraded blend-safe semantic feature compression autoencoder."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Autoencoder(nn.Module):
    """Compresses D-dimensional vision-language embeddings to 3-channel splattable
    latent codes and decodes linearly alpha-blended 3-channel features back to
    unit-normalized D-dimensional embeddings.
    """

    def __init__(self, encoder_hidden_dims, decoder_hidden_dims, use_agg=True, input_dim=512):
        super().__init__()
        self.use_agg = use_agg
        self.input_dim = int(input_dim)
        self.latent_dim = int(encoder_hidden_dims[-1])
        self.output_dim = int(decoder_hidden_dims[-1])

        enc_layers = []
        in_d = self.input_dim
        for i, out_d in enumerate(encoder_hidden_dims):
            enc_layers.append(nn.Linear(in_d, out_d))
            if i < len(encoder_hidden_dims) - 1:
                enc_layers.append(nn.LayerNorm(out_d))
                enc_layers.append(nn.SiLU(inplace=True))
            in_d = out_d
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = []
        in_d = self.latent_dim
        for i, out_d in enumerate(decoder_hidden_dims):
            dec_layers.append(nn.Linear(in_d, out_d))
            if i < len(decoder_hidden_dims) - 1:
                dec_layers.append(nn.SiLU(inplace=True))
            in_d = out_d
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return F.normalize(z, dim=-1, eps=1e-6)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        out = self.decoder(z)
        return F.normalize(out, dim=-1, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode(x)
        return self.decode(z)
