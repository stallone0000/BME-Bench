"""Section denoiser. Edit Model in this file."""
import numpy as np
import torch
from torch import nn
from models.self_attention import SelfAttention


class Model(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.self_attn = SelfAttention(data)
        self.mlp_in_node_features = nn.Identity()
        self.mlp_in_diffusion_time = nn.Identity()
        self.output_dimensions_diffusion_time = 1

    def forward(self, data):
        node_mask = data.node_mask
        node_features = data.node_features
        diffusion_time = data.diffusion_time
        positions = data.positions
        add_diffusion_time_to_out = diffusion_time[
            ..., : self.output_dimensions_diffusion_time
        ]
        features = self.self_attn.transform_node_features(
            self.mlp_in_node_features(node_features), positions,
            self.mlp_in_diffusion_time(add_diffusion_time_to_out),
            node_mask.unsqueeze(-1)
        )
        if data.t == 8:
            self.context = self.self_attn.encode(features)
        return self.readout(self.context, data)

    def readout(self, context, data):
        # TODO: infer clean query positions and assimilate available captures.
        m = len(self.data['anchor'])
        return np.broadcast_to(self.data['anchor'].mean(0),
                               (context.shape[0] - m, 2)).copy()
