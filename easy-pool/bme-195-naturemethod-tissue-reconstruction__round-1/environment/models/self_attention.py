"""Section encoder. Edit SelfAttention in this file."""
import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, data):
        super().__init__()
        self.data = data
        self.lin_node_features = nn.Identity()
        self.transform_positions_for_attn_mlp = nn.Identity()
        self.concatenated_features = nn.Identity()
        self.attention = nn.Identity()

    def transform_positions_for_attention(self, positions, node_mask):
        positions = positions * node_mask
        norm_positions = torch.norm(positions, dim=-1, keepdim=True)
        normalized_position = positions / (norm_positions + 1e-7)
        transformed_positons = self.transform_positions_for_attn_mlp(
            normalized_position
        )
        return transformed_positons

    def transform_node_features(self, node_features, positions, diffusion_time,
                                node_mask, e_mask1=None, e_mask2=None):
        transformed_X = self.lin_node_features(node_features)
        transformed_delta = self.transform_positions_for_attention(positions, node_mask)
        transformed_time = diffusion_time.unsqueeze(1).expand(
            -1, node_features.size(1), -1
        )
        concatenated_features = torch.cat(
            [transformed_X, transformed_delta, transformed_time], dim=-1
        )
        concatenated_features = self.concatenated_features(concatenated_features)
        head_outputs = self.attention(concatenated_features)
        return head_outputs

    def encode(self, features):
        # TODO: infer a section-specific molecular spatial representation.
        return features[0, :, :-3].numpy()
