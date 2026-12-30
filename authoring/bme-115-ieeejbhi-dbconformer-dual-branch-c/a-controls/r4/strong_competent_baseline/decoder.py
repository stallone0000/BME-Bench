"""Single-trial monitor. Extend forward to export the telemetry in CONTRACT.md."""
from blocks import Backbone
import torch


class Monitor(Backbone):
    def forward(self, x):
        x = x.squeeze(1)
        x_embed = self.embedding(x)
        x_embed_spatial = self.channel_embedding(x)
        x_embed = x_embed + self.pos_embedding_temporal
        x_embed_spatial = x_embed_spatial + self.pos_embedding_spatial
        x_temporal = self.temporal_transformer(x_embed)
        x_spatial = self.spatial_transformer(x_embed_spatial)
        x_t = x_temporal.mean(dim=1)
        attn_scores = self.spatial_attn_pool(x_spatial)
        attn_weights = torch.softmax(attn_scores, dim=1)
        x_s = torch.sum(attn_weights * x_spatial, dim=1)
        x_fused = torch.cat([x_t, x_s], dim=-1)
        _, out = self.classifier(x_fused)
        return x_temporal, attn_weights.squeeze(-1), out
