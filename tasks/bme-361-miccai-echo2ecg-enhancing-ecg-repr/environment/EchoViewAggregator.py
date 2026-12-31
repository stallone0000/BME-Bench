from typing import Optional
import numpy as np
import torch
from torch import nn
from layers import AttentionPooling


class EchoViewAggregator(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = AttentionPooling(4, 1).double()
        mha = self.aggregator.mha
        with torch.no_grad():
            mha.in_proj_weight.zero_()
            mha.in_proj_weight[0, 3] = 2
            mha.in_proj_weight[4, 0] = 1
            mha.in_proj_weight[8:] = torch.eye(4)
            mha.out_proj.weight.copy_(torch.eye(4))
            mha.in_proj_bias.zero_()
            mha.out_proj.bias.zero_()

    def project(self, views, pad):
        """Return one [attention logit, EDV, ESV] per slot."""
        raise NotImplementedError

    def forward(self, view_features: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """
        Generates the study embedding by aggregating view features.

        Args:
            view_features (torch.Tensor): Image features from the view encoder.
                                          Shape: (B, max_num_views, D)
            mask (torch.Tensor, optional): Boolean mask where True indicates padding/missing views.
                                           Shape: (B, max_num_views)
                                           If None, all views are treated as present.

        Returns:
            torch.Tensor: The final study embedding (B, study_embedding_dim)
        """

        study_embedding = self.aggregator(view_features, mask)

        return study_embedding
