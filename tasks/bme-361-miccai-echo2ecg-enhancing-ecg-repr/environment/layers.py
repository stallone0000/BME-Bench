from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class CLIPLoss(nn.Module):
  def __init__(
        self,
        temperature: float,
        lambda_0: float = 0.5,
        learnable_temperature: bool = False
    ) -> None:
    super(CLIPLoss, self).__init__()

    self.learnable_temperature = learnable_temperature
    if self.learnable_temperature:
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / temperature))
    else:
        self.temperature = temperature
    self.cross_entropy = nn.CrossEntropyLoss(reduction='mean')

    if lambda_0 > 1 or lambda_0 < 0:
      raise ValueError('lambda_0 must be a float between 0 and 1.')
    self.lambda_0 = lambda_0
    self.lambda_1 = 1 - lambda_0

  def forward(self, ecg_token_dict: dict, echo_token_dict: dict):
    ecg_global_token_aligned = ecg_token_dict['ecg_global_token_aligned']
    echo_global_token_aligned = echo_token_dict['echo_global_token_aligned']

    # normalize the embedding onto the unit hypersphere
    out0 = F.normalize(ecg_global_token_aligned, dim=1) # (B, D)
    out1 = F.normalize(echo_global_token_aligned, dim=1) # (B, D)

    if self.learnable_temperature:
        self.logit_scale.data.clamp_(0, 4.6052)
        logit_scale = self.logit_scale.exp()
        logits = torch.matmul(out0, out1.T) * logit_scale
    else:
        logits = torch.matmul(out0, out1.T) / self.temperature # (B, B)
    labels = torch.arange(len(out0), device=out0.device)

    loss_0 = self.lambda_0 * self.cross_entropy(logits, labels)
    loss_1 = self.lambda_1 * self.cross_entropy(logits.T, labels)
    loss = loss_0 + loss_1

    return loss

class AttentionPooling(nn.Module):
    """
    Attention Pooling class for global token
    """
    def __init__(self, embed_dim: int, num_heads: int) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True
        )

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: [batch, seq_len, embed_dim]
            mask: [batch, seq_len] (float tensor, 1 where padding)
        """
        # 1. Calculate the Query (mean of ONLY valid views)
        if attn_mask is not None:
            # Create mask where 0 is padding, 1 is valid
            inv_attn_mask = 1 - attn_mask
            valid_float = inv_attn_mask.unsqueeze(-1) # [B, seq_len, 1]

            # Sum up valid views and divide by the count of valid views
            q = (x * valid_float).sum(dim=1, keepdim=True)
            num_valid = valid_float.sum(dim=1, keepdim=True).clamp(min=1)
            q = q / num_valid # [B, 1, D]
            mha_key_mask = attn_mask.bool()
        else:
            q = x.mean(dim=1, keepdim=True)
            mha_key_mask = None

        # 2. Key and Value are the original sequence
        k = x
        v = x

        # 3. Perform MHA with key_padding_mask
        # key_padding_mask: [B, seq_len]. True values are ignored.
        attn_output, attn_weights = self.mha(q, k, v, key_padding_mask=mha_key_mask)

        # 4. Remove the sequence dimension
        x = attn_output.squeeze(dim=1) # [B, embed_dim]

        return x

