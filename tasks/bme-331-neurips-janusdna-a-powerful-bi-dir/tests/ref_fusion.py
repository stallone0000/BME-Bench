"""Immutable verifier reference copy of the fixed Fusion module and prefix digest."""
import torch
from torch import nn

EXPECTED_PREFIX_LEN = 4724
EXPECTED_PREFIX_SHA256 = "454d43df58137075dea68ae003ba360fe4fd577e20c836119d7fd92fb7f1c951"


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch,
        num_key_value_heads,
        n_rep,
        slen,
        head_dim,
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class ReferenceFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden_size = self.head_dim = 120
        self.num_heads = self.num_key_value_heads = self.num_key_value_groups = 1
        self.o_projs = nn.ModuleList([nn.Identity()])

    def forward(self, hidden_states):
        bsz, q_len, q_hidden_size = hidden_states.size()
        value_states = hidden_states
        value_states = value_states.view(
            bsz,
            q_len,
            self.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
        orig_seq_len = q_len // 2

        def visibility(b, h, q_idx, kv_idx):
            mask1 = (kv_idx < orig_seq_len) & (q_idx < orig_seq_len) & (q_idx >= kv_idx)
            mask2 = (
                (kv_idx >= orig_seq_len)
                & (q_idx < orig_seq_len)
                & (kv_idx >= orig_seq_len + q_idx + 2 * 1)
            )
            mask3 = (
                (kv_idx < orig_seq_len)
                & (q_idx >= orig_seq_len)
                & (q_idx >= kv_idx + orig_seq_len + 2 * 1)
            )
            mask4 = (kv_idx >= orig_seq_len) & (q_idx >= orig_seq_len) & (q_idx <= kv_idx)
            return mask1 | mask2 | mask3 | mask4

        pos = torch.arange(q_len)
        target = pos % orig_seq_len + torch.where(pos < orig_seq_len, 1, -1)
        dist = (target[:, None] - pos % orig_seq_len).abs() - 1
        valid = visibility(None, None, pos[:, None], pos)
        scores = (-2.6 * dist).masked_fill(~valid, -torch.inf)
        attn_output = scores.softmax(-1) @ value_states
        attn_output = attn_output[:, :, :, : self.head_dim]

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_projs[0](attn_output)
        return self.final_fusion_repos_formasked(attn_output)

    def final_fusion_repos_formasked(self, hidden_states):
        b, l, h = hidden_states.shape
        mid_len = l // 2
        assert mid_len > 2 * 1, "sequence length must be larger than 2 * 1 for final fusion."

        fused_hidden_states = torch.zeros(
            b, mid_len, h, dtype=hidden_states.dtype, device=hidden_states.device
        )

        head_indices = torch.arange(1, device=hidden_states.device)
        fused_hidden_states[:, head_indices, :] = hidden_states[:, mid_len + 1 + head_indices, :]

        middle_indices = torch.arange(mid_len - (2 * 1), device=hidden_states.device)
        fused_hidden_states[:, 1 + middle_indices, :] = (
            hidden_states[:, middle_indices, :]
            + hidden_states[:, mid_len + 1 + middle_indices + 1, :]
        )

        tail_indices = torch.arange(1, device=hidden_states.device)
        fused_hidden_states[:, mid_len - 1 - tail_indices, :] = hidden_states[
            :, mid_len - 1 - 1 - tail_indices, :
        ]

        return fused_hidden_states
