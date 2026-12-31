# This code is based on the original work by AI21 Labs Ltd. and HuggingFace Inc.,
# which is derived from EleutherAI's GPT-NeoX library and the GPT-NeoX/OPT implementations.
# Modified by AILS Lab. Further modified here for CPU panel inference and fixed projections.

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import numpy as np
import torch
from torch import nn


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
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


class Fusion(nn.Module):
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
                (kv_idx >= orig_seq_len) & (q_idx < orig_seq_len) & (kv_idx >= orig_seq_len + q_idx + 2 * 1)
            )
            mask3 = (
                (kv_idx < orig_seq_len) & (q_idx >= orig_seq_len) & (q_idx >= kv_idx + orig_seq_len + 2 * 1)
            )
            mask4 = (kv_idx >= orig_seq_len) & (q_idx >= orig_seq_len) & (q_idx <= kv_idx)

            # Combine all mask conditions
            mask = mask1 | mask2 | mask3 | mask4
            return mask
        pos = torch.arange(q_len)
        target = pos % orig_seq_len + torch.where(pos < orig_seq_len, 1, -1)
        dist = (target[:, None] - pos % orig_seq_len).abs() - 1
        valid = visibility(None, None, pos[:, None], pos)
        scores = (-2.6 * dist).masked_fill(~valid, -torch.inf)
        attn_output = scores.softmax(-1) @ value_states
        attn_output = attn_output[:, :, :, :self.head_dim]

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
        attn_output = self.o_projs[0](attn_output)
        return self.final_fusion_repos_formasked(attn_output)

    def final_fusion_repos_formasked(self, hidden_states):
        """
        Work for repose the predicted token position regarding the the final fused bidirectional hidden states.
        """
        b, l, h = hidden_states.shape
        mid_len = l // 2
        assert mid_len > 2 * 1, "sequence length must be larger than 2 * 1 for final fusion."

        fused_hidden_states = torch.zeros(b, mid_len, h, dtype=hidden_states.dtype, device=hidden_states.device)

        head_indices = torch.arange(1, device=hidden_states.device)
        fused_hidden_states[:, head_indices, :] = hidden_states[:, mid_len + 1 + head_indices, :]

        middle_indices = torch.arange(mid_len - (2 * 1), device=hidden_states.device)
        fused_hidden_states[:, 1 + middle_indices, :] = hidden_states[:, middle_indices, :] + hidden_states[:, mid_len + 1 + middle_indices + 1, :]

        tail_indices = torch.arange(1, device=hidden_states.device)
        fused_hidden_states[:, mid_len - 1 - tail_indices, :] = hidden_states[:, mid_len - 1 - 1 - tail_indices, :]

        return fused_hidden_states

    def encode(self, panel, signal, flags, calibration):
        """Supply two inclusive directional streams in physical cycle order."""
        cal_panel, cal_signal, cal_flags, cal_states = calibration
        C, T_cal, _ = cal_signal.shape
        B, T, _ = signal.shape
        s = cal_states[:, :, 0]
        h = cal_states[:, :, 1]
        d = cal_states[:, :, 2]
        b = cal_panel[np.arange(C)[:, None], s, np.arange(T_cal)[None, :] + h]
        valid = np.all(np.isfinite(cal_signal), axis=-1)
        yv, bv, dv = cal_signal[valid], b[valid], d[valid]
        means = np.zeros((4, 5, 4), dtype=np.float64)
        vars_ = np.ones((4, 5, 4), dtype=np.float64)
        for bi in range(4):
            for di in range(5):
                m = (bv == bi) & (dv == di)
                if m.sum() >= 2:
                    means[bi, di] = yv[m].mean(axis=0)
                    vars_[bi, di] = np.maximum(yv[m].var(axis=0), 0.1)
        # Compute per-cycle independent log-likelihoods at cycle i and emit directly into left[i] and right[i]
        v_q = np.all(np.isfinite(signal), axis=-1)
        yq = np.where(v_q[:, :, None], signal, 0.0)
        ll_bd = -0.5 * np.sum(((yq[:, :, None, None, :] - means[None, None, :, :, :]) ** 2) / vars_[None, None, :, :, :] + np.log(vars_[None, None, :, :, :]), axis=-1)
        ll_bd = np.where(v_q[:, :, None, None], ll_bd, 0.0)
        t_idx = np.arange(T)
        base_sh = np.stack([
            panel[:, :, t_idx + 0].transpose(0, 2, 1),
            panel[:, :, t_idx + 1].transpose(0, 2, 1),
            panel[:, :, t_idx + 2].transpose(0, 2, 1),
        ], axis=-1)
        ll_z = ll_bd[np.arange(B)[:, None, None, None], np.arange(T)[None, :, None, None], base_sh, :].reshape(B, T, 120)
        ll_z = ll_z - np.max(ll_z, axis=-1, keepdims=True)
        ll_z = np.clip(ll_z, -30.0, 0.0).astype(np.float32)
        return (ll_z.copy(), ll_z.copy())
