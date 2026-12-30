import torch
import torch.nn as nn
import torch.nn.functional as F
from .rma import RelativeMultiheadAttention

class SpatioTemporalAttentionLayer(nn.Module):
    def __init__(self, embed_size, num_heads, attn_type="rma"):
        super(SpatioTemporalAttentionLayer, self).__init__()
        if attn_type == "rma":
            self.spatial_attention = RelativeMultiheadAttention(embed_size, num_heads)
            self.temporal_attention = RelativeMultiheadAttention(embed_size, num_heads)
        else:
            self.spatial_attention = nn.MultiheadAttention(embed_size, num_heads, batch_first=True)
            self.temporal_attention = nn.MultiheadAttention(embed_size, num_heads, batch_first=True)

        self.spatial_attention._reset_parameters()
        self.temporal_attention._reset_parameters()

    def forward(self, x, return_attn=False):
        # x shape: (batch_size, num_frames, num_tokens, embed_size)
        b, t, n, e = x.size()

        # Spatial attention
        x = x.view(b * t, n, e)  # Merge batch and frames for spatial attention
        x, attn_spatial = self.spatial_attention(x, x, x)
        x = x.view(b, t, n, e)

        # Temporal attention
        x = x.permute(0, 2, 1, 3).contiguous()  # Prepare for temporal attention
        x = x.view(b * n, t, e)
        x, attn_temporal = self.temporal_attention(x, x, x)
        x = x.view(b, n, t, e).permute(0, 2, 1, 3).contiguous()  # Restore original shape

        if return_attn:
            return x, attn_spatial, attn_temporal
        return x


class SpatioTemporalSignificanceScoring(nn.Module):
    def __init__(self, embed_size, num_heads, num_layers, attn_type="rma"):
        super(SpatioTemporalSignificanceScoring, self).__init__()
        self.layers = nn.ModuleList(
            [SpatioTemporalAttentionLayer(embed_size, num_heads, attn_type) for _ in range(num_layers)]
        )

    def forward(self, x, return_attn=False):
        attn_maps = {}
        for i, layer in enumerate(self.layers):
            # For illustration, capture attention maps only from the first layer.
            if return_attn and i == 0:
                x, attn_spatial, attn_temporal = layer(x, return_attn=True)
                attn_maps['spatial'] = attn_spatial  # shape: (b*t, n, n)
                attn_maps['temporal'] = attn_temporal  # shape: (b*n, t, t)
            else:
                x = layer(x)
        if return_attn:
            return x, attn_maps
        return x

class DifferentiableTokenSelection(nn.Module):
    def __init__(self, embed_size, top_k, tau=1.0):
        super(DifferentiableTokenSelection, self).__init__()
        # Extend the scoring layer to output top_k scores per token.
        self.score_net = nn.Linear(embed_size, top_k)
        self.top_k = top_k
        self.tau = tau

    def forward(self, x, field=None):
        # x shape: (batch_size, num_frames, num_tokens, embed_size)
        b, t, n, e = x.size()
        # Compute scores per token; output shape: (b, t, n, top_k)
        scores = self.score_net(x) if field is None else field
        scores = scores.view(b, t * n, self.top_k)  # flatten frames and tokens
        # Softmax with temperature over all tokens for each selection head
        weights = F.softmax(scores / self.tau, dim=1)  # (b, t*n, top_k)
        x_flat = x.view(b, t * n, e)  # (b, t*n, e)
        # For each selection head, compute a weighted sum of token embeddings.
        selected_tokens = []
        for r in range(self.top_k):
            w = weights[:, :, r].unsqueeze(-1)  # (b, t*n, 1)
            token_r = torch.sum(w * x_flat, dim=1)  # (b, e)
            selected_tokens.append(token_r.unsqueeze(1))
        selected_tokens = torch.cat(selected_tokens, dim=1)  # (b, top_k, e)
        return selected_tokens

class DynamicMultiScalePooling(nn.Module):
    def __init__(self, embed_size, scales=[1, 2, 4]):
        super(DynamicMultiScalePooling, self).__init__()
        self.scales = scales

    def forward(self, x, gates, masses):
        # x shape: (B, num_tokens, embed_size)
        pooled_outputs = []
        gate_values = []
        for scale in self.scales:
            if x.size(1) >= scale:
                # Apply average pooling (pooling is done along the token dimension)
                pooled = F.avg_pool1d(x.permute(0, 2, 1), kernel_size=scale, stride=scale)
                pooled = pooled.permute(0, 2, 1)  # (B, new_len, embed_size)
                pooled_outputs.append(pooled)
                start = sum(v.size(1) for v in pooled_outputs[:-1])
                m = masses[start:start + pooled.size(1)]
                gate_values.append(gates[:, len(pooled_outputs)-1, None] * m.softmax(0))
        return torch.cat(pooled_outputs, dim=1), torch.cat(gate_values, dim=1)


# === Extension point ===

import math
import numpy as np
from . import reader as _reader
from . import tta as _tta

def calibrate(x, questions, gates, slots):
    """Archived Round-0 winning strategy: dense soft-softmax quadrature fitting z,y,j without 2-sparse or conservation."""
    X = x.reshape(4, -1, 8).detach()
    P = X.shape[1]
    M = questions.shape[0]
    emitted_d = _reader.peak_hold(X)
    prior_d = torch.full((M, P), 1.0 / P, dtype=torch.float64)
    zd, yd, jd = [], [], []
    with torch.no_grad():
        for p in range(4):
            z, y, j = _tta.response(emitted_d[p:p+1], questions, prior_d)
            zd.append(z); yd.append(y); jd.append(j)
    zd, yd, jd = torch.stack(zd), torch.stack(yd), torch.stack(jd)

    feats = X[0, :, :4]
    idx = [0]
    d2 = ((feats - feats[0]) ** 2).sum(-1)
    for _ in range(slots - 1):
        nxt = int(torch.argmax(d2).item())
        idx.append(nxt)
        d2 = torch.minimum(d2, ((feats - feats[nxt]) ** 2).sum(-1))

    logits = torch.full((slots, P), -2.0, dtype=torch.float64)
    for r, ii in enumerate(idx):
        logits[r, ii] = 2.0
    logits.requires_grad_(True)
    masses = torch.zeros(42, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.Adam([logits, masses], lr=0.12)
    for _ in range(120):
        opt.zero_grad()
        W = torch.softmax(logits, dim=1)
        V_fine = torch.einsum("rp,tpc->trc", W, X)
        V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
        V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
        V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
        bf = torch.softmax(masses[:24], dim=0)
        bp = torch.softmax(masses[24:36], dim=0)
        bq = torch.softmax(masses[36:42], dim=0)
        prior = torch.cat([gates[:, 0:1]*bf[None], gates[:, 1:2]*bp[None], gates[:, 2:3]*bq[None]], dim=1)
        loss = 0.0
        for p in range(4):
            z, y, j = _tta.response(V_emit[p:p+1], questions, prior)
            loss = loss + (z - zd[p]).square().mean() + (y - yd[p]).square().mean() + (j - jd[p]).square().mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        s_clamped = (logits - logits.mean(dim=1, keepdim=True)).clamp(-55.0, 55.0)
        field = (s_clamped - math.log(4.0)).unsqueeze(1).repeat(1, 4, 1).reshape(slots, 4 * P).clamp(-60.0, 60.0)
        m_out = masses.detach().clone()
        for sl in (slice(0, 24), slice(24, 36), slice(36, 42)):
            m_out[sl] = (m_out[sl] - m_out[sl].mean()).clamp(-20.0, 20.0)
    return (field.contiguous(), m_out.contiguous())
