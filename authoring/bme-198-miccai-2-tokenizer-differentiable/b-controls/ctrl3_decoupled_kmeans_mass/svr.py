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
from . import reader as _reader
from .tta import response as _response

def calibrate(x, questions, gates, slots):
    L = x.shape[1] * x.shape[2]
    x_flat = x.reshape(L, 8)
    with torch.no_grad():
        prior_d = torch.full((questions.shape[0], L), 1.0 / L, dtype=torch.float64)
        zt, yt, jt = _response(x.reshape(1, L, 8), questions, prior_d)
        imp = F.softmax(questions @ x_flat[:, :4].T - math.log(L), dim=-1).mean(0)
        idx = [int(torch.argmax(imp).item())]
        for _ in range(slots - 1):
            d2 = torch.cdist(x_flat, x_flat[idx]).pow(2).min(dim=1).values
            idx.append(int(torch.argmax(d2 * (imp + 1e-4)).item()))
        centers = x_flat[idx].clone()
        for _ in range(10):
            assign = torch.cdist(x_flat, centers).argmin(dim=1)
            for k in range(slots):
                mask = assign == k
                if mask.any():
                    w = imp[mask] + 1e-6
                    centers[k] = (x_flat[mask] * w[:, None]).sum(0) / w.sum()
        ordered = [0]
        rem = set(range(1, slots))
        while rem:
            last = centers[ordered[-1]]
            nxt = min(rem, key=lambda k: (centers[k] - last).pow(2).sum().item())
            ordered.append(nxt)
            rem.remove(nxt)
        centers = centers[ordered]
        assign = torch.cdist(x_flat, centers).argmin(dim=1)
        field = torch.full((slots, L), -30.0, dtype=torch.float64)
        for k in range(slots):
            mask = assign == k
            if mask.any():
                field[k, mask] = 0.0
            else:
                field[k, int(torch.cdist(x_flat, centers[k:k+1]).argmin().item())] = 0.0

    masses = torch.zeros(42, dtype=torch.float64, requires_grad=True)
    wz, wloc, watt, wj = 1.0/0.00585**2, 1.0/0.00730**2, 1.0/0.00494**2, 1.5/0.00645**2
    opt = torch.optim.LBFGS([masses], lr=1.0, max_iter=150, history_size=30, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        m = 20.0 * torch.tanh(masses / 20.0)
        vals, prior = _reader.pack(x, field, m, gates)
        zc, yc, jc = _response(vals, questions, prior)
        loss = (wz*(zc-zt).pow(2).mean() + wloc*(yc[:,:3]-yt[:,:3]).pow(2).mean()
                + watt*(yc[:,3:]-yt[:,3:]).pow(2).mean() + wj*(jc-jt).pow(2).mean())
        loss.backward()
        return loss
    opt.step(closure)
    return field.detach().contiguous(), (20.0 * torch.tanh(masses.detach() / 20.0)).clamp(-20.0, 20.0).contiguous()
