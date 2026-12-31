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
from scipy.cluster.vq import kmeans2

def _project_7_means(V_fine, target_m, init_logits):
    M_mat = torch.cat([V_fine[0, :, :3].T, V_fine[:, :, 3]], dim=0).detach().numpy()
    t = target_m.detach().numpy()
    A = M_mat - t[:, None]
    u0 = np.clip(init_logits.detach().numpy().copy(), -15.0, 15.0)
    u0 -= u0.mean()
    lam = np.zeros(7, dtype=np.float64)
    for _ in range(60):
        u = u0 + lam @ A
        um = np.max(u)
        e = np.exp(u - um)
        b = e / np.sum(e)
        g = A @ b
        if np.max(np.abs(g)) < 1e-13:
            break
        H = (A * b[None, :]) @ A.T - np.outer(g, g) + 1e-10 * np.eye(7)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        f0 = um + np.log(np.sum(e))
        alpha = 1.0
        while alpha > 1e-6:
            lam_n = lam + alpha * step
            un = u0 + lam_n @ A
            unm = np.max(un)
            fn = unm + np.log(np.sum(np.exp(un - unm)))
            if np.isfinite(fn) and fn <= f0 + 1e-12:
                lam = lam_n
                break
            alpha *= 0.5
        else:
            break
    u = u0 + lam @ A
    u = np.clip(u - np.mean(u), -20.0, 20.0)
    return torch.from_numpy(u).to(torch.float64)

def calibrate(x, questions, gates, slots):
    """Decoupled baseline k-means + 7-mean conservation (ignores post-mix dipoles & kinetics)."""
    X = x.reshape(4, -1, 8).detach()
    P = X.shape[1]
    feats = X[0, :, :4].numpy()
    centers = np.empty((slots, 4), dtype=np.float64)
    centers[0] = feats[0]
    for k in range(1, slots):
        d2 = np.min(((feats[:, None, :] - centers[None, :k, :]) ** 2).sum(-1), axis=1)
        centers[k] = feats[int(np.argmax(d2))]
    centers, labels = kmeans2(feats, centers, iter=20, minit="matrix")
    field = torch.full((slots, 4 * P), -60.0, dtype=torch.float64)
    counts = np.ones(slots, dtype=np.float64)
    V_fine = torch.zeros((4, slots, 8), dtype=torch.float64)
    for r in range(slots):
        idx = np.where(labels == r)[0]
        if len(idx) == 0:
            idx = np.array([int(np.argmin(((feats - centers[r]) ** 2).sum(1)))])
        counts[r] = float(len(idx))
        d = ((feats[idx] - centers[r]) ** 2).sum(1)
        top = idx[np.argsort(d)[:2]]
        i1 = int(top[0])
        i2 = int(top[1]) if len(top) > 1 else (i1 + 1) % P
        field[r, i1::P] = 10.0
        field[r, i2::P] = 10.0 if len(top) > 1 else -40.0
        w = 0.5 if len(top) > 1 else 1.0
        V_fine[:, r, :] = w * X[:, i1, :] + (1.0 - w) * X[:, i2, :]
    m_fine = torch.from_numpy(np.log(counts / counts.sum())).to(torch.float64)
    target_m = torch.cat([X[0, :, :3].mean(0), X[:, :, 3].mean(1)])
    m_fine = _project_7_means(V_fine, target_m, m_fine)
    masses = torch.zeros(42, dtype=torch.float64)
    masses[:24] = m_fine
    return (field, masses)
