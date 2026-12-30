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
from scipy.optimize import minimize
from . import reader as _reader
from . import tta as _tta


def _project_conservation(V_fine, target_m, init_logits):
    """Exact damped-Newton dual KL projection enforcing all 7 conservation equalities <= 1e-12."""
    M_mat = torch.cat([V_fine[0, :, :3].T, V_fine[:, :, 3]], dim=0).detach().numpy()  # [7, 24]
    t = target_m.detach().numpy()
    A = M_mat - t[:, None]  # [7, 24]
    u0 = init_logits.detach().numpy().copy()
    u0 = np.clip(u0 - np.mean(u0), -15.0, 15.0)

    lam = np.zeros(7, dtype=np.float64)
    for _ in range(60):
        u = u0 + lam @ A
        um = np.max(u)
        e = np.exp(u - um)
        b = e / np.sum(e)
        g = A @ b
        if np.max(np.abs(g)) < 1e-13:
            break
        # Hessian H = A diag(b) A^T - g g^T
        H = (A * b[None, :]) @ A.T - np.outer(g, g)
        H += 1e-10 * np.eye(7)
        try:
            step = np.linalg.solve(H, -g)
        except np.linalg.LinAlgError:
            break
        # Backtracking line search on dual objective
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
    u = u - np.mean(u)
    if np.max(np.abs(u)) > 20.0:
        u = np.clip(u, -20.0, 20.0)
    return torch.from_numpy(u).to(torch.float64)


def calibrate(x, questions, gates, slots):
    """Strong competent baseline: 4-phase k-means++ + hierarchical quartet ordering + 2-track medoids + L-BFGS + exact conservation."""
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
    target_m = torch.cat([X[0, :, :3].mean(0), X[:, :, 3].mean(1)])

    # Deterministic 4-phase feature clustering into 6 quartets x 4 subclusters
    feats = torch.cat([
        X[0, :, :3],
        X[:, :, 3].T * 2.0,
        emitted_d[:, :, 3].T * 1.5,
        X[:, :, 7].T * 1.0,
    ], dim=1).numpy()

    # Deterministic k-means++ into 6 coarse quartets
    c6 = np.empty((6, feats.shape[1]), dtype=np.float64)
    c6[0] = feats[0]
    for k in range(1, 6):
        d2 = np.min(((feats[:, None, :] - c6[None, :k, :]) ** 2).sum(-1), axis=1)
        c6[k] = feats[int(np.argmax(d2))]
    c6, lab6 = kmeans2(feats, c6, iter=25, minit="matrix")

    idx1 = []
    idx2 = []
    init_counts = []
    for qid in range(6):
        members = np.where(lab6 == qid)[0]
        if len(members) < 4:
            members = np.arange(P)
        sub_f = feats[members]
        c4 = np.empty((4, feats.shape[1]), dtype=np.float64)
        c4[0] = sub_f[0]
        for k in range(1, 4):
            d2 = np.min(((sub_f[:, None, :] - c4[None, :k, :]) ** 2).sum(-1), axis=1)
            c4[k] = sub_f[int(np.argmax(d2))]
        c4, lab4 = kmeans2(sub_f, c4, iter=20, minit="matrix")
        # Order 4 subclusters into best 2 pairs
        best_order = [0, 1, 2, 3]
        best_d = 1e18
        for ord_cand in ([0, 1, 2, 3], [0, 2, 1, 3], [0, 3, 1, 2]):
            dp = np.sum((c4[ord_cand[0]] - c4[ord_cand[1]]) ** 2) + np.sum((c4[ord_cand[2]] - c4[ord_cand[3]]) ** 2)
            if dp < best_d:
                best_d = dp
                best_order = ord_cand
        for sid in best_order:
            sm = members[lab4 == sid]
            if len(sm) == 0:
                sm = members
            center = c4[sid]
            d = np.sum((feats[sm] - center) ** 2, axis=1)
            order_sm = sm[np.argsort(d)]
            i1 = int(order_sm[0])
            i2 = int(order_sm[1]) if len(order_sm) > 1 else (i1 + 1) % P
            idx1.append(i1)
            idx2.append(i2)
            init_counts.append(max(float(len(sm)), 1.0))

    i1_t = torch.tensor(idx1, dtype=torch.long)
    i2_t = torch.tensor(idx2, dtype=torch.long)
    X1 = X[:, i1_t, :]
    X2 = X[:, i2_t, :]

    # Continuous L-BFGS optimization of 24 binary mixing weights and 42 mass logits
    alpha = torch.zeros(slots, dtype=torch.float64, requires_grad=True)
    c_arr = np.array(init_counts, dtype=np.float64)
    m_init = np.zeros(42, dtype=np.float64)
    m_init[:24] = np.log(c_arr / c_arr.sum())
    m_init[24:36] = np.log(c_arr.reshape(12, 2).sum(1) / c_arr.sum())
    m_init[36:42] = np.log(c_arr.reshape(6, 4).sum(1) / c_arr.sum())
    for sl in (slice(0, 24), slice(24, 36), slice(36, 42)):
        m_init[sl] -= m_init[sl].mean()
    masses = torch.from_numpy(m_init).to(torch.float64).requires_grad_(True)

    opt = torch.optim.LBFGS([alpha, masses], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad()
        w1 = torch.sigmoid(alpha)
        V_fine = w1[None, :, None] * X1 + (1.0 - w1)[None, :, None] * X2
        V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
        V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
        V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
        bf = torch.softmax(masses[:24], dim=0)
        bp = torch.softmax(masses[24:36], dim=0)
        bq = torch.softmax(masses[36:42], dim=0)
        prior = torch.cat([gates[:, 0:1]*bf[None], gates[:, 1:2]*bp[None], gates[:, 2:3]*bq[None]], dim=1)
        zc, yc, jc = [], [], []
        for p in range(4):
            z, y, j = _tta.response(V_emit[p:p+1], questions, prior)
            zc.append(z); yc.append(y); jc.append(j)
        zc, yc, jc = torch.stack(zc), torch.stack(yc), torch.stack(jc)
        dz = zc - zd; dy = yc - yd; dj = jc - jd
        denh = dy[1:4, :, [3, 7]] - dy[0:1, :, [3, 7]]
        mom = torch.cat([(bf[:, None] * V_fine[0, :, :3]).sum(0), (bf[None, :] * V_fine[:, :, 3]).sum(1)])
        loss = (dz.square().mean() / (0.00855 ** 2)
                + dy[:, :, :3].square().mean() / (0.00990 ** 2)
                + dy[:, :, 3:].square().mean() / (0.00565 ** 2)
                + dj.square().mean() / (0.00924 ** 2)
                + denh.square().mean() / (0.00204 ** 2)
                + 1e5 * (mom - target_m).square().sum()
                + 1e-4 * (F.relu(masses.abs() - 18.0).square().sum() + F.relu(alpha.abs() - 16.0).square().sum()))
        loss.backward()
        return loss
    opt.step(closure)

    with torch.no_grad():
        w1 = torch.sigmoid(alpha.clamp(-25.0, 25.0))
        V_fine = w1[None, :, None] * X1 + (1.0 - w1)[None, :, None] * X2
        m_out = masses.detach().clone()
        m_out[:24] = _project_conservation(V_fine, target_m, m_out[:24])
        for sl in (slice(24, 36), slice(36, 42)):
            m_out[sl] = (m_out[sl] - m_out[sl].mean()).clamp(-20.0, 20.0)
        field = torch.full((slots, 4 * P), -60.0, dtype=torch.float64)
        for r in range(slots):
            av = float(alpha[r].clamp(-25.0, 25.0).item())
            if av >= 0.0:
                s1, s2 = 20.0, 20.0 - av
            else:
                s1, s2 = 20.0 + av, 20.0
            field[r, idx1[r]] = s1
            field[r, idx2[r]] = s2
    return (field.contiguous(), m_out.contiguous())
