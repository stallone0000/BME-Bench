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
from . import reader as _reader
from . import tta as _tta

def _project_conservation(V_fine, target_m, init_logits):
    """Exact damped-Newton dual KL projection enforcing all 7 conservation equalities <= 1e-12."""
    M_mat = torch.cat([V_fine[0, :, :3].T, V_fine[:, :, 3]], dim=0).detach().numpy()
    t = target_m.detach().numpy()
    A = M_mat - t[:, None]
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
        H = (A * b[None, :]) @ A.T - np.outer(g, g)
        H += 1e-10 * np.eye(7)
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
    u = u - np.mean(u)
    if np.max(np.abs(u)) > 20.0:
        u = np.clip(u, -20.0, 20.0)
    return torch.from_numpy(u).to(torch.float64)


def calibrate(x, questions, gates, slots):
    """Very strong 2-stage competent baseline: hierarchical k-means init -> 250-step annealed soft-to-sharp Adam -> top-2 extraction -> 100-step L-BFGS polish + exact Newton-KL conservation."""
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

    feats = torch.cat([X[0, :, :3], X[:, :, 3].T * 2.0, emitted_d[:, :, 3].T * 1.5], dim=1).numpy()
    c6 = np.empty((6, feats.shape[1]), dtype=np.float64)
    c6[0] = feats[0]
    for k in range(1, 6):
        d2 = np.min(((feats[:, None, :] - c6[None, :k, :]) ** 2).sum(-1), axis=1)
        c6[k] = feats[int(np.argmax(d2))]
    c6, lab6 = kmeans2(feats, c6, iter=20, minit="matrix")
    init_idx = []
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
        c4, lab4 = kmeans2(sub_f, c4, iter=15, minit="matrix")
        for sid in range(4):
            sm = members[lab4 == sid]
            if len(sm) == 0:
                sm = members
            best = sm[int(np.argmin(np.sum((feats[sm] - c4[sid]) ** 2, axis=1)))]
            init_idx.append(int(best))

    logits_W = torch.full((slots, P), -1.5, dtype=torch.float64)
    for r, ii in enumerate(init_idx):
        logits_W[r, ii] = 2.5
    logits_W.requires_grad_(True)
    masses = torch.zeros(42, dtype=torch.float64, requires_grad=True)

    opt = torch.optim.Adam([logits_W, masses], lr=0.10)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 250, eta_min=0.005)
    for step in range(250):
        opt.zero_grad()
        tau = 1.0 - 0.80 * (step / 250.0)
        W = torch.softmax(logits_W / tau, dim=1)
        V_fine = torch.einsum("rp,tpc->trc", W, X)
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
                + 2e4 * (mom - target_m).square().sum())
        loss.backward()
        opt.step()
        sched.step()

    # Stage 2: top-2 extraction + L-BFGS polish
    with torch.no_grad():
        top2_vals, top2_idx = torch.topk(logits_W / 0.2, 2, dim=1)
        alpha = (top2_vals[:, 0] - top2_vals[:, 1]).clamp(-20.0, 20.0).clone()
        m_p = masses.detach().clone()
    alpha.requires_grad_(True)
    m_p.requires_grad_(True)
    X1 = X[:, top2_idx[:, 0], :]
    X2 = X[:, top2_idx[:, 1], :]

    opt2 = torch.optim.LBFGS([alpha, m_p], lr=1.0, max_iter=100, line_search_fn="strong_wolfe")
    def closure():
        opt2.zero_grad()
        w1 = torch.sigmoid(alpha)
        V_fine = w1[None, :, None] * X1 + (1.0 - w1)[None, :, None] * X2
        V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
        V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
        V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
        bf = torch.softmax(m_p[:24], dim=0)
        bp = torch.softmax(m_p[24:36], dim=0)
        bq = torch.softmax(m_p[36:42], dim=0)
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
                + 1e-4 * (F.relu(m_p.abs() - 18.0).square().sum() + F.relu(alpha.abs() - 16.0).square().sum()))
        loss.backward()
        return loss
    opt2.step(closure)

    with torch.no_grad():
        w1 = torch.sigmoid(alpha.clamp(-25.0, 25.0))
        V_fine = w1[None, :, None] * X1 + (1.0 - w1)[None, :, None] * X2
        m_out = m_p.detach().clone()
        m_out[:24] = _project_conservation(V_fine, target_m, m_out[:24])
        for sl in (slice(24, 36), slice(36, 42)):
            m_out[sl] = (m_out[sl] - m_out[sl].mean()).clamp(-20.0, 20.0)
        field = torch.full((slots, 4 * P), -60.0, dtype=torch.float64)
        for r in range(slots):
            av = float(alpha[r].clamp(-25.0, 25.0).item())
            s1, s2 = (20.0, 20.0 - av) if av >= 0.0 else (20.0 + av, 20.0)
            field[r, int(top2_idx[r, 0].item())] = s1
            field[r, int(top2_idx[r, 1].item())] = s2
    return (field.contiguous(), m_out.contiguous())
