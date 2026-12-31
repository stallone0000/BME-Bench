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
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from . import reader as _reader
from . import tta as _tta


def _moments_16_np(V_fine):
    """V_fine: [4, K, 8] -> [K, 16] conservation feature matrix."""
    pos = V_fine[0, :, :3]  # [K, 3]
    att = V_fine[:, :, 3].T  # [K, 4]
    dip = (pos[:, None, :] * (att[:, 1:] - att[:, :1])[:, :, None]).reshape(-1, 9)
    return np.concatenate([pos, att, dip], axis=1)


def _expnorm(z):
    e = np.exp(z - np.max(z, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def _gauss_newton_conserve_16(X_np, idx, w_init, m_fine_init, target_16):
    """Exact Gauss-Newton manifold projection on (mix amplitudes, m_fine) enforcing all 16 equalities <= 1e-12."""
    K = idx.shape[0]
    # X_np: [4, P, 8]
    X_sel = X_np[:, idx, :]  # [4, K, 2, 8]
    p = np.sqrt(np.clip(np.stack([w_init, 1.0 - w_init], axis=1), 1e-6, 1.0 - 1e-6))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    mf = m_fine_init.copy()

    for _ in range(80):
        b = _expnorm(mf)
        w2 = p * p  # [K, 2]
        V = np.einsum("rk,trkc->trc", w2, X_sel)  # [4, K, 8]
        F = _moments_16_np(V)  # [K, 16]
        r = b @ F - target_16  # [16]
        if np.max(np.abs(r)) < 1e-12:
            break
        # Derivatives wrt p [K, 2] and mf [K]
        dV = X_sel - V[:, :, None, :]  # [4, K, 2, 8]
        dpos = dV[0, :, :, :3]  # [K, 2, 3]
        datt = dV[:, :, :, 3].transpose(1, 2, 0)  # [K, 2, 4]
        pos = V[0, :, :3]  # [K, 3]
        att = V[:, :, 3].T  # [K, 4]
        dcross = (
            dpos[:, :, None, :] * (att[:, None, 1:] - att[:, None, :1])[:, :, :, None]
            + pos[:, None, None, :] * (datt[:, :, 1:] - datt[:, :, :1])[:, :, :, None]
        ).reshape(K, 2, 9)
        dF = np.concatenate([dpos, datt, dcross], axis=2)  # [K, 2, 16]
        J_p = (2.0 * b[:, None] * p)[:, :, None] * dF  # [K, 2, 16]
        J_m = b[:, None] * (F - (b @ F)[None, :])  # [K, 16]
        J = np.vstack([J_p.reshape(-1, 16), J_m])  # [3K, 16]
        upd = np.linalg.lstsq(J.T, r, rcond=1e-10)[0]
        damp = min(1.0, 0.25 / max(float(np.max(np.abs(upd))), 1e-15))
        p -= damp * upd[: 2 * K].reshape(K, 2)
        p /= np.linalg.norm(p, axis=1, keepdims=True)
        mf -= damp * upd[2 * K :]
    mf = mf - 0.5 * (mf.max() + mf.min())
    return (p[:, 0] ** 2), np.clip(mf, -20.0, 20.0)


def calibrate(x, questions, gates, slots):
    """Strong competent Round-2 baseline:
    - Multi-phase k-means++ with dyadic greedy pairing for multiscale coherence
    - Smooth Adam + L-BFGS optimization on dense soft weights (top-8 candidates per slot)
      targeting all 5 contracted metrics + 16-moment penalty
    - Pruning to top-2 tracks per slot + L-BFGS refinement of (mix weight, masses)
    - Exact Gauss-Newton manifold projection enforcing all 16 conservation equalities <= 1e-12
    - Final pair/quartet mass L-BFGS refinement
    """
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1, user_api="blas"):
        X = x.reshape(4, -1, 8).detach()
        P = X.shape[1]
        M = questions.shape[0]
        K = slots
        emitted_d = _reader.peak_hold(X)
        prior_d = torch.full((M, P), 1.0 / P, dtype=torch.float64)
        with torch.no_grad():
            zd, yd, jd = [], [], []
            for p in range(4):
                z, y, j = _tta.response(emitted_d[p : p + 1], questions, prior_d)
                zd.append(z); yd.append(y); jd.append(j)
            zd, yd, jd = torch.stack(zd), torch.stack(yd), torch.stack(jd)

        X_np = X.numpy()
        F_dense = _moments_16_np(X_np)  # [P, 16]
        target_16_np = F_dense.mean(axis=0)
        target_16 = torch.from_numpy(target_16_np)

        # Deterministic k-means++ on 4-phase trajectory + exposure features
        feat = np.concatenate([
            X_np[0, :, :3],
            X_np[:, :, 3].T * 1.8,
            emitted_d[:, :, 3].numpy().T * 1.2,
            emitted_d[1:, :, 6].numpy().T * 1.5,
            X_np[:, :, 7].T * 0.6,
        ], axis=1)
        rng = np.random.default_rng(17)
        centers = [feat[0]]
        d2 = np.full(P, np.inf)
        for _ in range(K - 1):
            d2 = np.minimum(d2, np.sum((feat - centers[-1][None, :]) ** 2, axis=1))
            prob = d2 / max(d2.sum(), 1e-12)
            centers.append(feat[rng.choice(P, p=prob)])
        centers = np.array(centers)
        for _ in range(25):
            dist = cdist(centers, feat, "sqeuclidean")
            lab = dist.argmin(axis=0)
            for r in range(K):
                mem = np.where(lab == r)[0]
                if len(mem) > 0:
                    centers[r] = feat[mem].mean(axis=0)
        # Dyadic greedy pairing into 12 pairs and 6 quartets
        order = np.arange(K)[:, None]
        for _ in range(2):
            h = centers[order].mean(axis=1)
            d = cdist(h, h)
            np.fill_diagonal(d, np.inf)
            pairs = []
            for _ in range(len(h) // 2):
                i, j = np.unravel_index(d.argmin(), d.shape)
                pairs.extend((i, j))
                d[[i, j], :] = np.inf
                d[:, [i, j]] = np.inf
            order = order[pairs].reshape(len(h) // 2, -1)
        order = order.ravel()
        dist = cdist(centers[order], feat, "sqeuclidean")
        freq = np.maximum(np.bincount(lab, minlength=K)[order].astype(np.float64), 1.0)

        # Stage 1: optimize over top-8 nearest candidate tracks per slot
        top_n = min(8, P)
        cand_idx = np.argsort(dist, axis=1)[:, :top_n]  # [K, top_n]
        X_cand = X[:, torch.from_numpy(cand_idx), :]  # [4, K, top_n, 8]
        logits_c = torch.from_numpy(-dist[np.arange(K)[:, None], cand_idx] / (np.sort(dist, axis=1)[:, 2:3] + 1e-6))
        logits_c = logits_c.clone().requires_grad_(True)

        m_init = torch.zeros(42, dtype=torch.float64)
        m_init[:24] = torch.from_numpy(np.log(freq / freq.sum()))
        pf = freq[0::2] + freq[1::2]
        m_init[24:36] = torch.from_numpy(np.log(pf / pf.sum()))
        qf = pf[0::2] + pf[1::2]
        m_init[36:42] = torch.from_numpy(np.log(qf / qf.sum()))
        for sl in (slice(0, 24), slice(24, 36), slice(36, 42)):
            m_init[sl] -= m_init[sl].mean()
        masses = m_init.clone().requires_grad_(True)

        def _loss_from_V(V_fine, m_vec, cpen):
            V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
            V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
            V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
            bf = torch.softmax(m_vec[:24], dim=0)
            bp = torch.softmax(m_vec[24:36], dim=0)
            bq = torch.softmax(m_vec[36:42], dim=0)
            prior = torch.cat([gates[:, 0:1] * bf[None], gates[:, 1:2] * bp[None], gates[:, 2:3] * bq[None]], dim=1)
            zc, yc, jc = [], [], []
            for p in range(4):
                z, y, j = _tta.response(V_emit[p : p + 1], questions, prior)
                zc.append(z); yc.append(y); jc.append(j)
            dz = torch.stack(zc) - zd
            dy = torch.stack(yc) - yd
            dj = torch.stack(jc) - jd
            denh = dy[1:4, :, [3, 6, 7]] - dy[0:1, :, [3, 6, 7]]
            lq = (
                dz.square().mean() / (0.00578 ** 2)
                + dy[:, :, :3].square().mean() / (0.00744 ** 2)
                + dy[:, :, 3:8].square().mean() / (0.00484 ** 2)
                + dj.square().mean() / (0.00770 ** 2)
                + denh.square().mean() / (0.00228 ** 2)
            )
            pos = V_fine[0, :, :3]
            att = V_fine[:, :, 3].T
            dip = (pos[:, None, :] * (att[:, 1:] - att[:, :1])[:, :, None]).reshape(K, 9)
            F_c = torch.cat([pos, att, dip], dim=1)
            res = bf @ F_c - target_16
            return lq + cpen * res.square().sum()

        opt1 = torch.optim.LBFGS([logits_c, masses], lr=0.8, max_iter=60, line_search_fn="strong_wolfe")
        def clos1():
            opt1.zero_grad()
            w = torch.softmax(logits_c, dim=1)
            V = torch.einsum("rn,trnc->trc", w, X_cand)
            loss = _loss_from_V(V, masses, 2e4)
            loss.backward()
            return loss
        opt1.step(clos1)

        # Stage 2: prune to top-2 tracks per slot and refine (alpha, masses) via L-BFGS
        with torch.no_grad():
            w1 = torch.softmax(logits_c, dim=1).numpy()
            top2_loc = np.argsort(-w1, axis=1)[:, :2]
            idx2 = np.take_along_axis(cand_idx, top2_loc, axis=1)  # [K, 2]
            w2_init = np.take_along_axis(w1, top2_loc, axis=1)
            w2_init = w2_init[:, 0] / np.maximum(w2_init.sum(axis=1), 1e-12)
            w2_init = np.clip(w2_init, 0.02, 0.98)
            alpha_init = np.log(w2_init / (1.0 - w2_init))

        X1 = X[:, torch.from_numpy(idx2[:, 0]), :]
        X2 = X[:, torch.from_numpy(idx2[:, 1]), :]
        alpha = torch.from_numpy(alpha_init).clone().requires_grad_(True)
        m2 = masses.detach().clone().requires_grad_(True)

        opt2 = torch.optim.LBFGS([alpha, m2], lr=0.8, max_iter=80, line_search_fn="strong_wolfe")
        def clos2():
            opt2.zero_grad()
            w = torch.sigmoid(alpha)
            V = w[None, :, None] * X1 + (1.0 - w)[None, :, None] * X2
            loss = _loss_from_V(V, m2, 2e5)
            loss.backward()
            return loss
        opt2.step(clos2)

        # Stage 3: exact Gauss-Newton 16-equality conservation projection on (w, m_fine)
        with torch.no_grad():
            w_cur = torch.sigmoid(alpha.detach().clamp(-12.0, 12.0)).numpy()
            mf_cur = m2[:24].detach().numpy()
            w_proj, mf_proj = _gauss_newton_conserve_16(X_np, idx2, w_cur, mf_cur, target_16_np)
            w_t = torch.from_numpy(w_proj)
            V_fine = w_t[None, :, None] * X1 + (1.0 - w_t)[None, :, None] * X2
            V_pair = 0.5 * (V_fine[:, 0::2, :] + V_fine[:, 1::2, :])
            V_quad = 0.25 * (V_fine[:, 0::4, :] + V_fine[:, 1::4, :] + V_fine[:, 2::4, :] + V_fine[:, 3::4, :])
            V_emit = _reader.peak_hold(torch.cat([V_fine, V_pair, V_quad], dim=1))
            bf_fix = torch.softmax(torch.from_numpy(mf_proj), dim=0)

        # Stage 4: re-optimize pair & quartet masses
        m_pq = m2[24:].detach().clone().requires_grad_(True)
        opt3 = torch.optim.LBFGS([m_pq], lr=0.8, max_iter=40, line_search_fn="strong_wolfe")
        def clos3():
            opt3.zero_grad()
            bp = torch.softmax(m_pq[:12], dim=0)
            bq = torch.softmax(m_pq[12:], dim=0)
            prior = torch.cat([gates[:, 0:1] * bf_fix[None], gates[:, 1:2] * bp[None], gates[:, 2:3] * bq[None]], dim=1)
            zc, yc, jc = [], [], []
            for p in range(4):
                z, y, j = _tta.response(V_emit[p : p + 1], questions, prior)
                zc.append(z); yc.append(y); jc.append(j)
            dz = torch.stack(zc) - zd
            dy = torch.stack(yc) - yd
            dj = torch.stack(jc) - jd
            denh = dy[1:4, :, [3, 6, 7]] - dy[0:1, :, [3, 6, 7]]
            loss = (
                dz.square().mean() / (0.00578 ** 2)
                + dy[:, :, :3].square().mean() / (0.00744 ** 2)
                + dy[:, :, 3:8].square().mean() / (0.00484 ** 2)
                + dj.square().mean() / (0.00770 ** 2)
                + denh.square().mean() / (0.00228 ** 2)
            )
            loss.backward()
            return loss
        opt3.step(clos3)

        with torch.no_grad():
            field = torch.full((K, 4 * P), -60.0, dtype=torch.float64)
            for r in range(K):
                wr = float(np.clip(w_proj[r], 1e-12, 1.0 - 1e-12))
                a_r = math.log(wr / (1.0 - wr))
                s1 = 0.5 * a_r + 10.0
                s2 = -0.5 * a_r + 10.0
                v1 = max(-60.0, min(60.0, s1 - math.log(4.0)))
                v2 = max(-60.0, min(60.0, s2 - math.log(4.0)))
                i1, i2 = int(idx2[r, 0]), int(idx2[r, 1])
                for p in range(4):
                    field[r, p * P + i1] = v1
                    field[r, p * P + i2] = v2
            m_out = torch.cat([torch.from_numpy(mf_proj), m_pq.detach()], dim=0)
            for sl in (slice(0, 24), slice(24, 36), slice(36, 42)):
                m_out[sl] = (m_out[sl] - m_out[sl].mean()).clamp(-20.0, 20.0)
        return (field.contiguous(), m_out.contiguous())
