"""Frozen independent reference operators and integrity hashes for verification."""

import hashlib
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

FROZEN_FILE_SHA256 = {
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "reader.py": "243470c7b863341a9421fdd915a23e5d3f32f5b87cd23263cabd5b9fd6674da2",
    "rma.py": "5e2a371426bb5e206834d407d0500b94af8dc1defb53c37962960ef5bdcc414c",
}

EXTENSION_MARKER = b"# === Extension point ==="

FROZEN_PREFIX_SHA256 = {
    "svr.py": (4793, "f62344228ffa93db757c6ec60cd86f7f94f6f1f389886c150c4d6a32c725cad6"),
    "tta.py": (2436, "0e9fedcc39227b2eddb7e2c741f98145649bab3471d8d64937e52301aa3808fe"),
}


class RefRelativeMultiheadAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=512):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        self.depth = d_model // num_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.dense = nn.Linear(d_model, d_model)
        self.max_seq_len = max_seq_len
        self.relative_bias = nn.Parameter(torch.zeros(2 * max_seq_len - 1, num_heads))
        with torch.no_grad():
            for proj in (self.wq, self.wk, self.wv, self.dense):
                proj.weight.copy_(torch.eye(d_model))
                proj.bias.zero_()
            self.relative_bias.zero_()

    def split_heads(self, x, batch_size):
        x = x.view(batch_size, -1, self.num_heads, self.depth)
        return x.permute(0, 2, 1, 3)

    def forward(self, query, key, value, is_compress=False, return_attn=True):
        batch_size, seq_len, _ = query.size()
        query = self.wq(query)
        key = self.wk(key)
        if not is_compress:
            value = self.wv(value)
        query = self.split_heads(query, batch_size)
        key = self.split_heads(key, batch_size)
        value = self.split_heads(value, batch_size)

        scaling = torch.sqrt(torch.tensor(self.depth, dtype=query.dtype, device=query.device))
        scores = torch.matmul(query, key.transpose(-2, -1)) / scaling

        positions = torch.arange(seq_len, device=query.device)
        rel_pos = positions[None, :] - positions[:, None]
        rel_pos_index = rel_pos + self.max_seq_len - 1
        bias = self.relative_bias[rel_pos_index].permute(2, 0, 1).unsqueeze(0)
        scores = scores + bias

        attn = F.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, value).permute(0, 2, 1, 3).contiguous()
        ctx = ctx.view(batch_size, seq_len, self.d_model)
        out = self.dense(ctx) if not is_compress else ctx
        if return_attn:
            return out, attn
        return out


class RefSpatioTemporalSignificanceScoring(nn.Module):
    def __init__(self, embed_size, num_heads):
        super().__init__()
        self.spatial_attention = RefRelativeMultiheadAttention(embed_size, num_heads)
        self.temporal_attention = RefRelativeMultiheadAttention(embed_size, num_heads)

    def forward(self, x):
        b, t, n, e = x.size()
        x = x.view(b * t, n, e)
        x, _ = self.spatial_attention(x, x, x)
        x = x.view(b, t, n, e)
        x = x.permute(0, 2, 1, 3).contiguous().view(b * n, t, e)
        x, _ = self.temporal_attention(x, x, x)
        x = x.view(b, n, t, e).permute(0, 2, 1, 3).contiguous()
        return x


def ref_patches(hu, spacing):
    """Independent reference copy of reader.patches(hu, spacing)."""
    z, y, x = [torch.linspace(-1, 1, n, dtype=torch.float64) for n in hu.shape]
    zz, yy, xx = torch.meshgrid(z, y, x, indexing="ij")

    def window(c, w):
        return ((hu - c) / w + 0.5).clamp(0, 1)

    features = torch.stack(
        [
            xx,
            yy,
            zz,
            hu.clamp(-1000, 1500) / 1000.0,
            window(-550, 900),
            window(50, 340),
            window(400, 1400),
            window(100, 140),
        ],
        dim=-1,
    )
    t, h, w = hu.shape
    xp = features.view(t, h // 4, 4, w // 4, 4, 8).mean((2, 4)).reshape(1, t, -1, 8)
    net = RefSpatioTemporalSignificanceScoring(8, 1).double()
    with torch.no_grad():
        for mod, width in (
            (net.spatial_attention, 0.74),
            (net.temporal_attention, 3.2 / spacing[0]),
        ):
            d = torch.arange(1 - mod.max_seq_len, mod.max_seq_len, dtype=xp.dtype)
            mod.relative_bias[:, 0].copy_(-0.5 * (d / width) ** 2)
    return (0.73 * xp + 0.27 * net(xp)).detach().contiguous()


def ref_pack(x, field, masses, gates):
    """Independent reference copy of reader.pack(x, field, masses, gates)."""
    b, t, n, e = x.size()
    k = field.shape[0]
    scores = field.T.contiguous()[None].view(b, t * n, k)
    weights = F.softmax(scores, dim=1)
    x_flat = x.view(b, t * n, e)
    chosen = torch.einsum("blk,ble->bke", weights, x_flat)

    pooled_outputs = []
    gate_values = []
    for idx, scale in enumerate((1, 2, 4)):
        if chosen.size(1) >= scale:
            pooled = F.avg_pool1d(chosen.permute(0, 2, 1), kernel_size=scale, stride=scale)
            pooled = pooled.permute(0, 2, 1)
            pooled_outputs.append(pooled)
            start = sum(v.size(1) for v in pooled_outputs[:-1])
            m = masses[start : start + pooled.size(1)]
            gate_values.append(gates[:, idx, None] * m.softmax(0))
    return torch.cat(pooled_outputs, dim=1), torch.cat(gate_values, dim=1)


def ref_read(values, questions, prior):
    """Independent reference copy of reader.read(values, questions, prior)."""
    q = F.pad(questions, (0, 4))[None] * math.sqrt(8.0)
    scaling = math.sqrt(8.0)
    scores = torch.matmul(q, values.transpose(-2, -1)) / scaling + prior.log()
    attn = F.softmax(scores, dim=-1)
    out = torch.matmul(attn, values)
    log_z = (questions @ values[0, :, :4].T + prior.log()).logsumexp(-1)
    return log_z, out[0], attn[0]


def ref_response_autograd(values, questions, prior):
    """Compute (z, y, j) by independent differentiation of ref_read with create_graph=True."""
    z, y, _ = ref_read(values, questions, prior)
    j_cols = []
    for c in range(8):
        g_c = torch.autograd.grad(y[:, c].sum(), questions, create_graph=True)[0]
        j_cols.append(g_c)
    j = torch.stack(j_cols, dim=1)
    return z, y, j


def ref_response_fast(values, questions, prior):
    """No-grad exact (z, y, j) for dense targets and compact evaluation."""
    with torch.no_grad():
        z, y, w = ref_read(values, questions, prior)
        v = values[0]
        u = v[:, :4]
        vu = torch.einsum("mk,kc,kd->mcd", w, v, u)
        j = vu - y.unsqueeze(-1) * y[:, :4].unsqueeze(1)
        return z, y, j


def ref_dense_target(x, questions):
    """Dense target on x.reshape(1, L, 8) with uniform prior 1/L."""
    L = x.shape[1] * x.shape[2]
    vals = x.reshape(1, L, 8)
    prior = torch.full((questions.shape[0], L), 1.0 / L, dtype=torch.float64)
    return ref_response_fast(vals, questions, prior)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
