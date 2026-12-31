"""Independent clean copies of the fixed CONTRACT.md readers and prefix hashes."""

import copy
import hashlib
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

EXTENSION_MARKER = b"# === extension ==="

GOLDEN_PREFIX_SHA256 = {
    "encoder.py": "86257b5e8c00ec369af722223f9aacc2a873e4c41c32e2b22b2f1e71f81da78f",
    "alignment.py": "e898e92d80963112a1b790cb9dc94094e1beede320b1520d3a45a80f1f842746",
}


def verify_prefix(filepath, expected_sha256):
    """Verify marker presence and exact byte equality preceding the first marker."""
    with open(filepath, "rb") as fh:
        raw = fh.read()
    idx = raw.find(EXTENSION_MARKER)
    if idx < 0:
        return False, "missing # === extension === marker"
    digest = hashlib.sha256(raw[:idx]).hexdigest()
    if digest != expected_sha256:
        return False, f"prefix hash mismatch: got {digest}, expected {expected_sha256}"
    return True, "ok"


def clones(module, n_copies):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n_copies)])


class MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.1):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else None

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = [
            lin(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for lin, x in zip(self.linears, (query, key, value))
        ]
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores + mask
        p_attn = F.softmax(scores, dim=-1)
        if self.dropout is not None:
            p_attn = self.dropout(p_attn)
        self.attn = p_attn.detach()
        x = torch.matmul(p_attn, value)
        x = x.transpose(1, 2).contiguous().view(nbatches, -1, self.h * self.d_k)
        return self.linears[-1](x)


def cal_cov_tool(inp, cov_patch_size=16):
    _, height, width = inp.shape
    img = inp[0]
    assert height % cov_patch_size == 0 and width % cov_patch_size == 0
    patches = img.unfold(0, cov_patch_size, cov_patch_size)
    patches = patches.unfold(1, cov_patch_size, cov_patch_size)
    num_patches = (height // cov_patch_size) * (width // cov_patch_size)
    patches = patches.reshape(num_patches, -1)
    cov_mat = torch.cov(patches)
    upper = torch.triu_indices(cov_mat.size(0), cov_mat.size(1), offset=1)
    return cov_mat[upper[0], upper[1]]


def attend(triplet_embeds, disease_emb_q, values):
    atten_sim = torch.bmm(triplet_embeds, disease_emb_q.permute(0, 2, 1))
    atten_scores = F.softmax(atten_sim / 0.1, dim=-1)
    return torch.bmm(atten_scores, values)


def as_valid_tensor(arr, shape):
    t = torch.as_tensor(arr, dtype=torch.float32, device="cpu").contiguous()
    if tuple(t.shape) != shape or not torch.isfinite(t).all():
        raise ValueError(f"expected finite {shape}, received {tuple(t.shape)}")
    return t


@torch.no_grad()
def fixed_read(images, queries, keys, mass, words, visual):
    n = len(images)
    queries = as_valid_tensor(queries, (n, 4, 8))
    keys = as_valid_tensor(keys, (n, 4096, 8))
    mass = as_valid_tensor(mass, (n, 4))
    words = as_valid_tensor(words, (n, 4, 8))
    visual = as_valid_tensor(visual, (n, 5, 8))
    if float(mass.min()) < 0.0 or float(mass.max()) > 30.0:
        raise ValueError(
            f"mass out of [0, 30]: min={float(mass.min()):.6g}, max={float(mass.max()):.6g}"
        )
    layer = MultiHeadedAttention(1, 8, dropout=0)
    layer.linears = nn.ModuleList(nn.Identity() for _ in range(4))
    y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    planes = torch.stack([x, y, x * x, y * y, x * y, x * 0 + 1], -1).reshape(1, 4096, 6)
    raw = as_valid_tensor(images, (n, 64, 64)).view(n, 4096, 1)
    features = torch.cat([planes.expand(n, -1, -1), raw, raw.square()], -1)
    moments = layer(queries, keys, features)
    maps = layer.attn[:, 0]
    values = torch.cat([maps, maps * mass.unsqueeze(-1), moments], -1)
    result = attend(words, visual, F.pad(values, (0, 0, 0, 1)))
    allocation = F.softmax(torch.bmm(words, visual.transpose(1, 2)) / 0.1, dim=-1)
    if not torch.isfinite(allocation).all() or float(allocation[:, :, :4].sum(1).max()) > 1.0001:
        raise ValueError("visual slot capacity exceeded")
    out = tuple(t.numpy() for t in result.split([4096, 4096, 8], -1))
    for part in out:
        if not torch.isfinite(torch.as_tensor(part)).all():
            raise ValueError("non-finite readout output")
    return out


@torch.no_grad()
def fixed_covariance(proxy):
    t = as_valid_tensor(proxy, (len(proxy), 64, 64))
    if float(t.min()) < 0.0 or float(t.max()) > 0.8:
        raise ValueError(
            f"proxy pixel out of [0, 0.8]: min={float(t.min()):.6g}, max={float(t.max()):.6g}"
        )
    out = torch.stack([cal_cov_tool(image[None], 8) for image in t]).numpy()
    if not torch.isfinite(torch.as_tensor(out)).all():
        raise ValueError("non-finite covariance output")
    return out
