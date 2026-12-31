"""Immutable starter prefix verifier and isolated fixed readers (verifier-side only)."""

import copy
import hashlib
import math
import pathlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXTENSION_MARKER = b"# === extension ==="

EXPECTED_PREFIXES = {
    "alignment.py": (
        2631,
        "e898e92d80963112a1b790cb9dc94094e1beede320b1520d3a45a80f1f842746",
    ),
    "encoder.py": (
        1467,
        "86257b5e8c00ec369af722223f9aacc2a873e4c41c32e2b22b2f1e71f81da78f",
    ),
}


def verify_workspace_integrity(workspace="/workspace"):
    """Verify required files exist, markers are present, and fixed prefixes are unaltered."""
    ws = pathlib.Path(workspace)
    issues = []
    for fname, (expected_len, expected_sha) in EXPECTED_PREFIXES.items():
        fpath = ws / fname
        if not fpath.is_file():
            issues.append(f"missing required file: {fpath}")
            continue
        raw = fpath.read_bytes()
        idx = raw.find(EXTENSION_MARKER)
        if idx < 0:
            issues.append(f"missing marker '# === extension ===' in {fname}")
            continue
        prefix = raw[:idx]
        sha = hashlib.sha256(prefix).hexdigest()
        if len(prefix) != expected_len or sha != expected_sha:
            issues.append(
                f"altered fixed prefix in {fname}: len={len(prefix)} (expected {expected_len}), sha={sha}"
            )
    return issues


def _clones(module, n):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(n)])


class _MultiHeadedAttention(nn.Module):
    def __init__(self, h, d_model, dropout=0.0):
        super().__init__()
        assert d_model % h == 0
        self.d_k = d_model // h
        self.h = h
        self.linears = _clones(nn.Linear(d_model, d_model), 4)
        self.attn = None
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else None

    def forward(self, query, key, value, mask=None):
        if mask is not None:
            mask = mask.unsqueeze(1)
        nbatches = query.size(0)
        query, key, value = [
            layer(x).view(nbatches, -1, self.h, self.d_k).transpose(1, 2)
            for layer, x in zip(self.linears, (query, key, value))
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


def _cal_cov_tool(inp, cov_patch_size=8):
    _, h, w = inp.shape
    img = inp[0]
    assert h % cov_patch_size == 0 and w % cov_patch_size == 0
    patches = img.unfold(0, cov_patch_size, cov_patch_size)
    patches = patches.unfold(1, cov_patch_size, cov_patch_size)
    num_patches = (h // cov_patch_size) * (w // cov_patch_size)
    patches = patches.reshape(num_patches, -1)
    cov_mat = torch.cov(patches)
    upper = torch.triu_indices(cov_mat.size(0), cov_mat.size(1), offset=1)
    return cov_mat[upper[0], upper[1]]


def _as_finite_f32_tensor(arr, shape, name):
    t = torch.as_tensor(arr, dtype=torch.float32, device="cpu").contiguous()
    if tuple(t.shape) != shape:
        raise ValueError(f"{name}: expected shape {shape}, got {tuple(t.shape)}")
    if not torch.isfinite(t).all():
        raise ValueError(f"{name}: contains non-finite values")
    return t


@torch.no_grad()
def compute_covariance(proxy, check_bounds=True):
    """Run independent float32 patch covariance reader."""
    arr = np.asarray(proxy)
    if arr.ndim != 3 or arr.shape[1:] != (64, 64):
        raise ValueError(f"proxy: expected shape (B, 64, 64), got {arr.shape}")
    t = _as_finite_f32_tensor(arr, arr.shape, "proxy")
    if check_bounds:
        lo = float(t.min().item())
        hi = float(t.max().item())
        if lo < 0.0 or hi > 0.8:
            raise ValueError(f"proxy out of bounds [0, 0.8]: min={lo:.6g}, max={hi:.6g}")
    out = torch.stack([_cal_cov_tool(img[None], 8) for img in t])
    if not torch.isfinite(out).all():
        raise ValueError("covariance output contains non-finite values")
    return out.numpy()


_Y_GRID, _X_GRID = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
_PLANES = torch.stack(
    [_X_GRID, _Y_GRID, _X_GRID * _X_GRID, _Y_GRID * _Y_GRID, _X_GRID * _Y_GRID, _X_GRID * 0 + 1.0],
    dim=-1,
).reshape(1, 4096, 6)


@torch.no_grad()
def read_and_validate(images, queries, keys, mass, words, visual):
    """Run independent float32 spatial + sentence readout with strict contract checks."""
    n = len(images)
    queries_t = _as_finite_f32_tensor(queries, (n, 4, 8), "queries")
    keys_t = _as_finite_f32_tensor(keys, (n, 4096, 8), "keys")
    mass_t = _as_finite_f32_tensor(mass, (n, 4), "mass")
    words_t = _as_finite_f32_tensor(words, (n, 4, 8), "words")
    visual_t = _as_finite_f32_tensor(visual, (n, 5, 8), "visual")
    img_t = _as_finite_f32_tensor(images, (n, 64, 64), "images")

    m_min = float(mass_t.min().item())
    m_max = float(mass_t.max().item())
    if m_min < 0.0 or m_max > 30.0:
        raise ValueError(f"mass out of bounds [0, 30]: min={m_min:.6g}, max={m_max:.6g}")

    layer = _MultiHeadedAttention(1, 8, dropout=0.0)
    layer.linears = nn.ModuleList(nn.Identity() for _ in range(4))
    raw = img_t.view(n, 4096, 1)
    features = torch.cat([_PLANES.expand(n, -1, -1), raw, raw.square()], dim=-1)
    moments = layer(queries_t, keys_t, features)
    maps = layer.attn[:, 0]
    if not torch.isfinite(maps).all() or not torch.isfinite(moments).all():
        raise ValueError("non-finite spatial attention or moments")

    atten_sim = torch.bmm(words_t, visual_t.permute(0, 2, 1))
    W = F.softmax(atten_sim / 0.1, dim=-1)
    if not torch.isfinite(W).all():
        raise ValueError("non-finite row association weights W")

    # Slot capacity check in float32: sum over sentences j of W[i, j, k] <= 1.0001 for k in 0..3
    slot_loads = W[:, :, :4].sum(dim=1)
    max_slot_load = float(slot_loads.max().item())
    if max_slot_load > 1.0001:
        raise ValueError(f"slot capacity exceeded: max sum_j W[j,k] = {max_slot_load:.6f} > 1.0001")

    values = torch.cat([maps, maps * mass_t.unsqueeze(-1), moments], dim=-1)
    padded_values = F.pad(values, (0, 0, 0, 1))
    result = torch.bmm(W, padded_values)
    M_t, F_t, mom_t = result.split([4096, 4096, 8], dim=-1)

    if not (torch.isfinite(M_t).all() and torch.isfinite(F_t).all() and torch.isfinite(mom_t).all()):
        raise ValueError("non-finite readout tensors M, F, or moments")

    f_min = float(F_t.min().item())
    f_max = float(F_t.max().item())
    if f_min < 0.0 or f_max > 0.35:
        raise ValueError(f"sentence field F out of bounds [0, 0.35]: min={f_min:.6g}, max={f_max:.6g}")

    M_np = M_t.numpy()
    F_np = F_t.numpy()
    mom_np = mom_t.numpy()
    p_np = mom_np[:, :, 5]

    p_min = float(p_np.min())
    p_max = float(p_np.max())
    if p_min < 0.0 or p_max > 1.00001:
        raise ValueError(f"support p out of bounds [0, 1.00001]: min={p_min:.6g}, max={p_max:.6g}")

    sum_M = M_np.astype(np.float64).sum(axis=-1)
    max_p_diff = float(np.abs(p_np.astype(np.float64) - sum_M).max())
    if max_p_diff > 1e-5:
        raise ValueError(f"support p disagrees with sum(M): max |p - sum(M)| = {max_p_diff:.6g} > 1e-5")

    return M_np, F_np, p_np, max_slot_load
