"""Study-level covariance and sentence to visual observation readout."""

import torch
import torch.nn.functional as F
import torch.nn as nn
from encoder import MultiHeadedAttention


def cal_cov_tool(input, cov_patch_size=16):
    _, H, W = input.shape
    input = input[0]
    assert H % cov_patch_size == 0 and W % cov_patch_size == 0
    patches = input.unfold(0, cov_patch_size, cov_patch_size)
    patches = patches.unfold(1, cov_patch_size, cov_patch_size)
    num_patches = (H // cov_patch_size) * (W // cov_patch_size)
    patches = patches.reshape(num_patches, -1)

    cov_mat = torch.cov(patches)
    upper_part_index = torch.triu_indices(cov_mat.size(0), cov_mat.size(1), offset=1)
    return cov_mat[upper_part_index[0], upper_part_index[1]]


def attend(triplet_embeds, disease_emb_q, values):
    atten_sim = torch.bmm(triplet_embeds, disease_emb_q.permute(0, 2, 1))
    atten_scores = F.softmax(atten_sim / 0.1, dim=-1)
    triplet_atten_output = torch.bmm(atten_scores, values)
    return triplet_atten_output


def tensor(a, shape):
    t = torch.as_tensor(a, dtype=torch.float32, device="cpu").contiguous()
    if tuple(t.shape) != shape or not torch.isfinite(t).all():
        raise ValueError(f"expected finite {shape}, received {tuple(t.shape)}")
    return t


@torch.no_grad()
def read(images, queries, keys, mass, words, visual):
    n = len(images)
    queries = tensor(queries, (n, 4, 8))
    keys = tensor(keys, (n, 4096, 8))
    mass = tensor(mass, (n, 4))
    words = tensor(words, (n, 4, 8))
    visual = tensor(visual, (n, 5, 8))
    if mass.min() < 0 or mass.max() > 30:
        raise ValueError("invalid integrated attenuation")
    # Inputs are already projected into the attention head's feature space.
    layer = MultiHeadedAttention(1, 8, dropout=0)
    layer.linears = nn.ModuleList(nn.Identity() for _ in range(4))
    y, x = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    planes = torch.stack([x, y, x * x, y * y, x * y, x * 0 + 1], -1).reshape(1, 4096, 6)
    raw = tensor(images, (n, 64, 64)).view(n, 4096, 1)
    features = torch.cat([planes.expand(n, -1, -1), raw, raw.square()], -1)
    moments = layer(queries, keys, features)
    maps = layer.attn[:, 0]
    # Last visual token denotes no evidence.
    values = torch.cat([maps, maps * mass.unsqueeze(-1), moments], -1)
    result = attend(words, visual, F.pad(values, (0, 0, 0, 1)))
    return tuple(t.numpy() for t in result.split([4096, 4096, 8], -1))


def covariance(proxy):
    t = tensor(proxy, (len(proxy), 64, 64))
    return torch.stack([cal_cov_tool(image[None], 8) for image in t]).numpy()


# === extension ===
def forecast(cal_images, cal_reports, reports):
    """Return a report-only projection proxy for the patch covariance readout."""
    from phantom_fit import calibrate, covariance_proxies, nominal, threadpool_limits

    with threadpool_limits(limits=1, user_api="blas"):
        site = calibrate(cal_images, cal_reports)
        return covariance_proxies(site, nominal(reports))
