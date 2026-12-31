"""Control 4 (strong-competent-baseline) encoder: unpack to hybrid (r, w) domain."""

from operators import ifft2c_mri


@torch.no_grad()
def encode(tokens, ids, shape):
    B, S, T, H, W = shape
    lines = torch.complex(tokens[..., :H], tokens[..., H:])
    flat = lines.new_zeros(B, S * T * W, H)
    flat.scatter_(1, ids.unsqueeze(-1).expand_as(lines), lines)
    k_grid = flat.reshape(B, S, T, W, H).transpose(-2, -1).contiguous()
    mask = torch.zeros(B, S * T * W, device=tokens.device, dtype=torch.bool)
    mask.scatter_(1, ids, True)
    mask = mask.reshape(B, S, T, 1, W)
    hybrid = ifft2c_mri(k_grid, axes=(-2,))
    return hybrid, mask, shape
