"""Control 3: Decoupled naive k-t interpolation (no polarity, no fault rejection, no blood phase)."""

from operators import fft2c_mri, ifft2c_mri


@torch.no_grad()
def encode(tokens, ids, shape):
    B, S, T, H, W = shape
    lines = torch.complex(tokens[..., :H], tokens[..., H:])
    flat = lines.new_zeros(B, S * T * W, H)
    flat.scatter_(1, ids.unsqueeze(-1).expand_as(lines), lines)
    k_zf = flat.reshape(B, S, T, W, H).transpose(-2, -1).contiguous()
    mask = torch.zeros(B, S * T * W, device=tokens.device, dtype=torch.bool)
    mask.scatter_(1, ids, True)
    mask = mask.reshape(B, S, T, 1, W)
    return k_zf, mask, shape
