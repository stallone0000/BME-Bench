import torch
from einops import rearrange

def rotate_half(x, negate=True, negate_x1=False):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x2 = -x2 if negate else x2
    x1 = -x1 if negate_x1 else x1
    x = torch.stack((x2, x1), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')

def negate_half(x):
    x = rearrange(x, '... (d r) -> ... d r', r = 2)
    x1, x2 = x.unbind(dim = -1)
    x = torch.stack((x1, -x2), dim = -1)
    return rearrange(x, '... d r -> ... (d r)')


def apply_rotary_emb(freqs, t, start_index = 0, scale = 1., seq_dim = -2, sym=False, reverse=False):
    dtype = t.dtype

    if t.ndim == 3:
        seq_len = t.shape[seq_dim]
        freqs = freqs[-seq_len:]

    rot_dim = freqs.shape[-1]
    end_index = start_index + rot_dim

    assert rot_dim <= t.shape[-1], f'feature dimension {t.shape[-1]} is not of sufficient size to rotate in all the positions {rot_dim}'

    t_left, t, t_right = t[..., :start_index], t[..., start_index:end_index], t[..., end_index:]
    if sym:
        t = (negate_half(t) * freqs.cos() * scale) + (rotate_half(t, negate=False) * freqs.sin() * scale)
    elif reverse:
        t = (t * freqs.cos() * scale) + (rotate_half(t, negate=False, negate_x1=True) * freqs.sin() * scale)
    else:
        t = (t * freqs.cos() * scale) + (rotate_half(t) * freqs.sin() * scale)


    out = torch.cat((t_left, t, t_right), dim = -1)

    return out.type(dtype)
