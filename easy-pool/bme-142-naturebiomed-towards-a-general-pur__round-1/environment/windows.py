"""Modified 4D operators. Extracted for CPU, with external random streams
and a measured feature input. See LICENSE for redistribution terms.
"""
import torch
from torch import nn
import torch.nn.functional as F

def window_partition(x, window_size):
    x_shape = x.size()
    b, d, h, w, t, c = x_shape
    x = x.view(
        b,
        d // window_size[0],
        window_size[0],
        h // window_size[1],
        window_size[1],
        w // window_size[2],
        window_size[2],
        t // window_size[3],
        window_size[3],
        c,
    )
    windows = (
        x.permute(0, 1, 3, 5, 7, 2, 4, 6, 8, 9)
        .contiguous()
        .view(-1, window_size[0] * window_size[1] * window_size[2] * window_size[3], c)
    )
    return windows

def window_reverse(windows, window_size, dims):
    b, d, h, w, t = dims
    x = windows.view(
        b,
        torch.div(d, window_size[0], rounding_mode="floor"),
        torch.div(h, window_size[1], rounding_mode="floor"),
        torch.div(w, window_size[2], rounding_mode="floor"),
        torch.div(t, window_size[3], rounding_mode="floor"),
        window_size[0],
        window_size[1],
        window_size[2],
        window_size[3],
        -1,
    )
    x = x.permute(0, 1, 5, 2, 6, 3, 7, 4, 8, 9).contiguous().view(b, d, h, w, t, -1)
    return x

def _build_local_masks(window_size, l_spat: int, l_temp: int):
    d, h, w, t = window_size
    coords = torch.stack(torch.meshgrid(
        torch.arange(d), torch.arange(h), torch.arange(w), torch.arange(t),
        indexing='ij'
    ), dim=-1).reshape(-1, 4)
    di = coords[:, 0].unsqueeze(1) - coords[:, 0].unsqueeze(0)
    hi = coords[:, 1].unsqueeze(1) - coords[:, 1].unsqueeze(0)
    wi = coords[:, 2].unsqueeze(1) - coords[:, 2].unsqueeze(0)
    ti = coords[:, 3].unsqueeze(1) - coords[:, 3].unsqueeze(0)
    half_s = l_spat // 2
    half_t = l_temp // 2
    eye = torch.eye(coords.size(0), dtype=torch.bool)
    spat_inside = (di.abs() <= half_s) & (hi.abs() <= half_s) & (wi.abs() <= half_s)
    mask_s = spat_inside & (ti == 0) & ~eye
    mask_t = (di == 0) & (hi == 0) & (wi == 0) & (ti.abs() <= half_t) & ~eye
    return mask_s, mask_t


class WindowBlock(nn.Module):
    def __init__(self, window_size=(2,2,2,4), shift_size=(0,0,0,0)):
        super().__init__()
        self.window_size, self.shift_size = window_size, shift_size
        mask_s, mask_t = _build_local_masks(window_size, 3, 3)
        self.register_buffer('local_mask_s', mask_s, persistent=False)
        self.register_buffer('local_mask_t', mask_t, persistent=False)
        self.register_buffer('local_card_s', mask_s.sum(dim=-1).to(torch.float32), persistent=False)
        self.register_buffer('local_card_t', mask_t.sum(dim=-1).to(torch.float32), persistent=False)

    def forward_part1(self, x):
        b, d, h, w, t, c = x.shape
        window_size, shift_size = self.window_size, self.shift_size
        pad_d0 = pad_h0 = pad_w0 = pad_t0 = 0
        pad_d1 = (window_size[0] - d % window_size[0]) % window_size[0]
        pad_h1 = (window_size[1] - h % window_size[1]) % window_size[1]
        pad_w1 = (window_size[2] - w % window_size[2]) % window_size[2]
        pad_t1 = (window_size[3] - t % window_size[3]) % window_size[3]
        x = F.pad(x, (0, 0, pad_t0, pad_t1, pad_w0, pad_w1, pad_h0, pad_h1, pad_d0, pad_d1))
        _, dp, hp, wp, tp, _ = x.shape
        dims = [b, dp, hp, wp, tp]
        if any(i > 0 for i in shift_size):
            shifted_x = torch.roll(
                x, shifts=(-shift_size[0], -shift_size[1], -shift_size[2], -shift_size[3]), dims=(1, 2, 3, 4)
            )
        else:
            shifted_x = x
        x_windows = window_partition(shifted_x, window_size)
        return x_windows, dims

    def restore(self, attn_windows, dims, shape):
        d,h,w,t = shape
        c = attn_windows.shape[-1]
        window_size, shift_size = self.window_size, self.shift_size
        shifted_x = window_reverse(attn_windows, window_size, dims)
        if any(i > 0 for i in shift_size):
            x = torch.roll(
                shifted_x, shifts=(shift_size[0], shift_size[1], shift_size[2], shift_size[3]), dims=(1, 2, 3, 4)
            )
        else:
            x = shifted_x
        if tuple(dims[1:]) != tuple(shape):
            x = x[:, :d, :h, :w, :t, :].contiguous()
        return x

    def survival(self, h):
        scale = h.size(-1) ** -0.5
        A_hat = torch.softmax(h @ h.transpose(-2, -1) * scale, dim=-1)
        mask_s = self.local_mask_s
        mask_t = self.local_mask_t
        neg_inf = torch.finfo(A_hat.dtype).min
        f_spat = A_hat.masked_fill(~mask_s, neg_inf).max(dim=-1).values
        f_temp = A_hat.masked_fill(~mask_t, neg_inf).max(dim=-1).values
        f_spat = f_spat.clamp(min=0.0)
        f_temp = f_temp.clamp(min=0.0)
        eps = 1e-8
        sum_s = (A_hat * mask_s).sum(dim=-1, keepdim=True)
        sum_t = (A_hat * mask_t).sum(dim=-1, keepdim=True)
        has_s = (self.local_card_s > 0).unsqueeze(0).unsqueeze(-1)
        has_t = (self.local_card_t > 0).unsqueeze(0).unsqueeze(-1)
        term_s = torch.where(has_s, f_temp.unsqueeze(-1) * A_hat / (sum_s + eps),
                             torch.zeros_like(A_hat))
        term_t = torch.where(has_t, f_spat.unsqueeze(-1) * A_hat / (sum_t + eps),
                             torch.zeros_like(A_hat))
        W = (0.5 * (term_s + term_t)).clamp(0.0, 1.0)
        card = (self.local_card_s + self.local_card_t).clamp(min=1.0)
        score = W.sum(dim=-1) / card.unsqueeze(0)
        score = score.clamp(0.0, 1.0)
        return 1.0 - score
