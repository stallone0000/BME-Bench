import torch
from einops import rearrange

def component_window_partition(x, window_size, part_dim='H'):
    if x == None:
        return None
    if window_size > 1:
        B, H, W, C = x.shape
        assert H % window_size == 0 and W % window_size == 0

        if part_dim == 'HW':
            x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
            x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
        elif part_dim == 'H':
            x = rearrange(x, 'b (h s) w c -> (b s) h w c', s=window_size)
        elif part_dim == 'W':
            x = rearrange(x, 'b h (w s) c -> (b s) h w c', s=window_size)
        else:
            raise NotImplementedError
    return x

def component_window_reverse(x, window_size, H, W, part_dim='H'):
    if window_size > 1:
        C = x.shape[-1]

        if part_dim == 'HW':
            x = x.view(-1, H // window_size, W // window_size, window_size, window_size, C)
            x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, H, W, C)
        elif part_dim == 'H':
            x = rearrange(x, '(b s) h w c -> b (h s) w c', s=window_size)
        elif part_dim == 'W':
            x = rearrange(x, '(b s) h w c -> b h (w s) c', s=window_size)
        else:
            raise NotImplementedError
    return x

def component_roll(x, shift_size, roll_dim='H', rolling=True):
    if x == None:
        return None
    if not rolling:  # unroll
        shift_size = -shift_size
    if roll_dim == 'HW':
        x = torch.roll(x, shifts=(-shift_size, -shift_size), dims=(1, 2))
    elif roll_dim == 'H':
        x = torch.roll(x, shifts=-shift_size, dims=1)
    elif roll_dim == 'W':
        x = torch.roll(x, shifts=-shift_size, dims=2)
    else:
        raise NotImplementedError
    return x


from rotary import apply_rotary_emb
from patch_embed import PatchEmbedSpatioTemporal


def scan(u):
    """Real one-state transfer, shared gate across channel pairs. B,L,C."""
    dt = 0.13 + 0.19 * torch.sigmoid(2 * u[..., :1] - u[..., 1:2])
    survival = (-dt.cumsum(1)).exp()
    return survival * ((-torch.expm1(-dt) / survival) * u).cumsum(1)


def both(u):
    a, b = scan(torch.cat((u, u.flip(1)))).chunk(2)
    return a + b.flip(1)


class Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.point = PatchEmbedSpatioTemporal(16, 1, 1, 1, 1, 4, bias=False).double()
        self.merge = PatchEmbedSpatioTemporal(16, 1, 2, 1, 4, 4, bias=False).double()
        with torch.no_grad():
            self.point.conv.weight.flatten().copy_(torch.tensor([1., -.5, .65, 1.]))
            self.merge.conv.weight.zero_()
            for ch in range(4):
                self.merge.conv.weight[ch, ch, :, :, 0] = torch.tensor(
                    [[[.5, .5], [.5, .5]], [[1., -1.], [1., -1.]],
                     [[.75, .75], [-.75, -.75]], [[.5, .5], [.5, .5]]][ch])
        self.requires_grad_(False)

    def stage(self, x, stride):
        b, h, w, t, c = x.shape
        j = torch.arange(h, dtype=x.dtype)
        f = torch.stack([torch.minimum(j[:, None], j), torch.maximum(j[:, None], j)], -1)
        f = (.58 * f).repeat_interleave(2, -1)
        ft = torch.arange(t, dtype=x.dtype)[:, None] * x.new_tensor([.42, .42, .13, .13])

        xt = rearrange(x, 'b h w t c -> (b h w) t c')
        xt = apply_rotary_emb(ft, xt)
        xt = apply_rotary_emb(ft, both(xt), reverse=True)
        xt = rearrange(xt, '(b h w) t c -> b h w t c', b=b, h=h)

        xs = rearrange(x, 'b h w t c -> (b t) h w c')
        xs = apply_rotary_emb(f, xs, sym=True)
        xs = component_roll(xs, stride)
        xs = component_window_partition(xs, stride)
        rows = scan(xs.reshape(-1, w, c)).reshape_as(xs)
        xs = both(xs.flatten(1, 2)).reshape_as(xs) + rows
        xs = component_window_reverse(xs, stride, h, w)
        xs = component_roll(xs, stride, rolling=False)
        xs = apply_rotary_emb(f, xs, sym=True, reverse=True)
        xs = rearrange(xs, '(b t) h w c -> b h w t c', b=b)
        return .60 * x + .36 * xs + 1.40 * xt

    def forward(self, r):
        x = self.point(rearrange(r, 't h w -> 1 1 h w t'))
        fine = self.stage(x, 4)
        coarse = self.stage(self.merge(rearrange(fine, 'b h w t c -> b c h w t')), 2)
        return (rearrange(fine[..., 0], '1 h w t -> t h w'),
                rearrange(coarse[..., :2], '1 h w t c -> t h w c'))

    def reconstruct(self, record):
        """Return a pair of packet correlations and motion powers."""
        raise NotImplementedError
