"""Modified spatial scan cores. Fixed CPU projections, one descriptor per tile."""
import torch
from scan import selective_scan_ref


class Projection:
    def __init__(self, decay, skip):
        self.dt_rank = self.d_state = self.Lreg = 1
        self.reg = torch.tensor([[[0.], [1.]]])
        self.x_proj_weight = torch.tensor([[[.18, 0.], [0., 1.], [0., 1.]]]).repeat(4, 1, 1)
        self.dt_projs_weight = torch.ones(4, 2, 1)
        self.Ds = torch.full((8,), skip)
        self.A_logs = torch.full((8, 1), decay).log()
        self.dt_projs_bias = torch.full((8,), -1.)
        self.selective_scan = selective_scan_ref


class Extract(Projection):
    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        r = self.reg.expand(B, 1, C, self.Lreg)
        r = torch.stack([r for _ in range(K)], dim=1).permute(0, 1, 3, 4, 2)
        r = r.squeeze(-1)

        xs = torch.cat([xs, r], dim=-1)
        L = L + self.Lreg

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)

        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        r = out_y[:, :, :, -self.Lreg:]  # B, K, C, Lreg
        L = L - self.Lreg
        r = r.sum(dim=1)

        out_y = out_y[:, :, :, :-self.Lreg]
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y, r


class Retrieve(Projection):
    def forward_core(self, x: torch.Tensor, r):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)

        r = r.permute(0, 2, 1)
        r = torch.stack([r for _ in range(K)], dim=1)
        xs = torch.cat([r, xs], dim=-1)
        Lreg = r.shape[-1]
        L = L + Lreg

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)

        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        out_y = out_y[:, :, :, Lreg:]
        L = L - Lreg

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y


class Front:
    """Modified feature and bank path of the tracking head."""

    def __init__(self):
        self.reger = Extract(.75, 2.)
        self.reg_retrival = Retrieve(.85, 1.)
        self.regbank = None

    @torch.inference_mode()
    def forward(self, frame):
        b, h, w = frame.shape
        tiles = torch.from_numpy(frame).float().reshape(b,h//4,4,w//4,4)
        tiles = tiles.transpose(2,3).reshape(-1,4,4) / 255
        x = torch.stack((tiles, torch.ones_like(tiles)), dim=1)
        *views, reg = self.reger.forward_core(x)
        reg = reg / reg[:, 1:2]
        reg[:, 1] = 1.
        regbank = self.regbank
        if regbank is not None:
            regbank = torch.concatenate([regbank, reg], dim=-1)
        else:
            regbank = reg
            self.zf = x.mean((2,3),keepdim=True)
        self.regbank = regbank[:, :, -8:]
        z = self.reg_retrival.forward_core(self.zf, self.regbank.transpose(1,2))
        y = sum(views)
        search = (y[:,0]/y[:,1]).view(b,h//4,w//4,4,4).transpose(2,3).reshape(b,h,w)
        z = sum(z)
        template = (z[:,0]/z[:,1]).view(b,h//4,w//4)
        return search.numpy(), template.numpy()
# === EDITABLE HEAD ===
"""Modified tracking head. Implement the image evidence stage here."""


class TransHead:
    def __init__(self, initial):
        self.initial = initial

    def forward(self, search, template):
        raise NotImplementedError
