import torch
import torch.nn as nn
import torch.nn.functional as F
# Multi-Scale Convolution Module
class MultiScaleConv(nn.Module):
    def  __init__(self, in_channels, out_channels, ablation):
        """
        Multi-scale convolution with parallel branches using different kernel sizes.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels after fusion.
            ablation (dict): Ablation settings to enable/disable specific branches.
        """
        super(MultiScaleConv, self).__init__()
        fusion_in_channels = 0

        # Branch 1: Frequency-focused kernel (3x1)
        if ablation["use_multi_scale_freq"]:
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, 2, kernel_size=(3, 1), padding=(1, 0)),
                nn.SiLU()
            )
            fusion_in_channels += 2
        # Branch 2: Time-focused kernel (1x3)
        if ablation["use_multi_scale_time"]:
            self.branch2 = nn.Sequential(
                nn.Conv2d(in_channels, 2, kernel_size=(1, 3), padding=(0, 1)),
                nn.SiLU()
            )
            fusion_in_channels += 2
        # Branch 3: Joint frequency-time kernel (3x3)
        if ablation["use_multi_scale_joint"]:
            self.branch3 = nn.Sequential(
                nn.Conv2d(in_channels, 2, kernel_size=(3, 3), padding=(1, 1)),
                nn.SiLU()
            )
            fusion_in_channels += 2
        # Fusion layer to reduce concatenated channels back to out_channels

        if fusion_in_channels == 0:
            raise ValueError("At least one branch must be enabled in ablation settings.")

        self.fusion = nn.Sequential(
            nn.Conv2d(fusion_in_channels, out_channels, kernel_size=(1, 1)),
            nn.SiLU()
        )

        self.ablation = ablation

    def forward(self, x):
        # Apply each branch and concatenate results
        branches_res = []
        if self.ablation["use_multi_scale_freq"]:
            branches_res.append(self.branch1(x))
        if self.ablation["use_multi_scale_time"]:
            branches_res.append(self.branch2(x))
        if self.ablation["use_multi_scale_joint"]:
            branches_res.append(self.branch3(x))
        concat = torch.cat(branches_res, dim=1)  # Concatenate along channel dimension
        out = self.fusion(concat)
        return out


# Self-Attention Module along Time Axis
class TimeSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        """
        Multi-head self-attention applied along the time axis.

        Args:
            embed_dim (int): Feature dimension (number of channels).
            num_heads (int): Number of attention heads.
        """
        super(TimeSelfAttention, self).__init__()
        self.attn = nn.MultiheadAttention(embed_dim, num_heads)

    def forward(self, x):
        # Input shape: (N, C, H, W)
        N, C, H, W = x.shape
        # Permute to (W, N, H, C) for attention over time
        x = x.permute(3, 0, 2, 1)  # Time becomes sequence length
        # Reshape to (W, N*H, C) for MultiheadAttention
        x = x.reshape(W, N * H, C)
        # Apply self-attention
        attn_output, _ = self.attn(x, x, x)
        # Reshape back to (W, N, H, C)
        attn_output = attn_output.reshape(W, N, H, C)
        # Permute back to (N, C, H, W)
        attn_output = attn_output.permute(1, 3, 2, 0)
        return attn_output



class Temporal(nn.Module):
    """Shared response of a calibrated regional spectral patch."""
    def __init__(self):
        super().__init__()
        self.multi_scale = MultiScaleConv(2, 2, dict(use_multi_scale_time=True,
            use_multi_scale_freq=True, use_multi_scale_joint=True))
        self.attn = TimeSelfAttention(2, 1)
        with torch.no_grad():
            for p in self.parameters():
                p.zero_()
            m = self.multi_scale
            window = torch.tensor([.25, .5, .25])
            for i, (module, kernel) in enumerate(zip([m.branch1,m.branch2,m.branch3],
                    [window[:,None],window[None,:],torch.outer(window,window)])):
                for c in range(2):
                    module[0].weight[c,c] = kernel
                    m.fusion[0].weight[c,2*i+c] = 0.65
            self.attn.attn.in_proj_weight.copy_(torch.eye(2).repeat(3,1))
            self.attn.attn.out_proj.weight.copy_(torch.eye(2)*.55)

    def forward(self, x):
        x = x + self.multi_scale(x)
        return x + self.attn(x)


@torch.no_grad()
def features(activity, spectra):
    """[epoch, region, time] to contextual response at the same clock."""
    a, f = (torch.as_tensor(v, dtype=torch.float32) for v in (activity, spectra))
    x = (a[:,:,None,:] * f[None,:,:,None]).flatten(0,1)
    with torch.random.fork_rng(devices=[]):
        block = Temporal().eval()
    result = []
    for v in x.split(128):
        y = block(torch.stack([v, -v], dim=1))
        result.append((y[:,0]-y[:,1])*.25)
    y = torch.cat(result).view(*a.shape[:2],-1,a.shape[-1])
    return ((y*f[None,:,:,None]).sum(2)/f.square().sum(1)[None,:,None]).numpy()


def selective_scan_fn(u, delta, A, B, C, D, z, delta_bias, delta_softplus, return_last_state):
    """Single state per channel, four groups, no end state export."""
    dt = F.softplus(delta + delta_bias[None,:,None])
    decay = torch.exp(dt*A.view(1,-1,1))
    inp = dt*u*B.repeat_interleave(2,1).squeeze(2)
    state = torch.zeros_like(u[:,:,0])
    out = torch.empty_like(u)
    for j in range(u.size(-1)):
        state = decay[:,:,j]*state + inp[:,:,j]
        out[:,:,j] = state
    return out*C.repeat_interleave(2,1).squeeze(2) + D[None,:,None]*u


class Spatial(nn.Module):
    def __init__(self):
        super().__init__()
        self.dt_rank = self.d_state = 1
        self.x_proj_weight = torch.tensor([[.15,-1.8],[0.,1.],[0.,1.]]).repeat(4,1,1)
        self.dt_projs_weight = torch.ones(4,2,1)
        self.dt_projs_bias = torch.full((4,2),1.25)
        self.A_logs = torch.zeros(8,1)
        self.Ds = torch.full((8,),.38)

    def forward_corev0(self, x: torch.Tensor):
        self.selective_scan = selective_scan_fn

        B, C, H, W = x.shape
        L = H * W
        K = 4

        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1) # (b, k, d, l)

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        # x_dbl = x_dbl + self.x_proj_bias.view(1, K, -1, 1)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        # dts = dts + self.dt_projs_bias.view(1, K, -1, 1)

        xs = xs.float().view(B, -1, L) # (b, k * d, l)
        dts = dts.contiguous().float().view(B, -1, L) # (b, k * d, l)
        Bs = Bs.float().view(B, K, -1, L) # (b, k, d_state, l)
        Cs = Cs.float().view(B, K, -1, L) # (b, k, d_state, l)
        Ds = self.Ds.float().view(-1) # (k * d)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)  # (k * d, d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1) # (k * d)

        out_y = self.selective_scan(
            xs, dts,
            As, Bs, Cs, Ds, z=None,
            delta_bias=dt_projs_bias,
            delta_softplus=True,
            return_last_state=False,
        ).view(B, K, -1, L)
        assert out_y.dtype == torch.float

        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)

        return out_y[:, 0], inv_y[:, 0], wh_y, invwh_y


    def forward(self, x):
        B, C, H, W = x.shape
        y1, y2, y3, y4 = self.forward_corev0(x)
        y = y1 + y2 + y3 + y4
        return y.view(B,C,H,W)[:,0]


@torch.no_grad()
def maps(atlas, mask):
    x = torch.as_tensor(atlas, dtype=torch.float32)
    m = torch.as_tensor(mask, dtype=torch.float32).expand_as(x)
    u = torch.stack([x,m], dim=2).flatten(0,1)
    y = Spatial()(u).view_as(x)*m
    return (y/y.amax((1,2,3),keepdim=True)).numpy()


def volumes(coeff, basis):
    return (coeff @ basis.reshape(len(basis),-1)).reshape(len(coeff),*basis.shape[1:])
