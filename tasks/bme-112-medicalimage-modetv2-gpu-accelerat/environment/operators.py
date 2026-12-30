import ctypes as ct
import torch
import torch.nn as nn
import torch.nn.functional as nnf

_kernel = ct.CDLL('/usr/local/lib/local.so').launch
_kernel.argtypes = [ct.c_void_p]*4 + [ct.c_int]*6 + [ct.c_void_p]


def scores(q, k, bias):
    q, k, bias = q.contiguous(), k.contiguous(), bias.contiguous()
    b, n, d, h, w, c = q.shape
    assert k.shape == (b,n,d+2,h+2,w+2,c) and bias.shape == (n,3,3,3)
    assert all(t.device == q.device and t.is_cuda and t.dtype == torch.float32
               for t in (q,k,bias))
    out = q.new_empty(b,n,d,h,w,27)
    error = _kernel(q.data_ptr(), k.data_ptr(), bias.data_ptr(), out.data_ptr(),
                    b,n,d,h,w,c,torch.cuda.current_stream().cuda_stream)
    if error:
        raise RuntimeError(f'GPU launch failed {error}')
    return out


class SpatialTransformer(nn.Module):
    """
    N-D Spatial Transformer
    """

    def __init__(self, size, mode='bilinear'):
        super().__init__()

        self.mode = mode

        # create sampling grid
        vectors = [torch.arange(0, s) for s in size]
        grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids)
        grid = torch.unsqueeze(grid, 0)
        grid = grid.type(torch.FloatTensor)

        self.register_buffer('grid', grid)

    def forward(self, src, flow):
        # new locations
        new_locs = self.grid + flow
        shape = flow.shape[2:]

        # need to normalize grid values to [-1, 1] for resampler
        for i in range(len(shape)):
            new_locs[:, i, ...] = 2 * (new_locs[:, i, ...] / (shape[i] - 1) - 0.5)

        # move channels dim to last position
        # grid_sample takes x, y, z coordinates
        if len(shape) == 2:
            new_locs = new_locs.permute(0, 2, 3, 1)
            new_locs = new_locs[..., [1, 0]]
        elif len(shape) == 3:
            new_locs = new_locs.permute(0, 2, 3, 4, 1)
            new_locs = new_locs[..., [2, 1, 0]]

        return nnf.grid_sample(src, new_locs, align_corners=True, mode=self.mode, padding_mode='border')


class VecInt(nn.Module):
    """
    Integrates a vector field via scaling and squaring.
    """

    def __init__(self, inshape, nsteps=7):
        super().__init__()

        assert nsteps >= 0, 'nsteps should be >= 0, found: %d' % nsteps
        self.nsteps = nsteps
        self.scale = 1.0 / (2 ** self.nsteps)
        self.transformer = SpatialTransformer(inshape)

    def forward(self, vec):
        vec = vec * self.scale
        for _ in range(self.nsteps):
            vec = vec + self.transformer(vec, vec)
        return vec


class LocalField(nn.Module):
    def __init__(self, dim, num_heads, kernel_size=3, qk_scale=1.):
        super().__init__()

        self.num_heads = num_heads
        self.head_dim = dim // self.num_heads
        self.scale = qk_scale or self.head_dim ** -0.5
        self.kernel_size = kernel_size
        self.win_size = kernel_size // 2
        vectors = [torch.arange(-s // 2 + 1, s // 2 + 1) for s in [kernel_size] * 3]
        grids = torch.meshgrid(vectors, indexing='ij')
        grid = torch.stack(grids, -1).type(torch.FloatTensor)
        v = grid.reshape(self.kernel_size ** 3, 3)
        self.register_buffer('v', v)

    def forward(self, q, k, bias):
        B, H, W, T, C = q.shape

        q = q.reshape(B, H, W, T, self.num_heads, C // self.num_heads).permute(0, 4, 1, 2, 3,
                                                                               5) * self.scale  # 1,heads,H,W,T,dims
        pd = self.kernel_size - 1  # 2
        pdr = pd // 2  # 1

        k = k.permute(0, 4, 1, 2, 3)  # 1, C, H, W, T
        k = nnf.pad(k, (pdr, pdr, pdr, pdr, pdr, pdr))  # 1, C, H+2, W+2, T+2
        k = k.reshape(B, self.num_heads, C // self.num_heads, H + pd, W + pd, T + pd).permute(0, 1, 3, 4, 5,
                                                                                              2)  # 1,heads,H+2,W+2,T+2,dims
        attn = scores(q, k, bias)
        attn = attn.softmax(dim=-1)  # B h H W T num_tokens
        x = (attn @ self.v)  # B x N x heads x 1 x 3
        x = x.permute(0, 1, 5, 2, 3, 4).reshape(B, -1, H, W, T)

        return x
