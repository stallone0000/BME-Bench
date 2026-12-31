"""Fixed GPU measurement code."""
import torch
from torch.nn import functional as F


class _Box(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return F.avg_pool3d(x, k, 1, k//2)

    @staticmethod
    def backward(ctx, dy):
        k = ctx.k
        return F.avg_pool3d(dy, k, 1, k//2), None


def fused_lncc_loss(pred, target, kernel_size, smooth_dr):
    p, t, pp, tt, pt = _Box.apply(torch.cat(
        (pred, target, pred.square(), target.square(), pred*target), 1
    ), kernel_size).chunk(5, 1)
    vp = (pp - p.square()).clamp_min(0)
    vt = (tt - t.square()).clamp_min(0)
    return 1 - ((pt - p*t) / ((vp + smooth_dr)*(vt + smooth_dr)).sqrt()).mean()


def lattice(u):
    d, h, w = u.shape[:3]
    return F.affine_grid(torch.eye(3, 4, device=u.device)[None],
                         (1, 1, d, h, w), align_corners=True)[0]


def observe(engine, pair, field, base):
    with torch.enable_grad():
        u = field.detach().requires_grad_()
        grid = base + u * u.new_tensor([2/(n-1) for n in u.shape[:3][::-1]])
        warped = F.grid_sample(pair[1:2], grid[None], padding_mode='border',
                               align_corners=True)
        loss = engine(warped, pair[:1])
        return torch.autograd.grad(loss, u)[0]


def pyramid(pair, scale):
    if scale == 1:
        return pair
    r = scale
    k = torch.arange(-r, r+1, device=pair.device).float()
    k = torch.softmax(-2*(k/scale)**2, 0)
    x = pair.flatten(0, 1)[:, None]
    for i in range(3):
        shape = [1]*5
        shape[2+i] = 2*r+1
        pad = [0]*6
        pad[4-2*i:6-2*i] = [r, r]
        x = F.conv3d(F.pad(x, pad, mode='replicate'), k.view(shape))
    return x[:, 0, ::scale, ::scale, ::scale].unflatten(0, pair.shape[:2])


def rectify_scan(pair, offsets):
    """Read out the moving stack at estimated detector coordinates."""
    _, _, d, h, w = pair.shape
    base = lattice(pair.new_empty(d, h, w, 3))
    if offsets.ndim == 3:
        offsets = F.pad(offsets[:, :, None], (0,0,0,2))
    basis = torch.cat([torch.ones_like(base[..., :1]), base[..., :2]], -1)
    xy = torch.einsum("dhwk,cdkj->cdhwj", basis, offsets)
    grid = base[None] + F.pad(xy * xy.new_tensor([2/(w-1), 2/(h-1)]), (0,1))
    aligned = F.grid_sample(pair[1, :, None], grid, padding_mode='border',
                            align_corners=True)[:, 0]
    return torch.stack((pair[0], aligned))
