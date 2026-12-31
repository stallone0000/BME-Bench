"""Two-dimensional feature registration backend."""
import torch
from torch.nn import functional as F
from .sampling import bilinear_grid_sampling
from .utils import gaussian_1d, separable_filtering, img2v_2d, v2img_2d

align_corners = False


class IFTLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, warp, fixed_feature, moving_feature, grid, gaussian_grad):
        ctx.save_for_backward(warp, fixed_feature, moving_feature, grid, gaussian_grad)
        return warp

    @staticmethod
    def backward(ctx, grad_warp):
        warp, fixed_feature, moving_feature, grid, gaussian_grad = ctx.saved_tensors
        grad_warp = img2v_2d(separable_filtering(v2img_2d(grad_warp), gaussian_grad))
        with torch.enable_grad():
            warp = warp.detach().requires_grad_(True)
            moved_feature = bilinear_grid_sampling(moving_feature, grid + warp)
            loss = F.mse_loss(moved_feature, fixed_feature)
            rho = torch.autograd.grad(loss, [warp], create_graph=True)[0]
            prod = torch.sum(grad_warp * rho)
            gf, gm = torch.autograd.grad(-prod, [fixed_feature, moving_feature])
        return None, gf, gm, None, None


def multi_scale_warp_solver(fixed_features, moving_features, iterations):
    v2img, img2v = v2img_2d, img2v_2d
    gaussian_grad = gaussian_1d(torch.tensor(0.68), truncated=3.)
    gaussian_warp = gaussian_1d(torch.tensor(0.37), truncated=3.)
    loss_function = F.mse_loss
    batch_size, shape = fixed_features[0].shape[0], fixed_features[0].shape[2:]
    n_dims = len(shape)
    # initialize flow
    warp = torch.zeros((batch_size, *shape, n_dims), dtype=torch.float32, device=fixed_features[0].device)
    all_warps = []
    for level, (iter_scale, (fixed_feature, moving_feature)) in enumerate(zip(iterations, zip(fixed_features, moving_features))):
        init_affine = torch.eye(n_dims, n_dims+1, device=fixed_feature.device).unsqueeze(0).repeat(batch_size, 1, 1)
        grid = F.affine_grid(init_affine, fixed_feature.shape, align_corners=align_corners)
        warp.requires_grad_(True)
        with torch.no_grad():
            for step in range(1, iter_scale+1):
                # temporarily enable gradient here
                with torch.enable_grad():
                    moved_feature = F.grid_sample(moving_feature.detach(), grid + warp, padding_mode='border', align_corners=align_corners)
                    loss = loss_function(moved_feature, fixed_feature.detach())
                    warp_grad = torch.autograd.grad(loss, warp)[0].detach()
                learning_rate = 1.32 * fixed_feature.numel() / 96**2
                warp_grad = img2v(separable_filtering(v2img(warp_grad), gaussian_grad))
                warp_update = warp - learning_rate * warp_grad
                warp_update = img2v(separable_filtering(v2img(warp_update), gaussian_warp))
                warp.copy_(warp_update)
        warp = IFTLayer.apply(warp, fixed_feature, moving_feature, grid, gaussian_grad)
        all_warps.append(warp)
        if level != len(iterations) - 1:
            new_shape = fixed_features[level+1].shape[2:]
            warp = img2v(F.interpolate(v2img(warp.detach()), size=new_shape,
                                       mode='bilinear', align_corners=align_corners))
    return all_warps


def register(features, marks):
    """Learn a shared linear readout at each resolution from sparse correspondences."""
    landmarks = torch.as_tensor(marks, dtype=torch.float32)
    grid = ((landmarks[:, :2] + 0.5) / 48 - 1)[None, None]
    target = landmarks[:, 2:] - landmarks[:, :2]
    weights = [torch.eye(f.shape[1], requires_grad=True) for f in features]

    def solve():
        streams = [F.conv2d(f, w[:, :, None, None]) for f, w in zip(features, weights)]
        return multi_scale_warp_solver([s[:1] for s in streams], [s[1:] for s in streams], (10, 8))

    outer = 0.
    for u in solve():
        pred = F.grid_sample(v2img_2d(u), grid, align_corners=False)[0, :, 0].T * 48
        outer = outer + F.smooth_l1_loss(pred, target, beta=0.5)
    grads = torch.autograd.grad(outer, weights)
    with torch.no_grad():
        for w, g in zip(weights, grads):
            w.sub_(0.06 * g / (g.norm() + 1e-6))
    return solve()[-1].detach()[0].numpy() * 48
