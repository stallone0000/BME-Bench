import torch
import numpy as np
import torch.nn.functional as F


def _warp_with_flow(tensor: torch.Tensor,
                    flow,
                    mode: str = "bilinear",
                    padding_mode: str = "border",
                    align_corners: bool = True) -> torch.Tensor:
    if isinstance(flow, np.ndarray):
        flow = torch.from_numpy(flow).float()
        if tensor.is_cuda:
            flow = flow.cuda()

    flow = flow.to(tensor.dtype).to(tensor.device)

    B, C, H, W = tensor.shape


    if flow.shape[-2:] != (H, W):
        if flow.shape[-2:] == (1, 1):
            flow = flow.expand(B, 2, H, W)
        else:
            flow = F.interpolate(flow, size=(H, W), mode='bilinear', align_corners=True)


    ys = torch.linspace(-1.0, 1.0, H, device=tensor.device, dtype=tensor.dtype)
    xs = torch.linspace(-1.0, 1.0, W, device=tensor.device, dtype=tensor.dtype)
    base_y, base_x = torch.meshgrid(ys, xs, indexing='ij')
    base_grid = torch.stack((base_x, base_y), dim=-1)
    base_grid = base_grid.unsqueeze(0).expand(B, -1, -1, -1)


    dx = flow[:, 0]
    dy = flow[:, 1]
    dx_norm = (2.0 * dx) / max(W - 1, 1)
    dy_norm = (2.0 * dy) / max(H - 1, 1)
    flow_norm = torch.stack((dx_norm, dy_norm), dim=-1)


    grid = base_grid - flow_norm

    warped = F.grid_sample(
        tensor, grid,
        mode=mode,
        padding_mode=padding_mode,
        align_corners=align_corners
    )
    return warped

def warp_image_with_flow(image: torch.Tensor, flow) -> torch.Tensor:
    return _warp_with_flow(image, flow, mode="bilinear", padding_mode="border")

def warp_feature_with_flow(feat: torch.Tensor, flow) -> torch.Tensor:
    return _warp_with_flow(feat, flow, mode="bilinear", padding_mode="border")

