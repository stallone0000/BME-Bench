"""One shape and autograd smoke test, with no quality or calibration checks."""

import torch
from geometry import camera
from back_pro import Backprojector

torch.manual_seed(10)
dev = "cuda"
cam = camera(
    12,
    16,
    torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.57, 0.0, 0.0, 0.0, 0.0]], device=dev),
)
bp = Backprojector(cam)
atlas = torch.zeros(12, 12, 12, device=dev)
atlas[3:9, 3:9, 3:9] = 0.6
modes = torch.randn(378, 12, 12, 12, device=dev) * atlas * 0.01
modes[28:] = -modes[28:].abs()
data = cam(atlas[None])[0]
valid = torch.ones_like(data, dtype=torch.bool)
planes = torch.stack((data, valid.float())).requires_grad_()
prior = bp(planes[:, 0], planes[:, 1])
assert prior.shape == (2, 12, 12, 12)
assert torch.autograd.grad(prior.sum(), planes)[0].shape == planes.shape
with torch.no_grad():
    result = bp.refine(prior.detach(), data, valid, atlas, modes, 0.5)
assert result.shape == atlas.shape and result.is_cuda and result.dtype == atlas.dtype
print("CUDA interface OK")
