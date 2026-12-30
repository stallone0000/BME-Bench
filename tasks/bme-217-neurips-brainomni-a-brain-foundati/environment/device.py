"""Frozen mixed-array calibration and synthesis."""
import torch
from spatial import ForwardSolution


@torch.no_grad()
def field(query, gain):
    # One zero-current anchor. Each head has a 17-dimensional key space.
    eye = torch.eye(17, dtype=torch.float64)
    f = ForwardSolution(34, 2, 0.).double().eval()
    f.kv.weight.copy_(torch.eye(34, dtype=eye.dtype).repeat(2, 1))
    f.kv.bias.zero_()
    f.proj.weight.copy_(torch.eye(34, dtype=eye.dtype))
    f.proj.bias.zero_()
    maps = f(torch.as_tensor(query)[None], torch.cat([eye, eye], 1)[None])[0]
    return ((maps[:, :16] - maps[:, 17:33]) * torch.as_tensor(gain)[:, None]).numpy()
