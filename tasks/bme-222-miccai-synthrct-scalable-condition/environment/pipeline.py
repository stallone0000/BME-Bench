import numpy as np
import torch
from fusion import Decoder
from transform import SpatialTransform, integrate_svf


def _sliding_slab_starts(
    depth: int,
    slab_depth: int,
    stride: int,
) -> tuple[list[int], int]:
    """Return slab starting positions and required padded depth."""
    if depth <= slab_depth:
        return [0], slab_depth

    last_start = int(
        np.ceil((depth - slab_depth) / stride) * stride
    )
    starts = list(range(0, last_start + 1, stride))

    return starts, last_start + slab_depth



def check(x, shape):
    if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.shape != shape:
        raise ValueError(f"expected float32 array {shape}")
    if not np.isfinite(x).all():
        raise ValueError("nonfinite field")
    return x


@torch.no_grad()
def decode(scan):
    model = Decoder()
    moving = scan["ct"]
    original_depth, height, width = moving.shape
    count, batch, _, slab_depth, _, _ = scan["raw"].shape
    stride = slab_depth // 2
    starts, padded_depth = _sliding_slab_starts(original_depth, slab_depth, stride)
    moving_padded = np.pad(moving, ((0, padded_depth-original_depth), (0, 0), (0, 0)))
    raw_slabs = torch.from_numpy(np.ascontiguousarray(
        check(model.calibrate(scan), scan["raw"].shape)))
    svf_full = torch.empty(batch, 3, padded_depth, height, width)
    svf_full[:, :, :stride] = raw_slabs[0, :, :, :stride]
    for index in range(count - 1):
        grouped = torch.stack([raw_slabs[index], raw_slabs[index + 1]], dim=1)
        bridge = moving_padded[starts[index]:starts[index] + slab_depth + stride]
        bridge_t = torch.from_numpy(bridge[None, None]).expand(batch, -1, -1, -1, -1)
        refined = model._refine_grouped_svf(grouped, bridge_t, model.residual, stride=stride)
        svf_full[:, :, starts[index + 1]:starts[index] + slab_depth] = refined[:, :, stride:slab_depth]
    svf_full[:, :, -stride:] = raw_slabs[-1, :, :, stride:]
    merged = svf_full[:, :, :original_depth].contiguous().numpy()
    out = model.predict(merged, moving, scan["lung"], scan["code"], scan["query"], scan["spacing"])
    return check(out, (len(scan["query"]), 3, *moving.shape))


def render(ct, velocity, spacing):
    stn = SpatialTransform(ct.shape)
    scale = torch.from_numpy(spacing).reshape(1, 3, 1, 1, 1)
    svf_t = torch.from_numpy(np.ascontiguousarray(velocity)) / scale
    flow_t = integrate_svf(svf_t, stn, steps=7)
    moving_t = torch.from_numpy(ct)[None, None].expand(len(velocity), -1, -1, -1, -1)
    warped_t = stn(moving_t, flow_t)
    return (flow_t * scale).numpy(), warped_t[:, 0].numpy()
