"""Fixed camera calibration and two-stage interface."""
import numpy as np
import torch
from torch import nn
from MoE.Lora import MLoraLinear


def instrument():
    with torch.random.fork_rng():
        torch.manual_seed(184)
        base = nn.Linear(6, 3, bias=False, dtype=torch.float64)
        block = MLoraLinear(1, 1, base).double()
        with torch.no_grad():
            base.weight.copy_(torch.eye(3, 6))
            for j, (expert, gate) in enumerate(zip(block.experts, block.gates)):
                expert.lora_A.zero_()
                expert.lora_A[0, 3+j] = 1
                expert.lora_B[:, 0] = -torch.tensor([
                    [.83, .16, .04], [.12, .91, .21], [.07, .14, .79]
                ][j])
                gate[0].weight.copy_(torch.eye(3, 6).roll(j, 0))
                gate[0].bias.zero_()
    return block.eval().requires_grad_(False)


def run(raw, query, sensitivity, position, anchors, centers):
    import utils
    block = instrument()
    block.get_query(torch.from_numpy(query))
    observed = block(torch.from_numpy(raw)).numpy()
    rgb = block.recover(observed, sensitivity, position)
    if not isinstance(rgb, np.ndarray) or rgb.shape != (3, raw.shape[1]):
        raise ValueError("expected (3, frames)")
    if rgb.dtype != np.float64 or not np.isfinite(rgb).all():
        raise ValueError("invalid optical reconstruction")
    heads = utils.measure(rgb.copy(), anchors, centers, 30.)
    return (rgb, *heads)
