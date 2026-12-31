from pathlib import Path
import numpy as np
import torch
from models import DiT


def network(depth=3):
    return DiT(input_size=24, patch_size=6, stride=4, padding=1,
               hidden_size=96, depth=depth, num_heads=3, learn_sigma=True)


def frozen():
    net = network()
    flat = np.fromfile(Path(__file__).with_name("prior.f32"), dtype="<f4")
    torch.nn.utils.vector_to_parameters(torch.from_numpy(flat), net.parameters())
    return net.eval().requires_grad_(False)
