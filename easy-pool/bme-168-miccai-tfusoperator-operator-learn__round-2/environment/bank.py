"""Frozen field bank and acquisition geometry."""
from pathlib import Path
import torch
import numpy as np
from models.model import FieldModel

def build():
    return FieldModel(embed_dim=36, patch_size=3, focal_grid=(4,4,4),
                      num_latents=12, num_heads=3, depth=2, mlp_ratio=2,
                      domain_size_mm=(96.,)*3, cond_dropout=0.,
                      ct_stem_depth=1, ct_stem_channels=4)

def load():
    net=build()
    data=np.fromfile(Path(__file__).with_name("bank.f32"),dtype='<f4')
    torch.nn.utils.vector_to_parameters(torch.from_numpy(data),net.parameters())
    return net.eval().requires_grad_(False)
