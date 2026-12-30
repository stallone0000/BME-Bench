from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from models.quant import VectorQuantizer2
from models.var_eeg import VAREEG

LEVELS = (1, 2, 4, 8)

def instrument(load=True):
    q = VectorQuantizer2(17, 1, False, v_patch_nums=LEVELS, quant_resi=0)
    q.embedding.weight.data[:, 0] = torch.linspace(-1, 1, 17)
    q.requires_grad_(False)
    model = VAREEG(SimpleNamespace(Cvae=1, vocab_size=17, quantize=q),
                   depth=2, embed_dim=48, num_heads=3, mlp_ratio=2.,
                   patch_nums=LEVELS, cond_drop_rate=0.,
                   flash_if_available=False, fused_if_available=False)
    if load:
        weights = np.load(Path(__file__).with_name("instrument.npy"), allow_pickle=False)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights), model.parameters())
        model.eval().requires_grad_(False)
    return model

def screen(e):
    """Signed visual contrast calibration, e is a float32 tensor [batch,8]."""
    u = torch.arange(8).add(.5) * (torch.pi / 8)
    y, x = torch.meshgrid(u, u, indexing='ij')
    basis = torch.stack([torch.cos(i*x)*torch.cos(j*y) for i,j in
                         [(0,0),(1,0),(0,1),(1,1),(2,1),(1,2),(3,0),(0,3)]])
    return torch.tanh(.45 * (e @ basis.flatten(1))).reshape(-1,8,8)
