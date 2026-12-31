from pathlib import Path

import numpy as np
import torch

from .vae import PanelVAE

ROOT = Path(__file__).parent


def network():
    return PanelVAE(24, 4, 2, 1, 4, 4, 0., 72, 'mean', -12., 8., True,
                    'softmax', expr_proj_mode='multiplicative',
                    decoder_query_mode='z_modulated',
                    tissue_code_dim=8, tissue_prior_mode='diagonal')


def frozen():
    model = network()
    with np.load(ROOT / 'weights.npz', allow_pickle=False) as weights:
        model.load_state_dict({key: torch.from_numpy(weights[key]) for key in weights})
    return model.eval().requires_grad_(False)


def encode_panel(model, x):
    x = torch.as_tensor(x, dtype=torch.float32)
    g = torch.arange(72).expand(len(x), -1)
    return model.encode({}, torch.log1p(10000 * (x / x.sum(1, keepdim=True))),
                        gene_indices=g)[1]


def readout(model, z):
    g = torch.arange(72).expand(len(z), -1)
    genes = model._build_gene_embeddings({}, g)
    return model.get_representation(z), model.decode(z, genes, None, gene_indices=g)[0]
