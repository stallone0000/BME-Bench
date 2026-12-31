"""Calibrated atlas interface. One row per biological program."""
import numpy as np
import torch
from encoder import PanelConfig, PanelGEXModel


class Vocabulary:
    n_special = 1

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return 1 + self.size

    def pad(self):
        return 0


def instrument(panel):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1532)
        model = PanelGEXModel(PanelConfig(d_model=32, d_input=16, dropout=0., num_heads=2,
                              num_rbf_kernels=8, rpe_hidden_dim=16),
                              Vocabulary(len(panel['peaks'])),
                              torch.tensor(panel['px']), torch.tensor(panel['gx']))
        with torch.no_grad():
            for block in model.encoder_layers[1:]:
                block.cross_gene_to_peak.v_proj.weight.mul_(2.5)
            model.pred_head.softmax_output.weight.mul_(6)
            model.dist_bias_module.abc_lambda.fill_(0.1)
    return model.eval().requires_grad_(False)


def tokens(panel):
    rows = [np.flatnonzero(x) for x in panel['open']]
    ids = np.zeros((len(rows), max(map(len, rows))), np.int64)
    for i, row in enumerate(rows):
        ids[i, :len(row)] = 1 + row
    peaks = panel['peaks'][np.maximum(ids-1, 0)]
    return tuple(map(torch.as_tensor, (ids, ids == 0, *peaks.transpose(2,0,1), *panel['genes'].T)))


def profiles(model, panel):
    """Per-state relative fragment and full transcript rates, before capture."""
    with torch.no_grad():
        rate = model(*tokens(panel)).double().numpy()
    log = np.log(rate + 1.e-6)
    z = (log-log.mean(0)) / np.maximum(log.std(0), .035)
    expr = np.exp(np.clip(.96*z, -2., 2.)) * panel['basal']
    return unit((.045 + panel['open']) * panel['yield']), unit(expr)


def unit(x):
    return x / x.sum(-1, keepdims=True)


def register(x, index):
    """Return RNA in chromatin coordinates, with zero extension."""
    turn, step = divmod(int(index), 9)
    dy, dx = divmod(step, 3)
    y = np.rot90(x[:, ::-1] if turn >= 4 else x, turn % 4)
    h, w = y.shape[:2]
    return np.pad(y, [(1,1), (1,1)] + [(0,0)]*(x.ndim-2))[2-dy:2-dy+h, 2-dx:2-dx+w]
