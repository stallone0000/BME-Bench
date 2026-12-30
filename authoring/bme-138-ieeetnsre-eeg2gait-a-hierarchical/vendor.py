import ast, os
from pathlib import Path

src = Path('upstream-repo/models')
dest = Path(os.environ['DEST'])
model = (src / 'GaitGraph_model.py').read_text().splitlines()

def lines(i, j):
    return '\n'.join(model[i - 1:j]) + '\n'

def strip(s):
    tree = ast.parse(s)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and ast.get_docstring(node):
            node.body.pop(0)
    return ast.unparse(tree) + '\n'

conv = next(
    n for n in ast.parse((src / 'DCN_model.py').read_text()).body
    if getattr(n, 'name', '') == 'Conv2dWithConstraint'
)

# Extract firstLayer from upstream GaitGraph_model.py and switch ZeroPad2d to strictly causal (9 past, 0 future).
first_layer = lines(747, 769).replace(
    'self.kernel_width // 2 - 1,\n                    self.kernel_width // 2,',
    'self.kernel_width - 1,\n                    0,'
)

code = '''import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

''' + ast.unparse(conv) + '\n' + lines(23, 37) + '''
class SensorGraph(nn.Module):
''' + lines(247, 411) + '''
    def __init__(self, xyz, lead):
        super().__init__()
        nChan = self.nChan = len(xyz)
        self.kernel_width = 10
        self.nFilt_FirstLayer = 12
''' + first_layer + '''
        r = np.linalg.norm(xyz[:, None] - xyz[None], axis=-1)
        adjacency_matrix = torch.as_tensor((r < 30) & (r > 0), dtype=torch.float32)
        init_adj_matrix = adjacency_matrix.clone()
''' + lines(857, 864) + '''
        gcn_last_act = 'elu'
        gcn_norm = True
        gcn_residual = True
''' + lines(879, 897) + '''
        self.spatialLayer = Conv2dWithConstraint(12, 12, (nChan, 1), bias=False, groups=12, max_norm=2)
        with torch.no_grad():
            local = self.firstLayer[1]
            local.weight.zero_()
            # Calibrated causal peaked-latency non-minimum-phase 10-tap cortical impulse responses (tap 9 is lag 0).
            lags = np.arange(self.kernel_width, dtype=np.float64)
            decays = np.linspace(0.54, 0.68, 12)
            freqs = np.linspace(0.06, 0.28, 12)
            alphas = np.array([0.28, 0.32, 0.25, 0.30, 0.26, 0.34, 0.27, 0.31, 0.24, 0.33, 0.29, 0.35])
            kernels = np.empty((12, self.kernel_width), dtype=np.float64)
            for f in range(12):
                h = (lags + alphas[f]) * (decays[f] ** lags) * np.cos(freqs[f] * lags)
                h /= h.sum()
                kernels[f] = h[::-1]
            local.weight[:, 0, 0, :].copy_(torch.as_tensor(kernels, dtype=torch.float32))
            local.bias.copy_(torch.linspace(-0.08, 0.08, 12, dtype=torch.float32))
            # Paracentral motor-strip emphasis in shallow branch; longitudinal anisotropy in deeper branch.
            radial2 = xyz[:, 0] ** 2 + xyz[:, 1] ** 2
            motor_w = 0.75 + 0.50 * np.exp(-radial2 / (2.0 * 52.0 ** 2))
            self.adjs[0].mul_(torch.as_tensor(0.5 * (motor_w[:, None] + motor_w[None, :]), dtype=torch.float32))
            transverse = xyz[:, None, 0] - xyz[None, :, 0]
            self.adjs[1].mul_(torch.as_tensor(np.exp(-(transverse / 22.0) ** 2), dtype=torch.float32))
            # Distinct calibrated cross-feature mixing, layer normalization, and biases across depth-1 and depth-2 branches.
            eye = torch.eye(12)
            w1 = 0.42 * eye + 0.14 * eye.roll(1, 1) - 0.08 * eye.roll(-1, 1) + 0.07 * eye.roll(6, 1)
            w2a = 0.44 * eye - 0.12 * eye.roll(2, 1) + 0.10 * eye.roll(6, 1)
            w2b = 0.42 * eye + 0.15 * eye.roll(-1, 1) + 0.09 * eye.roll(5, 1)
            b_vals = (
                torch.linspace(-0.06, 0.06, 12),
                torch.linspace(0.05, -0.05, 12),
                torch.linspace(-0.04, 0.07, 12),
            )
            for layer, w, bv in zip((self.GE1.layers[0], self.GE2.layers[0], self.GE2.layers[1]), (w1, w2a, w2b), b_vals):
                layer.linear.weight.copy_(w)
                layer.linear.bias.copy_(bv)
                layer.norm.weight.copy_(torch.full((12,), 0.35))
                layer.norm.bias.copy_(0.5 * bv)
            self.spatialLayer.weight[:, 0, :, 0].copy_(torch.as_tensor(np.linalg.pinv(lead), dtype=torch.float32))
        self.requires_grad_(False)
        self.eval()

''' + lines(1178, 1263) + '''
    def forward(self, x):
''' + lines(1570, 1594) + '''
        x_reshaped = x_gcn.reshape(B * T, C, F_dim)
        adjs = self.get_adj(self_loop=True)
        x_gcn1 = self.GE1(x_reshaped, adjs[0])
        x_gcn2 = self.GE2(x_reshaped, adjs[1])
        x_gcn1 = x_gcn1.reshape(B, T, C, F_dim).permute(0, 3, 2, 1)
        x_gcn2 = x_gcn2.reshape(B, T, C, F_dim).permute(0, 3, 2, 1)
''' + lines(1676, 1694) + '''
        return x[:, :, 0].transpose(1, 2)

    @torch.no_grad()
    def encode(self, montage):
        x = torch.as_tensor(np.ascontiguousarray(montage.T), dtype=torch.float32)
        return self(x[None, None])[0].numpy().astype(np.float64)
'''

code = code.replace('GaitGraph_tmp', 'SensorGraph')
clean = strip(code)
for marker, anchor in [
    ('# Calibrated causal', '            lags ='),
    ('# Paracentral motor-strip', '            radial2 ='),
    ('# Distinct calibrated', '            eye ='),
]:
    for line in code.splitlines():
        if line.strip().startswith(marker):
            clean = clean.replace(anchor, line + '\n' + anchor, 1)

(dest / 'graph.py').write_text(clean + '''
    @staticmethod
    def restore(eeg, xyz, lead, gradient, nuisance, sigma):
        # BEGIN EDIT
        return np.zeros((len(eeg), 12), dtype=np.float64), np.zeros((len(eeg), 2), dtype=np.float64)
        # END EDIT
''')

loss = next(
    n for n in ast.parse((src.parent / 'utils/FreDF.py').read_text()).body
    if getattr(n, 'name', '') == 'FreDFLossWithEncouraging'
)
(dest / 'trajectory.py').write_text(strip('''import numpy as np
import torch
import torch.nn as nn
import torch.fft as fft

''' + ast.unparse(loss).replace('FreDFLossWithEncouraging', 'Trajectory')) + '''
    @staticmethod
    def decode(tokens, graph, lead, atlas):
        # BEGIN EDIT
        return np.broadcast_to(atlas[:, 0, :].reshape(6), (len(tokens), 6)).astype(np.float64).copy()
        # END EDIT
''')
