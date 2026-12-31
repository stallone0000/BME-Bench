from pathlib import Path
import json, shutil
r=Path('upstream-repo')
e=Path('../../tasks')/json.load(open('seed_spec.json'))['task_id']/'environment'
shutil.copy(r/'LICENSE', e/'LICENSE')
def src(name):
    return (r/'code'/name).read_text()
def save(name,s):
    (e/name).write_text('\n'.join(l.rstrip() for l in s.strip().splitlines() if 'https://' not in l)+'\n')
save('geometry.py',src('datasets/geometry.py').split('class Geometry_nonuniform')[0])
save('sampling.py',src('models/utils.py').split('class MLP')[0])
save('quant.py',src('models/ema_codebook.py').split('if __name__')[0])
s=src('models/encoder.py')
save('encoder.py','''import torch.nn as nn
import numpy as np
from sampling import query_view_feats


class EncoderV_mv(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

'''+s[s.index('    def forward'):s.index('class EncoderV_ct')]+'''
    # Extension
    def calibrate(self, scan):
        """Return registered sparse enhancement projections and private state."""
        raise NotImplementedError
''')
save('point_decoder.py',src('models/point_decoder.py')+'''

    # Extension
    def reconstruct(self, scan, views, response, state):
        """Return the enhancement field on the voxel lattice."""
        raise NotImplementedError
''')
s=src('models/model_v7.py')
import textwrap
save('model.py','''import torch
from torch import nn
from sampling import query_view_feats, index_3d
from encoder import EncoderV_mv
from point_decoder import PointDecoder
from quant import WrappedEMAVQ3d


class Pyramid(nn.Module):
    def forward(self, x):
        return [nn.functional.avg_pool2d(x, 2), x]


class Model_mv(nn.Module):
    """Fixed, physically scaled fusion trunk."""
    def __init__(self):
        super().__init__()
        self.encoder = EncoderV_mv(Pyramid())
        self.cb = nn.ModuleList()
        self.decoders = nn.ModuleList()
        with torch.no_grad():
            for i in range(2):
                cb = WrappedEMAVQ3d(64, 1)
                cb.freeze()
                for layer in (cb.pre_quant, cb.post_quant):
                    layer.weight.fill_(1)
                    layer.bias.zero_()
                cb.codebook.embedding.weight[:, 0] = torch.arange(64) * .005
                self.cb.append(cb)
                layer = nn.Conv3d(i+1, 1, 3, padding=1, bias=False)
                layer.weight.zero_()
                layer.weight[0, 0, 1, 1, 1] = 1 if not i else .6
                if i:
                    layer.weight[0, 1].fill_(.4/27)
                self.decoders.append(layer)
            self.point_decoder = PointDecoder([3, 1], use_bn=False)
            head = self.point_decoder.mlps[0][0]
            head.weight[0, :, 0] = torch.tensor([.45, .15, .4])
            head.bias.zero_()
        self.eval()

    def encode(self, data):
        loss_vq_all = 0.
        n_layer = 0
'''+textwrap.indent(textwrap.dedent(s[s.index('            feats_3d, feats_2d = self.encoder'):s.index("        return {\n            'feats_2d'")]),'        ')+s[s.index("        return {\n            'feats_2d'"):s.index('    def forward(self, data')])
