import ast, pathlib,sys
root=pathlib.Path(__file__).parent/'upstream-repo'
def extract(file, names):
    for n in ast.walk(ast.parse((root/file).read_text())):
        if isinstance(n,ast.FunctionDef) and n.name in names:
            if ast.get_docstring(n): n.body.pop(0)
            n.decorator_list=[]
            print(ast.unparse(n)+'\n')
print('''"""Channel-major EEG route operators."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt
import numpy as np

''')
extract('physiowave/eeg_c1/model.py',['apply_patch_mask_to_signal','patchify','normalize_patches'])
print('''
class Mixer(nn.Module):
    """Four full-rate scales per channel, one output row."""
    def __init__(self, rate):
        super().__init__()
        self.patch_len = rate // 2
        self.eps = 1e-6
        self.stat_norm = nn.LayerNorm(4)
        self.mlp = nn.Sequential(nn.Linear(12, 16), nn.GELU(), nn.Linear(16, 4))
        self.scale_logits = nn.Parameter(torch.tensor([0., .1, .2, .3]))
        self.gamma = .72
        self.synthesis_norm = False
        self.synth = nn.Conv1d(4, 4, 3, padding=1, groups=4, bias=False)
        with torch.no_grad():
            self.synth.weight[:, 0] = torch.tensor([[.05,.90,.05],[-.1,1.2,-.1],
                                                    [.1,.8,.1],[.2,.6,.2]])
            for layer in (self.mlp[0], self.mlp[2]):
                layer.bias.zero_()
                layer.weight.zero_()
            for j in range(4):
                self.mlp[0].weight[j,j::4] = torch.tensor([.7,.32,-.18])
                self.mlp[0].weight[j+4,j::4] = torch.tensor([-.7,-.32,.18])
                self.mlp[2].weight[j,j] = 1
                self.mlp[2].weight[j,j+4] = -1

    def _block_stats(self, bands):''')
src=(root/'wavelet_modules.py').read_text().splitlines()
def emit(start,end):
    print('\n'.join(src[start-1:end]))
emit(662,689)
print('\n    def _alpha(self, bands):')
emit(701,703)
emit(718,718)
emit(760,762)
emit(770,782)
print('''    def forward(self, x):
        # Full-rate details, finest first, then the approximation.
        stages = pywt.swt(x.numpy(), 'sym4', level=3, axis=-1, norm=True)
        bands = torch.from_numpy(np.stack([s[1] for s in stages[::-1]] +
                                          [stages[0][0]], axis=1))
        proc = self._synthesise(bands)
        alpha = self._alpha(bands)''')
emit(823,824)
print('''
    def tokens(self, x):
        return normalize_patches(patchify(self(x), self.patch_len))

    def restore(self, x, missing):
        features = self.tokens(torch.from_numpy(x)).numpy()
        return self.decode(x, missing, features)

    # BEGIN SUBMISSION
    def decode(self, x, missing, features):
        return x.copy(), (~missing).astype(np.float32), np.zeros(x.shape[:2])''')
