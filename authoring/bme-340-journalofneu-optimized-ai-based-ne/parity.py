"""Numerical parity with the three source operators using the full-width code path."""
from pathlib import Path
import sys
sys.path.append('/workspace')
import numpy as np
import torch
from torch import nn
from readout import GRUModel as copied
from prepare_nsddata import average
from regression_nn import standardize

src=Path('/up/scripts/02_vdvae_regression_nn.py').read_text()
exec(src[src.index("class GRUModel"):src.index("##### TRAIN MODEL WITH VALIDATION")])
torch.manual_seed(72)
a=GRUModel(96,96,16).eval()
b=copied(96,96,16).eval()
b.load_state_dict(a.state_dict())
rng=np.random.default_rng(481)
x=torch.from_numpy(rng.normal(size=(80,96)).astype('float32'))
with torch.no_grad():
    assert torch.equal(a(x),b(x))
print("forward exact",list(x.shape))
train_betas=rng.normal(size=(320,96))
test_betas=rng.normal(size=(40,96))
ref=standardize(train_betas,test_betas)
exec(src[src.index('epsilon = 1e-10'):src.index('print("    Mean and standard deviation of training betas:')])
assert np.array_equal(train_betas,ref[0]) and np.array_equal(test_betas,ref[1])
print("standardization exact")
fmri=rng.normal(size=(960,96))
ids=rng.permutation(np.tile(np.arange(320),3))
test_im_idx=np.unique(ids)
sig_test={i:np.flatnonzero(ids==i) for i in test_im_idx}
fmri_array=np.zeros((320,96))
src=Path('/up/data/prepare_nsddata.py').read_text()
for i,idx in enumerate(test_im_idx):
    exec(next(line.strip() for line in src.splitlines() if 'fmri_array[i] = fmri[sorted(sig_test' in line))
assert np.array_equal(fmri_array,average(fmri,ids))
print("repeat averaging exact")
