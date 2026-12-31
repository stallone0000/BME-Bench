"""Run in the image with the checkout mounted read-only at /src."""
import math, numpy as np, torch, torch as th, scipy.linalg
from torch import nn
from pathlib import Path
from EEG_forward_model import EEGforward, inverse_filter
from unet import QKVAttention

def read(file, lo, hi):
    lines=Path('/src',file).read_text().splitlines()
    return '\n'.join(lines[lo-1:hi])+'\n'

src='conditioning/EEG_forward_model.py'
class_text = 'class Original:\n'+read(src,168,204)+read(src,249,290)+read(src,438,459)+read(src,469,490)
exec(class_text)
exec(read('conditioning/utils.py',98,140))
assert read('networks/unet.py',395,424).strip() in Path('/workspace/unet.py').read_text()
rng=np.random.default_rng(276)
torch.manual_seed(276)
for h in (0,1):
    d = np.load('/tests/head%d.npz'%h)
    fields = d['fields'].astype(float)
    model=EEGforward(fields,d['xyz'],d['ijk'])
    old=Original()
    for name in ['Ngridvox','Ngridvox_xyz','pad_size','source_inds','forward_matrices']:
        setattr(old,name,getattr(model,name))
    old.TC=None
    old.padding=True
    old.order='C'
    old.forward_noise=False
    y=torch.randn(4,61,dtype=torch.double)
    x=old.pseudo_inv_specific(y,0,True)
    assert torch.equal(x,model.pseudo_inv_specific(y))
    assert torch.equal(old.volume_to_vector(x),model.volume_to_vector(x))
    assert torch.equal(old.forward_specific(x,0),model.forward_specific(x))
    # Compare the vectorized weight iteration against a loop with the same global stopping rule.
    ref=read('conditioning/utils.py',98,140).replace('            Wold = np.copy(W)','').replace('        ux, sx, vx = np.linalg.svd(kwinvkt)','        Wold = np.copy(W)')
    exec(ref)
    f=fields[0,:,:40]
    P=mkfilt_eloreta_v2(f)
    rel=np.linalg.norm(P-inverse_filter(f))/np.linalg.norm(P)
    print('head',h,'relative filter difference',rel,'masked lift, gather, forward exactly equal')
    assert rel<1e-8
