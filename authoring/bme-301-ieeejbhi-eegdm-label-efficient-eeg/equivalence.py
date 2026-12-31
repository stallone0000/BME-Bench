"""Compare release against the read-only checkout with identical parameters."""
import sys, types
import numpy as np
import torch
from encoder import Encoder
sys.path.insert(0,'/')
# Only the optional rank-zero logging decorator needs Lightning.
utils=types.ModuleType("lightning.pytorch.utilities")
utils.rank_zero_only=lambda f:f
sys.modules[utils.__name__]=utils
from upstream.model.diffusion_model import Wavenet
from upstream.model.classifier import LatentActivityExtractor, LatentActivityReducer
# Exclude the unrelated training callbacks.
from pathlib import Path
exec("\n".join(Path("/upstream/src/util.py").read_text().splitlines()[:34]))

torch.manual_seed(84)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
encoder=Encoder()
ref=Wavenet(d_model=8,d_state=16,n_layer=3,d_cond=24,
            d_cond_embed=16,n_class=8,kernel_init="diag-lin").eval()
ref.load_state_dict(encoder.extract.model.state_dict(),strict=True)
extract=LatentActivityExtractor(ref,query=['gate','gate'],diffusion_t=1)
pool=LatentActivityReducer(query=['gate','gate'],reduce=['mean','std'],window_size=4,window_step=4)
x=np.random.default_rng(334).normal(size=(2,8,1000)).astype('f')*88
v=torch.from_numpy(div_100_staged_mu_law(x))
z=pool(extract((v,)))[:,:,0].numpy()
other=encoder(x)
print('parameters',sum(p.numel() for p in ref.parameters()))
print('token shape',z.shape,'maximum absolute error',abs(z-other).max())
assert np.array_equal(z,other)
steps=torch.arange(16).reshape(-1,1)
ch=torch.arange(8).repeat(2).reshape(-1,1)
inp=(v.reshape(16,1,-1),steps,ch)
velocity=ref(*inp)
delta=velocity-encoder.extract.model(*inp)
print('velocity shape',tuple(velocity.shape),'max error',delta.abs().max().item())
assert delta.abs().max()==0 and velocity.std()>0
