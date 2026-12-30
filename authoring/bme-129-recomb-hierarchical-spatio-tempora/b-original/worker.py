import sys
import random
from pathlib import Path
import torch
import numpy as np

sys.path.insert(0, '/workspace')
from models import Encoder
from patch_embed import windows

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
random.seed(0)
torch.manual_seed(0)
np.random.seed(0)
root = Path(sys.argv[1])
for src in sorted(root.glob('*.npz')):
    with np.load(src,allow_pickle=False) as archive:
        r = {k: torch.from_numpy(x) if x.ndim else x.item() for k,x in archive.items()}
    p = len(r['mean'])
    w = r['width']
    k = p-w+1
    model = Encoder().eval()
    b, alpha = model.reconstruct(r)
    def window(d):
        return windows(b.clone(),r['mean'].clone(),r['sd'].clone(),d)
    with src.with_suffix('.out').open('wb') as out:
        for tensor, shape in [(b,(p,16,16)), (alpha,(k,)), (window(2),(p-1,16,16)),
                              (window(w),(k,16,16))]:
            if not isinstance(tensor,torch.Tensor) or tensor.dtype != torch.float64 or tuple(tensor.shape)!=shape:
                raise ValueError(f'expected float64 tensor with shape {shape}')
            tensor.detach().cpu().contiguous().numpy().tofile(out)
