"""Run only the installed objective and the submitted extension on each image pair."""
import sys
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

work = Path('/workspace')
source = (work/'registration.py').read_bytes()
prefix = source.split(b'    # Editable extension\n')[0]
if (hashlib.sha256(prefix).hexdigest() != 'e73ac7f056eb3ca8f325f6e13087ac35533806d6eea1ff1db1b948dfb2aa7188'
    or hashlib.sha256((work/'sensor.py').read_bytes()).hexdigest() != 'e7299f16c0382823e67efb0a206c701baa3d9905757ab03e44dd75b5f3454b08'):
    raise ValueError('fixed source changed')
sys.path.insert(0,str(work))
from registration import LiteLNCCLoss
from sensor import lattice, observe, pyramid

torch.manual_seed(0)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.allow_tf32 = False
torch.backends.cuda.matmul.allow_tf32 = False
scales, counts = [4,2,1], [24,28,36]


def valid(x, shape):
    if type(x) is not torch.Tensor or x.shape != shape or x.device != torch.device('cuda:0') or x.dtype != torch.float32:
        raise ValueError('invalid displacement format')
    edge = torch.stack([x.select(i,k).abs().amax() for i in range(3) for k in (0,-1)]).amax()
    if not (x.isfinite().all() & (edge <= 1e-5)):
        raise ValueError('nonfinite or unclamped displacement')
    return x.detach().contiguous().clone()


@torch.no_grad()
def run(pair, spacing):
    engine = LiteLNCCLoss(kernel_size=[3,5,5], smooth_dr=.0006)
    engine.set_scales(scales[:])
    engine.set_iterations(counts[:])
    u = None
    for scale, count in zip(scales,counts):
        engine.set_current_scale_and_iterations(scale,count)
        data = pyramid(pair,scale)
        shape = (*data.shape[2:],3)
        if u is None:
            u = pair.new_zeros(shape)
        else:
            u = 2*F.interpolate(u.movedim(-1,0)[None],shape[:3],mode='trilinear',
                                align_corners=True)[0].movedim(0,-1)
        base = lattice(u)
        for index in range(count):
            g = observe(engine,data,u,base)
            if not g.is_cuda or not g.isfinite().all():
                raise ValueError('invalid force')
            next_u = valid(engine.advance(u.clone(), g, tuple(spacing*scale), scale, index, count),shape)
            if (next_u-u).norm(dim=-1).amax() > .65001:
                raise ValueError('update exceeds limit')
            u = next_u
    v = valid(engine.inverse(u.clone(),tuple(spacing)),shape)
    return torch.stack((u,v)).cpu().numpy()


if __name__ == '__main__':
    assert torch.cuda.is_available()
    for f in sorted(Path(sys.argv[1]).glob('in*.npz')):
        with np.load(f) as x:
            result = run(torch.from_numpy(x['pair']).cuda(), x['spacing'])
        np.save(f.with_suffix('.npy'),result)
    print('CUDA',torch.cuda.get_device_name(), 'peak reserved',torch.cuda.max_memory_reserved(),flush=True)
