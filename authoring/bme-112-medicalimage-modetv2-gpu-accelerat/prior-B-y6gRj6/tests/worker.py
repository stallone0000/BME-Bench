import sys, resource, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

root = Path(sys.argv[1])
sys.path.insert(0, '/workspace')
import operators
import pyramid

for cls in (pyramid.ProjectionLayer,pyramid.RegHead):
    if not issubclass(cls,nn.Module):
        raise TypeError('expected a module')

launch = operators._kernel
calls = 0
def counted(*args):
    global calls
    result = launch(*args)
    calls += 1
    return result

operators._kernel = counted
for i, spacing in enumerate(json.loads((root/'pitch').read_text())):
    calls = 0
    torch.manual_seed(0)
    pair = torch.from_numpy(np.load(root/f'i{i}.npy',allow_pickle=False)).cuda(0)
    field = pyramid.register(pair,tuple(spacing),audit=True)
    pyramid.check(field,(2,3,*pair.shape[2:]))
    torch.cuda.synchronize()
    if calls < 13:
        raise RuntimeError('missing native calls')
    field.cpu().numpy().tofile(root/f'o{i}')
    del field, pair
gpu = torch.cuda.max_memory_reserved(0)
rss = 1024*resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
(root/'memory').write_text(json.dumps([gpu,rss]))
