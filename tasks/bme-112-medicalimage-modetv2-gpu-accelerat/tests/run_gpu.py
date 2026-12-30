import sys, resource, json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,'/workspace')
import pyramid, operators

root = Path(sys.argv[1])
kernel = operators._kernel
calls = 0
def launch(*args):
    global calls
    rc = kernel(*args)
    calls += 1
    return rc
operators._kernel = launch
assert all(issubclass(cls,torch.nn.Module) for cls in (pyramid.ProjectionLayer,pyramid.RegHead))
for i,s in enumerate(json.loads((root/'pitch').read_text())):
    torch.manual_seed(0)
    pair = torch.from_numpy(np.load(root/f'x{i}.npy',allow_pickle=False)).cuda()
    prev = calls
    u = pyramid.register(pair,tuple(s),audit=True)
    torch.cuda.synchronize()
    if calls-prev<13:
        raise ValueError('missing native calls')
    np.save(root/f'u{i}.npy',u.cpu().numpy(),allow_pickle=False)
(root/'usage').write_text(json.dumps([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                                     torch.cuda.max_memory_reserved(),calls]))
