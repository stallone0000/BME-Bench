"""The inference process receives scans and pitches only."""
import hashlib
import subprocess
import json
from pathlib import Path
import resource
import sys
import numpy as np
import torch

root = Path('/workspace')
for path, digest in {
    'operators.py':'3dbf23bb7854c1f9675893ee91de5cab3ada708372e656d4e4b5a5975a147293',
    'pyramid.py':'0fcb52716f7124d5a272c82e1c4e32d462111aa5f1282abd1cc0c2ab675be32e',
    'local.cu':'6898b095418683d89c4cb3f268d7c27f51e97d7dea4ce9913eec44ee027afe2d',
}.items():
    if hashlib.sha256((root/path).read_bytes()).hexdigest()!=digest:
        raise ValueError('changed runtime '+path)

binary = Path(sys.argv[1])/"device.bin"
subprocess.run(["objcopy","-O","binary","-j",".nv_fatbin","/usr/local/lib/local.so",str(binary)],check=True)
if hashlib.sha256(binary.read_bytes()).hexdigest() != "05c80db2208a6d39ca7b4f62610a0f2002584e4f63207d313eeb65e889737937":
    raise ValueError("changed device kernel")

sys.path.append(str(root))
import operators
launch = operators._kernel
calls = 0

def audited(*args):
    global calls
    error = launch(*args)
    calls += 1
    return error

operators._kernel = audited
import pyramid
for cls in (pyramid.ProjectionLayer, pyramid.RegHead):
    if not issubclass(cls, torch.nn.Module):
        raise TypeError('expected nn.Module')
directory = Path(sys.argv[1])
for index, spacing in enumerate(json.loads((directory/'pitch').read_text())):
    pair = torch.from_numpy(np.load(directory/f'{index}.npy',allow_pickle=False)).cuda()
    torch.manual_seed(0)
    before = calls
    flow = pyramid.register(pair, tuple(spacing), audit=True)
    pyramid.check(flow,(2,3,*pair.shape[2:]))
    torch.cuda.synchronize()
    if calls-before < 13 or operators._kernel is not audited:
        raise ValueError('native matcher schedule')
    peak = torch.cuda.max_memory_reserved()
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    flow.detach().cpu().numpy().astype('<f4').tofile(directory/f'{index}.raw')
    (directory/f'{index}.stats').write_text(json.dumps([peak,rss,calls]))
    del flow, pair
