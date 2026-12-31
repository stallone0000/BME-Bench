"""Private numerical parity check against the two read-only source files."""
import torch
import torch.nn.functional as F
from pathlib import Path
from einops import rearrange,repeat
from transhead import Extract, Retrieve, Front

src = Path('/source')
def extract(file,start,end):
    return '\n'.join((src/file).read_text().splitlines()[start-1:end])
exec(extract('mamba1_arch/mamba_ssm/ops/selective_scan_interface.py',86,152))
for cls,start,end in [(Extract,290,333),(Retrieve,493,533)]:
    raw = extract('siamban/models/head/transhead.py',start,end)
    exec('class Original:\n'+raw)
    fixed = cls(.75,2.)
    orig = Original()
    orig.__dict__.update(fixed.__dict__)
    orig.selective_scan = selective_scan_ref
    torch.manual_seed(1718)
    x = torch.rand(5,2,4,4)
    args = (x,) if cls is Extract else (x,torch.rand(5,8,2))
    expected = orig.forward_core(*args)
    actual = fixed.forward_core(*args)
    delta = max((a-b).abs().max().item() for a,b in zip(expected,actual))
    print(cls.__name__,delta)
    assert delta < 1e-6

import numpy as np
a = Front()
b = Front()
zero = np.zeros((1,24,112),dtype='uint8')
a.forward(zero)
b.forward(zero)
a.forward(zero+220)
b.forward(zero)
u,v=a.forward(zero)
x,y=b.forward(zero)
assert np.array_equal(u,x) and np.max(abs(v-y))>.001
print('history response',np.max(abs(v-y)))
for _ in range(7):
    u,v=a.forward(zero)
    x,y=b.forward(zero)
assert np.array_equal(v,y)
print('eviction OK')
