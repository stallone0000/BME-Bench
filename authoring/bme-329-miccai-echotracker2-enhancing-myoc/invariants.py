import numpy as np
import torch
from operators import sample, correlate
from score import metrics, bounds, safe

# Known half-pixel x translation at a tolerance boundary
ref = np.zeros((3,31,2))
ref[:,:,0] = np.arange(31)*2+17
ref[:,:,1] = 44
p = ref.copy()
p[1:, :, 0] += .5
np.testing.assert_allclose(metrics(p,ref,0), [1,1/3,.5/np.sqrt(2),0,0,0], atol=1e-12)
assert safe(bounds(p,0))
p[2,10]=p[2,9]
assert not safe(bounds(p,0))
# Shortening followed by hold. Signed extrema occur twice.
p=ref.copy()
p[1:,:,0]*=.90
np.testing.assert_allclose(metrics(p,ref,0)[3:],[10*np.sqrt(2/3),2.5*np.sqrt(2/3)+7.5,20/np.sqrt(2)],rtol=1e-10)
# XY orientation, nearest sample centre, zero pad and moving reference.
grid = torch.zeros(1,2,16,16,2)
grid[0,0,7,8,0]=1
grid[0,1,6,10,0]=1
centres = torch.tensor([[[[8.,7.],[8.,7.]]]])
patch = sample(grid,centres,(16,16))
pair = correlate(patch,np.array([0,0]))
assert pair[1,0,3,6,4,4]==1 and pair[1,0].sum()==1
assert not sample(grid,centres*0,(16,16)).any()
print('Synthetic metric and correspondence checks passed')
