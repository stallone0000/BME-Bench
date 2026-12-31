"""Cross-check public operators and the extra private rejection path."""
import sys
sys.path.insert(0, "/workspace")
sys.path.append("/tests")
import numpy as np
from alignment import read, covariance
from verifier import pristine_read_and_validate as fixed_read, pristine_covariance as fixed_covariance

g=np.random.default_rng(83)
n=5
images=g.random((n,64,64),dtype=np.float32)*.2
queries=g.normal(size=(n,4,8))
keys=g.normal(scale=.25,size=(n,4096,8))
mass=g.uniform(1,10,size=(n,4))
words=np.broadcast_to(np.eye(4,8),(n,4,8)).copy()
visual=np.zeros((n,5,8))
visual[:,:4,:4]=2*np.eye(4)
visual[:,4,:4]=g.normal(2,.3,size=(n,4))
args=(images,queries,keys,mass,words,visual)
m,f,p,load=fixed_read(*args)
z=read(*args)[2]
for a,b in zip((m,f,p),(*read(*args)[:2],z[...,5])):
    np.testing.assert_array_equal(a,b)
np.testing.assert_array_equal(fixed_covariance(images),covariance(images))
np.testing.assert_allclose(m.sum(-1),z[...,5],atol=1e-5)
assert (f.sum((1,2)) <= mass.sum(1)+1e-4).all()
perm=[3,1,0,2]
for a,b in zip((m,f,p),fixed_read(*args[:4],words[:,perm].copy(),visual)):
    np.testing.assert_allclose(a[:,perm],b,atol=1e-5)
print('Public and private readers agree, support and field mass verified, sentence permutation verified.')
words[:]=words[:,:1]
visual[:,4]=0
try:
    fixed_read(*args)
except ValueError as e:
    assert 'capacity' in str(e)
    print('Repeated unit allocations rejected:',e)
else:
    raise AssertionError('capacity not enforced')
