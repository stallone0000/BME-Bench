"""Run in the dev image after solving."""
import torch
import numpy as np
import engine
from datasets import Calibration
from phantom import generate
from grade import metrics
from worker import compute

torch.set_num_threads(2)
scan,hid = generate(12682051,7)
field,tissue,true,raw,ind = hid
n,l,j,_ = scan['offsets'].shape
c = len(scan['reference'])
taps = np.clip(np.arange(n)[:,None]+np.arange(j)-2,0,n-1)
np.testing.assert_array_equal(ind.numpy(),np.broadcast_to(taps[:,None],ind.shape))
target = scan['targets']
k = scan['offsets'][:,:,2] + target
np.testing.assert_array_equal(k.round(),target)
np.testing.assert_allclose(k[taps].transpose(0,2,1,3)-target[:,:,None],scan['offsets'],atol=1e-6)
# Cross check the geometry sign with direct voxel responses to an off-center point.
p = 9*n+13
for i in (0,3,17,n-1):
    a,b = Calibration(scan).pairs(6,i,[p],field)
    pos=scan['xy'].reshape(-1,2)[p]
    coil=scan['moving'][6].reshape(c,-1)[:,p]
    phase=scan['te']*field[6].ravel()[p]
    acq = coil*np.exp(2j*np.pi*(phase-k[taps[i],6]@pos))[:,None]
    np.testing.assert_allclose(acq*np.exp(2j*np.pi*target[i,6].dot(pos)),a[0],atol=2e-6)
# Directly compare the gather and complex operator to explicit forward multiplication.
pred, bank=compute(scan)
z = engine.grid_data(engine.KernelBank(),torch.tensor(raw),ind,torch.tensor(bank).flatten(2),batch_size=3)
expected = np.einsum('rlojc,crjl->orl',bank,raw[:,taps])
np.testing.assert_allclose(z.numpy(),expected,atol=1e-12)
# Explicit DFT and normal equations for a tiny full grid with one duplicate.
s=6
coords = np.stack(np.meshgrid(np.arange(s)-3,np.arange(s)-3),-1)
freq = coords.copy()
freq[0,0]=freq[0,1]
freq[2,3,0]+=s
plane=np.exp(-2j*np.pi*(freq.reshape(-1,2)@coords.reshape(-1,2).T)/s)/s
maps=scan['reference'][:,::5,::5][:,:s,:s]
A=(plane[None]*maps.reshape(c,1,-1)).reshape(-1,s*s)
y=raw[:,:s,:s]
rhs = A.conj().T@y.flatten()
H = A.conj().T@A+.025*np.eye(s*s)
x = engine.reconstruct(torch.tensor(y),torch.tensor(freq),torch.tensor(maps))
np.testing.assert_allclose(H@x.numpy().ravel(),rhs,atol=2e-8)
# Exact cancellation of duplicate coefficients, and coherent overgain.
bank.fill(0)
bank[0,:,:,0]=2*np.eye(c)
bank[0,:,:,1]=-2*np.eye(c)
def grade():
    return metrics(scan,hid,pred.tobytes()+bank.tobytes())
assert grade()[-1]==0
bank[0,:,:,2]=3*np.eye(c)
bank[0,:,:,1]=2*np.eye(c)
try: grade()
except ValueError as e: assert str(e)=='unstable kernel'
else: raise AssertionError
print('PASS geometry, voxel phase, complex bank application, DFT normal equations, duplicate gain cancellation and overload')
