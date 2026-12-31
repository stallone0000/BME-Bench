"""Run in the dev image after solving."""
import torch
import numpy as np
import engine
from datasets import Calibration
from workloads import simulate_scan,REGIME_SPECS
from verify_suite import compute_noise_gain
from worker import compute

torch.set_num_threads(2)
scan,hid = simulate_scan(12682051,engine,**REGIME_SPECS[-1][-1])
field,tissue,true,raw,ind = [hid[k] for k in ['F','X','T','Y','src_inds']]
cov = scan["cov"]
assert np.linalg.eigvalsh(cov).min()>0
np.testing.assert_allclose(cov.diagonal(),1)
assert np.max(abs(np.log(hid["gain"]).sum(1)))<1e-10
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
gain = compute_noise_gain(bank,cov)
for i in (0,1,9,30,31):
    for shot in range(l):
        full = np.zeros((c,n,c),complex)
        for j,h in enumerate(taps[i]):
            full[:,h] += bank[i,shot,:,j]
        np.testing.assert_allclose(gain[i,shot],np.einsum("ohc,cd,ohd",full,cov,full.conj()).real/c)
# Whole object check against the exported trajectory + inferred exact law.
maps = scan["moving"]*hid["gain"][:,:,None,None]
source = (maps*tissue*np.exp(2j*np.pi*scan["te"]*field[:,None])).reshape(l,c,-1)
plane = np.exp(-2j*np.pi*(k.transpose(1,0,2)@scan["xy"].reshape(-1,2).T))/n
resid = (raw.transpose(2,0,1) - source@plane.transpose(0,2,1))/scan["sigma"]
white = np.linalg.inv(np.linalg.cholesky(cov))@resid
assert .94 < np.mean(abs(white)**2) < 1.06
ref = scan['reference']*tissue
grid = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(ref,axes=(-2,-1)),norm="ortho"),axes=(-2,-1))
ix,iy = ((target.astype(int)+n//2)%n).transpose(2,0,1)
np.testing.assert_allclose(grid[:,iy,ix],true,atol=1e-12)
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
assert compute_noise_gain(bank,cov).max()==0
bank[0,:,:,2]=3*np.eye(c)
bank[0,:,:,1]=2*np.eye(c)
np.testing.assert_allclose(compute_noise_gain(bank,cov).max(),49)
print('PASS geometry, voxel phases, full complex acquire and target, bank, CG, correlated noise, cancellation and overload')
