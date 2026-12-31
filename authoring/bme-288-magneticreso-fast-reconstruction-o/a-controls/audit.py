"""Direct physical cross-checks, run from the isolated image after solve.sh."""
from threadpoolctl import threadpool_limits
import torch
import numpy as np
import engine
from datasets import Calibration
from workloads import generate_scan,build_suite_manifest,generate_probe_scan
from verify_suite import _compute_local_noise_v
from worker import compute

torch.set_num_threads(1)
threadpool_limits(limits=1)
manifest=build_suite_manifest()
seen=set()
for regime,idx,seed in manifest:
    scan,hid=generate_scan(regime,seed)
    field,tissue,true,raw,ind=[hid[k] for k in ['F','X','T','Y','src_inds']]
    cov=scan["cov"]
    assert np.linalg.eigvalsh(cov).min()>0
    np.testing.assert_allclose(cov.diagonal(),1)
    logs=np.log(hid['G'])
    assert abs(logs.sum(1)).max()<1e-10 and abs(logs.real).max()<=.4 and abs(logs.imag).max()<=.87
    assert abs(field).max()<=65
    assert abs(scan['beta']).max()<=.75
    assert np.all((.016<=scan['delay'])&(scan['delay']<=.021))
    assert np.all((.00015<=scan['dwell'])&(scan['dwell']<=.00026))
    assert .012<=scan['te']<=.033
    assert abs(scan['times']*1000-[2,6,12.5,25.2,38]).max()<=.36
    for maps in ('moving','reference'):
        np.testing.assert_allclose((abs(scan[maps])**2).sum(-3),1)
    n,l,j,_=scan['offsets'].shape
    c=len(scan['reference'])
    taps=np.clip(np.arange(n)[:,None]+np.arange(j)-2,0,n-1)
    np.testing.assert_array_equal(ind.numpy(),np.broadcast_to(taps[:,None],ind.shape))
    target=scan['targets']
    k=scan['offsets'][:,:,2]+target
    np.testing.assert_array_equal(k.round(),target)
    np.testing.assert_allclose(k[taps].transpose(0,2,1,3)-target[:,:,None],scan['offsets'],atol=1e-6)
    patterns=np.sum((scan['nav']!=0)*(1<<np.arange(5))[None,:,None,None],axis=1)
    assert set(np.unique(patterns))<={0,9,18,31}
    assert np.all(2*(patterns==31).sum((1,2))<(patterns>0).sum((1,2)))
    assert set(np.unique((scan['pilot']!=0).sum(1)))<={0,c}
    if regime in seen:continue
    seen.add(regime)
    p=9*n+13
    for i in (0,3,17,n-1):
        a,b=Calibration(scan).pairs(6,i,[p],field)
        pos=scan['xy'].reshape(-1,2)[p]
        coil=scan['moving'][6].reshape(c,-1)[:,p]
        phase=(scan['te']+scan['dwell'][6]*(taps[i]-16))*field[6].ravel()[p]
        acq=coil*np.exp(2j*np.pi*(phase-k[taps[i],6]@pos))[:,None]
        np.testing.assert_allclose(acq*np.exp(2j*np.pi*target[i,6].dot(pos)),a[0],atol=2e-6)
    pred,bank=compute(scan)
    z=engine.grid_data(engine.KernelBank(),torch.tensor(raw),ind,torch.tensor(bank).flatten(2),batch_size=3)
    expected=np.einsum('rlojc,crjl->orl',bank,raw[:,taps])
    np.testing.assert_allclose(z.numpy(),expected,atol=1e-12)
    beta=scan['beta']
    gain=_compute_local_noise_v(bank,cov,beta)
    # Independent triangular AR innovation filter followed by channel coloring.
    for shot in range(l):
        H=np.eye(n,dtype=complex)*np.sqrt(1-abs(beta[shot])**2)
        H[0,0]=1
        for ix in range(1,n):H[ix]+=beta[shot]*H[ix-1]
        for i in (0,1,9,30,31):
            rows=bank[i,shot].reshape(c,-1)
            A=np.kron(H[taps[i]],np.linalg.cholesky(cov))
            np.testing.assert_allclose(gain[i,shot],np.linalg.norm(rows@A)**2/c,atol=1e-12)
        sec=scan['te']+(np.arange(n)-n//2)*scan['dwell'][shot]
        phase=sec[:,None]*field[shot].ravel()-k[:,shot]@scan['xy'].reshape(-1,2).T
        maps=scan['moving'][shot]*hid['G'][shot,:,None,None]
        signal=(maps*tissue).reshape(c,-1)@np.exp(2j*np.pi*phase.T)/n
        np.testing.assert_allclose(signal+hid['noise'][:,:,shot],raw[:,:,shot],atol=5e-6)
    ref=scan['reference']*tissue
    grid=np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(ref,axes=(-2,-1)),norm="ortho"),axes=(-2,-1))
    ix,iy=((target.astype(int)+n//2)%n).transpose(2,0,1)
    np.testing.assert_allclose(grid[:,iy,ix],true,atol=1e-12)
    print(regime,'physical checks passed',flush=True)
assert len(seen)==6
print('Scans checked',len(manifest))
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
cancellation=_compute_local_noise_v(bank,cov,beta).max()
print("Residual variance after identical-tap cancellation",cancellation)
np.testing.assert_allclose(cancellation,0,atol=1e-13)
bank[0,:,:,2]=3*np.eye(c)
bank[0,:,:,1]=2*np.eye(c)
np.testing.assert_allclose(_compute_local_noise_v(bank,cov,beta).max(),49)
print('PASS geometry, voxel phases, full complex acquire and target, bank, CG, correlated noise, cancellation and overload')
