"""Independent checks on the phantom, signal paths and score definitions."""
import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
import phantom_b as ph
import verify_b as v
from frozen_model import GaussianBranchDisentangler
import torch
rng=np.random.default_rng(655313)
for spec in ph.COHORT_SPECS:
    L,sw=ph.contacts(rng,spec,64)
    assert np.allclose(L,L.swapaxes(-1,-2))
    assert np.allclose(L.sum(axis=-1),1)
    assert np.min(np.linalg.eigvalsh(L))>=.28-1e-8
    assert (np.count_nonzero(L,axis=-1)<=2).all()
    assert np.all(np.sum(np.any(np.diff(L,axis=1),axis=(-1,-2)),axis=1)<=1)
    x=np.arange(16)
    i,j=np.nonzero(np.triu(L.max(axis=(0,1)),1))
    assert (abs(i//4-j//4)+abs(i%4-j%4)==1).all()
    assert np.allclose(np.diag(ph.PILOT@ph.PILOT.T/200),2.25**2)
    assert np.allclose((ph.PILOT@ph.PILOT.T)[i,j],0)
    C,S=ph._generate_latents(rng,32,spec)
    z=S[:,None,:]+np.exp(.5*S[:,None,:])*C
    amp=ph.REF_RMS*np.exp(z)
    for k,basis in enumerate((ph.BASIS_LOW,ph.BASIS_HIGH)):
        band=amp[:,:,3*k:3*k+3]
        wave=(ph._sample_unit_band_coeffs(rng,band.shape)*band[...,None])@basis
        assert np.allclose(np.mean(wave**2,-1)**.5,band)
    args=[rng.normal(0,.1,size=shape).astype(np.float32) for shape in ((32,1,16,6),(32,6),(32,16,6))]
    y,s=GaussianBranchDisentangler(6,num_transition_components=2,remove_gate_init=6).eval().decode(*map(torch.from_numpy,args))
    y,s=y.numpy().astype(float),s.numpy().astype(float)
    c,b=C.astype(float),S.astype(float)
    dy=y-c
    dz=(s-b)[:,None]+np.exp(.5*s[:,None])*y-np.exp(.5*b[:,None])*c
    active=dy[:,3:-2]
    pairs=active.reshape(32,11,2,3)
    expected=[dy[c<-.35],s-b,np.diff(dy,axis=1),pairs[...,0]-pairs[...,2],dz,active[abs(c[:,3:-2])<.05]]
    ok,msg,m=v._decode_and_score(*args,C,S)
    assert ok,msg
    for key,d in zip(v.METRIC_KEYS,expected):
        assert abs(np.linalg.norm(d.ravel())/np.sqrt(d.size)-m[key])<1.e-12
print("Checked 12 strata/session combinations for contact geometry, pilot separation, RMS and six independent residual calculations.")
