"""Private contract arithmetic checks, using no solution code."""
import math
import sys
sys.path.insert(0, '/tests')
import grader_worker as g
import torch
import numpy as np
from operators import fft2c_mri, ifft2c_mri
from cine_generator import generate_batch, REGIME_PAIRS
from encoder import tokenize

torch.set_num_threads(2)
B,S,T,H,W = 2,2,8,32,32
c = torch.zeros(B,S,T,H,W,dtype=torch.bool)
e = torch.zeros_like(c)
c[...,13:19,13:19] = True
e[...,11:21,11:21] = True
assert g.check_batch_topology(c.numpy(), e.numpy())[0]
for kind in ('hole','disconnected','touch','thin','empty'):
    cp,ep=c.clone(),e.clone()
    if kind == 'hole':
        cp[...,16,16]=False
    if kind == 'disconnected':
        ep[...,4,4]=True
    if kind == 'touch':
        ep[...,0:12,16]=True
    if kind == 'thin':
        ep[...,11:13,15]=False
    if kind == 'empty':
        cp.zero_()
    ok,details=g.check_batch_topology(cp.numpy(),ep.numpy())
    assert not ok
    if kind == 'hole':
        assert details['holes']==B*S*T
print('PASS valid masks and five topology counterexamples')
mag=.57*c.float()+.43*e.float()
clean=fft2c_mri(mag.to(torch.complex64))
miss=torch.ones_like(c)
miss[...,15:18]=False
def score(p=c,k=clean):
    return g.compute_batch_metrics(p.float(),e.float(),k,c,e,clean,miss,mag)
def close(x,y):
    assert abs(x-y)<2e-6,(x,y)
for name,val in score().items():
    close(val,math.log(B) if name=='motion_loss_nats' else 0.)
for phi in (-.71,.42,3.5):
    k=fft2c_mri(mag*torch.exp(1j*phi*c.float()))
    close(score(k=k)['phase_mae_rad'],abs(math.remainder(phi,2*math.pi)))
no_signal=score(k=clean*0)
close(no_signal['phase_mae_rad'],math.pi)
close(no_signal['k_rel_err'],1.)
p=c.clone()
p[0,0,0,13,13]=False
r=score(p)
close(r['dvol_mae_ml'],2*.09/(B*T))
close(r['cavity_dice_err'],1/(71*B*S*T))
close(r['myo_dice_err'],1/(129*B*S*T))
print('PASS six metrics including phase wrapping, zero echo and cyclic endpoints')
for _,i,j in REGIME_PAIRS:
    for r in (i,j):
        batch=generate_batch(r,0,74219264)
        measured=batch['k_obs']
        missing=batch['missing_mask']
        assert measured[missing].abs().max()==0
        assert not missing[...,15:18].any()
        assert g.check_batch_topology(batch['c_ref'].numpy(),batch['e_ref'].numpy())[0]
        tokens,ids,shape=tokenize(measured,missing)
        lines=torch.complex(*tokens.chunk(2,-1))
        actual=measured.transpose(-1,-2).reshape(40,-1,H)
        assert torch.equal(lines,actual.gather(1,ids[...,None].expand_as(lines)))
        assert (ids.diff(dim=1)>0).all()
        assert torch.allclose(fft2c_mri(ifft2c_mri(measured)),measured,atol=2e-6)
print('PASS twelve profiles, reference topology, DC band, mask, token values and index order, DFT roundtrip')
