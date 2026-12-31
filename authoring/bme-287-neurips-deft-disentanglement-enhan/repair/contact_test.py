"""Deterministic regression for dropped and bridged contacts."""
import sys
sys.path[:0]=['/workspace','/frozen']
import numpy as np
from estimator import contact_mask,code
from generator import PILOT_WAVEFORM as P
rng=np.random.default_rng(602710)
noise=2.**2/200
def check(label,rows):
    x=rows.astype(np.float32)
    spec=np.fft.rfft(x,axis=-1)*(np.sqrt(2)/200)
    z=spec[...,[31,37,43,49]]
    pilot=np.stack((z.real,-z.imag),axis=-1).reshape(*x.shape[:-1],8)
    power=np.mean(abs(spec[...,54:98])**2,-1)/2
    old=(power>.1*noise)&(power<3*noise)
    good=contact_mask(x,pilot,power,noise)
    print(label,good.size,'power-only accepted',old.sum(),'new accepted',good.sum())
    return good.mean()
steps=(np.arange(200)>=np.arange(1,200)[:,None,None])
offset=rng.uniform(-60,60,(199,16,1))
for h in [0,25,-25,50,-50,75,-75,110,-110]:
    assert check('step '+str(h),offset+h*steps)==0
assert check('broadband',rng.normal(0,16,(199,16,200)))==0
# A noise-only row can have nominal power but lacks coherent telemetry.
e=rng.normal(0,2,(1024,16,200))
assert check('noise without pilot',e)<.04
assert check('healthy',P+e)>.999
partner=np.arange(16)^1
assert np.allclose((code[partner]*code).sum(-1),0)
g=np.exp(-1)
# Use six disjoint pairs and keep the four unpaired electrodes.
mixed=P.copy()
mixed[:12]=.64*P[:12]+.36*P[partner[:12]]
assert check('minimum gain with six maximal bridges',g*mixed+e)>.96
