import numpy as np
import torch
from pipeline import ForceExtractor, monitor, check, tokens

n = 36
t = np.arange(n*500)/500
x = (.92*np.cos(1.4*t)+.45*np.exp(-((t%1-.32)/.023)**2)).astype('f')
with torch.inference_mode():
    m = monitor()
    a = ForceExtractor()(x,np.zeros_like(x),np.ones(n*4,'f'))
    check(a,(2,50,400),n)
    b = m.transfer(*[v.astype('f') for v in a[:2]])
    check(b,(4,4),n)
    features = tokens(dict(zip(('heartbeat','breath','breath_bandpass','heartbeat_bandpass','snore_bandpass'),b+a)),n)
    p = m(**{k:v[None] for k,v in features.items()})
    assert p.shape==(1,n) and torch.isfinite(p).all()
print("Shapes and model interface OK")
