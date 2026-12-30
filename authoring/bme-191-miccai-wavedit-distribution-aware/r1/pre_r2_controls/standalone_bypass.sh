#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py standalone.py
cat >> standalone.py <<'PY'


def sample(field, z, atlas, sigma, budget):
    low = atlas
    for axis in (2,3,4):
        a, b = low.unflatten(axis,(-1,2)).unbind(axis+1)
        low = torch.stack([a+b,a-b],2).flatten(1,2)/math.sqrt(2)
    def query(t, x, h):
        v,s = field(t,x,h)
        logs = s[:,:,None,None,None]
        return v,s,.5*((v-low).square()*(-logs).exp()+logs)
    query.acquired = field.acquired
    query.observed = field.observed
    m,x,h = integrate_ode(query,z,low,sigma,budget)
    for axis in (4,3,2):
        lo,hi = x[:,::2],x[:,1::2]
        x = torch.stack((lo+hi,lo-hi),axis+1).flatten(axis,axis+1)/math.sqrt(2.)
    return m,x,h
PY
python3 -m py_compile standalone.py
