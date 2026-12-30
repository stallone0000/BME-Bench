#!/bin/bash
set -eu
cp /controls/strong_competent_baseline.py /workspace/standalone.py
cat >> /workspace/standalone.py <<'PY'


def synthesize(field, z0, mu, sigma):
    def evaluate(t, x):
        v, logs = field(t,x)
        s = logs.reshape(1,8,1,1,1)
        return v,logs,0.5*((v-mu).square()*(-s).exp()+s)
    mid,x,cost = integrate_ode(evaluate, z0, mu, sigma, 32)
    # Direct inverse with successive two-tap filter banks.
    for axis in (4,3,2):
        lo,hi = x[:,::2],x[:,1::2]
        x = torch.stack((lo+hi,lo-hi),axis+1).flatten(axis,axis+1)/math.sqrt(2.)
    return mid,x,cost
PY
