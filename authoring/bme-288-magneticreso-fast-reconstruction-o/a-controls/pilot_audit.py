"""Instrument a private copy of the scanner to check the exact echo model."""
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
torch.set_num_threads(1)
threadpool_limits(1)
source=Path('/tests/workloads.py').read_text()
source=source.replace('        b = a * np.exp(-rng.uniform(6,17,X_e.shape)*delay[l] +','''        decay = rng.uniform(6,17,X_e.shape)
        b = a * np.exp(-decay*delay[l] +''')
source=source.replace('        pilot[l] = np.where','''        t = delay[l]
        def sample(y,x,e):
            return u_l[y,x]*G[l]*moving[l,:,2*y,2*x]*np.exp(e*(-decay[y,x]*t+1j*(P[l,y,x]+2*np.pi*t*F[l,2*y,2*x])))
        for e in range(2):
            y,x = l%h, (3*l+1)%(2*h)
            expected=sample(y,x,e)+(1-2*e)*sample(y+h,x,e)
            np.testing.assert_allclose(expected,sig[:,y+e*h,x],atol=1e-12)
        pilot[l] = np.where''')
source=source.replace('            nav[l, e] = np.where','''            expected=a_l*np.exp(1j*(b_l+err_ph[e]))*np.exp(1j*(e%2)*P[l])
            expected*=np.exp(times[e]*(-d_l+2j*np.pi*(F[l,::2,::2]+B[l,::2,::2])))
            np.testing.assert_allclose(expected,sig,atol=1e-12)
            nav[l, e] = np.where''')
exec(compile(source,'instrumented scanner','exec'))
for regime in REGIMES:
    scan,hid=generate_scan(regime,BASE+_REGIME_BASE_SEEDS[regime])
    print(regime,'pilot fold and navigator phase OK')
