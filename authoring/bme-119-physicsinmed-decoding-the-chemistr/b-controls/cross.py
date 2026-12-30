import sys
sys.path.insert(0,'/tests')
import model as m
import numpy as np
from scipy.integrate import solve_ivp
def radau(*args,**kw):
    kw.update(method='Radau',rtol=3e-9,atol=3e-13)
    return solve_ivp(*args,**kw)
m.solve_ivp=radau
for k in (0,4,8):
    with np.load(f'/tests/case{k}.npz') as f:
        r,d=m.record(k)
        z=m.propagate(r,d)
        print(k,np.nanmax(abs(f['obs']-r['obs'])/r['sigma']),abs(z['state']-f['state']).max(),
              abs(z['flux']-f['flux']).max(),abs(np.arcsinh(z['speed'])-np.arcsinh(f['speed'])).max(),flush=True)
