import json
import numpy as np
import phantom as m
from scipy.integrate import solve_ivp

def radau(rhs,v,t,Dfun,**ignored):
    sol=solve_ivp(lambda t,x:rhs(x,t),t,v,method='Radau',jac=lambda t,x:Dfun(x,t),
                  rtol=2e-9,atol=1e-13)
    assert sol.success
    return sol.y.T,dict(message='Integration successful.')
m.odeint=radau
records=json.load(open('/tests/fixtures.json'))
for k in (0,8,10):
    family,r,d,ref=records[k]
    p,q=m.generate(k,family,m.REGIMES[family][k%2])
    assert np.array_equal(d,q)
    y,f,s=m.propagate(p,q,'target')
    print(k,np.nanmax(abs(p['obs']-r['obs'])/p['sigma']),np.max(abs(y-ref[0])),
          np.max(abs(f-ref[1])),np.max(abs(np.arcsinh(s)-np.arcsinh(ref[2]))),flush=True)
