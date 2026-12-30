from physics import *
from scipy.integrate import solve_ivp
import physics
def radau(fun,x,t,Dfun,**kw):
    res=solve_ivp(lambda t,y:fun(y,t),t,x,jac=lambda t,y:Dfun(y,t),method='Radau',rtol=1e-10,atol=1e-13)
    assert res.success
    return res.y.T,dict(message='Integration successful.')
physics.odeint=radau
for k in range(12):
    r,d=generate(k)
    load=lambda name:np.load(f'fixtures/{k}-{name}.npy')
    assert np.array_equal(d,load('truth'))
    assert np.array_equal(np.isnan(r['obs']),np.isnan(load('obs')))
    assert abs(sum(r['gap']+r['width'])-500)<1e-9
    assert abs(sum(d)-30)<1e-10
    s,f,v=propagate(r,d,r['target'])
    print(k,np.nanmax(abs(r['obs']-load('obs'))/r['sigma']),abs(s-load('state')).max(),abs(f-load('flux')).max(),abs(np.arcsinh(v)-np.arcsinh(load('speed'))).max(),flush=True)
