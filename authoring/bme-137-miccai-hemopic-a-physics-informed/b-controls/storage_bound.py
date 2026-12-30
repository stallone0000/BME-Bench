"""Two-point storage lower bound with all nuisance parameters disclosed."""
import numpy as np
from models.models_tracer import tracer_update
from models.models_windkessel import windkessel_outflow_from_r_tau

rng = np.random.default_rng(137)
t = np.arange(60.)
i = np.arange(32)
affected = (i >= 10) & (i < 20)
flow = np.where(i%2, 65., 40.) * np.where(affected, .45, 1.)
f = flow/60
v = f * np.where(affected, 10., 5.)
reset = np.array([.8,1.2,2.6])
def pulse(x):
    return np.maximum(x,0)**3*np.exp(-x)
dist = []
for _ in range(36):
    onset = rng.uniform(3,5)
    width = rng.uniform(.8,2.2)
    a = pulse((t-onset)/width)+.2*pulse((t-onset-10)/(1.62*width))
    a /= a.max()
    d = rng.uniform(.2,2,32) + 2*affected
    s = .2+.4*affected
    lag = rng.integers(2,9,32)
    amp = np.clip(np.exp(rng.normal(0,.13,32)),.25,2.5)
    h = .12+.024*np.sin(i*np.pi/16+rng.uniform(0,2*np.pi))+rng.normal(0,.005,32)
    def delayed(delay):
        return np.interp(t-delay[:,None],t,a,left=0)
    u = amp[:,None]*((1-s[:,None])*delayed(d)+s[:,None]*delayed(d+lag))
    def observed(tau):
        fin = f[:,None,None]
        q = windkessel_outflow_from_r_tau(t,fin,1.,tau,reset[:,None]*fin)
        c = tracer_update(q,u[:,None,:],v[:,None],f[:,None],1.,.02)
        assert np.all(np.linalg.norm(c[:,2]-c[:,0],axis=-1)>0)
        return (1-h[:,None,None])*c[:,:2]+h[:,None,None]*u[:,None,:]
    dist.extend(np.linalg.norm(observed(20.)-observed(20.3),axis=(1,2)))
from math import erfc,sqrt,log
for sigma in (.005,.01,.016):
    risk = log(1.015)*np.mean([.5*erfc(x/(2*sqrt(2)*sigma)) for x in dist])
    print(sigma,risk, risk/.004292)
