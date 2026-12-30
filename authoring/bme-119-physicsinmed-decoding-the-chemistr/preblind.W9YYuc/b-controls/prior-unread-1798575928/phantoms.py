import numpy as np
from physics import integrate

# pressure %, paired %, pH, LET, central rate, central dark, noise, chirp direction
GRID = [
(1., 5., 7., 1.17, 940., 4.e-4, 1., 1),
(5., .5, 6.7, .56, 6800., 8.e-4, 1., -1),
(.12, 7.2, 7.25, .32, 23000., 8.e-5, .86, 1),
(21., 1., 7., 1.6, 45., .013, 1.16, 1),
(.45, 4., 6.5, 1.17, 320., 3.e-3, .8, -1),
(2., 12., 7.4, 1.83, 170000., 5.e-6, .72, 1),
(6.5, .2, 7.1, .43, 1800., .08, 1.04, -1),
(0., 2., 7., 1.1, 7600., .001, .72, -1),
(4., 0., 6.85, .95, 14500., .00002, .8, 1),
(10., 1.25, 7.5, .75, 8., .2, .86, -1),
(.8, 6., 6.6, 1.54, 220., .001, 1.1, 1),
(2.8, 5., 7.2, 1.17, 82000., .00003, .9, -1),
]

def make(k):
    a,b,ph,let,r,g,noise,sign = GRID[k]
    rng = np.random.default_rng(749131+101*k)
    n = 24 + 2*(k%4)
    i = np.arange(n)
    u = np.linspace(-1.,1.,n)
    nom = rng.uniform(.65,1.35,n)
    nom *= 30/nom.sum()
    width = (nom/r*np.exp(rng.uniform(-1.05,1.05,n))).clip(1.2e-6,.6)
    gap = (g*np.exp(rng.uniform(-1.7,1.7,n))).clip(1e-6,2)
    gap[n//2] *= 5
    gap[-1] = 500-width.sum()-gap[:-1].sum()
    f = rng.uniform(.147,.345)
    drift = sign*rng.uniform(.035,.105)
    phase = 2*np.pi*(f*i+.5*drift*(i-i.mean())**2/(n-1))+rng.uniform(0,2*np.pi)
    ripple = rng.uniform(.16,.29)*(1+rng.uniform(-.28,.28)*u)
    x = (rng.normal(0,.13)*u+rng.normal(0,.11)*u**2+ripple*np.cos(phase)
         +rng.normal(0,.014,n))
    d = nom*np.exp(x)
    d *= 30/d.sum()
    mix = np.eye(4)+rng.uniform(-.09,.09,(4,4))
    memory = rng.uniform(.12,.57,4)
    sigma = np.array([.0028,.006,.004,.005])*noise
    p = dict(oxygen=a*13,target=b*13,ph=ph,let=let,width=width,gap=gap,
             nominal=nom,mix=mix,memory=memory,sigma=sigma)
    y = integrate(p,d,a*13)['state']
    chem = np.column_stack([y[:,1],a*13-y[:,0],ph-6+np.log10(y[:,2]),y[:,4]])
    raw = chem@mix.T
    v = np.zeros(4)
    for j,row in enumerate(raw):
        v = memory*v+(1-memory)*row
        raw[j] = v
    error = rng.normal(size=raw.shape) + rng.normal(0,1.5,4)+np.linspace(-1,1,2*n)[:,None]*rng.normal(0,1.,4)
    for _ in range(6):
        start = rng.integers(0,2*n-2)
        error[start:start+rng.integers(1,4),rng.integers(4)] += rng.choice([-1,1])*rng.uniform(5,13)
    obs = raw + error*sigma
    obs[rng.random(obs.shape)<.19] = np.nan
    j = rng.integers(4,2*n-7)
    obs[j:j+4] = np.nan
    p['obs'] = obs
    return p,dict(dose=d,**integrate(p,d,b*13))
