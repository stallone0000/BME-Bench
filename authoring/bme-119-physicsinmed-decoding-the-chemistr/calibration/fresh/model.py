"""Independent span integration and deterministic detector synthesis."""
import numpy as np
from scipy.integrate import solve_ivp
from water import K, S, STATE, PATHS, initial, source
from rates import mass_action_rates, mass_action_derivatives

# measured and target oxygen, pH, LET, n, width range, dark time range
design = [
 ('flash',273,18,7.1,.2,24,1e-6,.003,1e-6,.002),
 ('flash',90,273,6.8,1.85,29,5e-6,.009,.0002,.12),
 ('depletion',20,.9,7.2,.85,27,.006,.32,.002,.15),
 ('depletion',70,2.4,6.7,1.5,26,.02,.6,.001,.5),
 ('alkaline',125,8,7.6,1.9,30,.0004,.15,.0001,.02),
 ('alkaline',230,49,7.48,.4,28,.003,.57,.01,2),
 ('acidic',65,150,6.4,.6,25,.001,.4,.003,2),
 ('acidic',32,5,6.52,1.7,29,.002,.18,.00001,.009),
 ('anoxic_target',150,0,7.,1.,28,.006,.59,.002,.6),
 ('anoxic_target',45,.02,7.25,.32,24,.001,.26,.001,.22),
 ('intermittent',15,215,7.35,1.35,26,.00008,.6,.00002,7),
 ('intermittent',185,13,6.9,.75,30,.0001,.48,.001,9)]
M = np.vstack((S, PATHS))

def propagate(r, dose, cell='target'):
    y = initial(r[cell], r['ph'])
    trace = []
    for d,w,g in zip(dose,r['width'],r['gap'],strict=True):
        for duration,rate in ((w,d/w),(g,0.)):
            p = np.r_[source(r['let'],rate),np.zeros(3)]
            def events(z):
                x = np.r_[STATE.to_full_molar(z[:15]),1.]
                return (1e6*K.k_values)*x[K.reactant_index].prod(axis=1)
            def rhs(t,z):
                return M @ events(z) + p
            def jac(t,z):
                J = np.zeros((18,18))
                J[:,:15] = M @ mass_action_derivatives(STATE.to_full_molar(np.maximum(z[:15],0)),K)[:,:15]
                return J
            sol = solve_ivp(rhs,(0,duration),np.r_[y,np.zeros(3)],method='LSODA',
                            jac=jac,rtol=2e-10,atol=2e-14,t_eval=[duration])
            if not sol.success:
                raise RuntimeError(sol.message)
            z = sol.y[:,0]
            y = z[:15]
            trace.append(np.r_[z,PATHS @ events(z)])
    x = np.array(trace)
    return dict(dose=dose,state=x[:,:15],flux=x[:,15:18],speed=x[:,18:])

def record(k):
    _,oxygen,target,ph,let,n,lo,hi,gl,gh = design[k]
    rng = np.random.default_rng(962463+k)
    U = rng.uniform
    nominal = U(.72,1.48,n)
    nominal *= 30/nominal.sum()
    w = np.geomspace(lo,hi,n)
    g = np.geomspace(gl,gh,n)
    rng.shuffle(w)
    rng.shuffle(g)
    g[-1] = 500-w.sum()-g[:-1].sum()
    i = np.arange(n)
    t = i-(n-1)/2
    u = 2*t/(n-1)
    h = (-1)**k*U(.03,.11)
    phase = U(0,2*np.pi)+2*np.pi*U(.14,.35)*i+np.pi*h*t*t/(n-1)
    logratio = rng.normal(0,.13)*u+rng.normal(0,.11)*u*u
    logratio += U(.16,.29)*(1+U(-.28,.28)*u)*np.sin(phase)+rng.normal(0,.014,n)
    dose = nominal*np.exp(logratio)
    dose *= 30/dose.sum()
    assert np.all((dose>=.2*nominal)&(dose<=3*nominal))
    mix = (np.eye(4)+U(-.12,.15,(4,4)))*[5.,4.,3.5,4.5,3.,4.,3.5,4.,3.,4.,4.,3.5][k]
    mem = U(.05,.62,4)
    sigma = np.array([.00035,.00046,.00068,.00058])*[1.,1.16,1.32][k%3]
    r = dict(nominal=nominal,width=w,gap=g,oxygen=float(oxygen),target=float(target),
             ph=ph,let=let,mix=mix,memory=mem,sigma=sigma)
    y = propagate(r,dose,'oxygen')['state']
    channels = np.column_stack((y[:,1],oxygen-y[:,0],ph-6+np.log10(y[:,2]),y[:,4]))
    last = np.zeros(4)
    obs = np.empty_like(channels)
    for j,c in enumerate(channels):
        last = mem*last+(1-mem)*(mix@c)
        obs[j] = last
    noise = rng.normal(size=obs.shape)+rng.normal(0,1.5,4)
    noise += np.linspace(-1,1,2*n)[:,None]*rng.normal(size=4)
    for _ in range(6):
        length = rng.integers(1,4)
        start = rng.integers(2*n-length+1)
        noise[start:start+length,rng.integers(4)] += rng.choice([-1,1])*U(5,13)
    obs += noise*sigma
    obs[rng.random(obs.shape)<.065] = np.nan
    length = 2+k%2
    start = rng.integers(2*n-length+1)
    obs[start:start+length] = np.nan
    r['obs'] = obs
    return r,dose

if __name__ == '__main__':
    for k in range(len(design)):
        r,d = record(k)
        z = propagate(r,d)
        print(k,z['state'].min(),flush=True)
        np.savez(f'case{k}.npz',**r,**z)
