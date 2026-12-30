"""Independent paired-water workloads. Only the fixed kinetic operators are shared."""
import numpy as np
from scipy.integrate import odeint
from water import S, PATHS, K, STATE, initial, source
from rates import mass_action_rates

MAP = np.vstack((S, PATHS))
# Smooth extension through zero for implicit trial steps. Physical solutions
# remain in the nonnegative orthant. Include constant solvent in coefficients.
coeff = 1e6*K.k_values.copy()
idx = np.full((4,len(coeff)),15)
for j,row in enumerate(K.reactant_index):
    for l,a in enumerate(row):
        if a<15:
            coeff[j] *= 1e-6
            idx[l,j] = a
        elif a==15:
            coeff[j] *= STATE.cst_sp[0]
a,b,c,h = idx
def events(z):
    return coeff*z[a]*z[b]*z[c]*z[h]

def jac(z,t):
    q = z.copy()
    q[15] = 1.
    grad = np.zeros((len(coeff),18))
    for l in range(4):
        grad[np.arange(len(coeff)),idx[l]] += coeff*np.prod(q[np.delete(idx,l,0)],axis=0)
    grad[:,15] = 0.
    return MAP@grad

# measured and target oxygen, pH, LET, width and gap ranges (seconds), sigma factor
REGIMES = {
    'aerated': [(273,180,7,0.2,.08,.6,.01,.4,1),
                (160,273,7.2,1.9,.03,.4,.03,2,1.32)],
    'depletion': [(42,2.2,6.9,.8,.04,.5,.001,.1,1.16),
                  (90,4,7.1,1.2,.1,.6,.01,.8,1)],
    'acid': [(65,15,6.4,.4,.01,.3,.01,2,1),
             (200,1,6.52,1.6,.06,.6,.1,3,1.16)],
    'alkaline': [(125,35,7.6,1.7,.02,.5,.001,.1,1.32),
                 (32,130,7.48,.3,.04,.4,.02,1,1)],
    'anoxic_target': [(55,0,7.,1,.04,.4,.01,1,1),
                      (180,.02,6.8,.55,.05,.6,.02,2,1.32)],
    'burst': [(225,10,7.15,1.5,.003,.5,1e-6,.02,1),
              (100,240,6.95,.6,.005,.3,1e-6,.04,1.16)]
}

def propagate(r, dose, cell):
    y = initial(r[cell],r['ph'])
    rows = []
    for d,w,g in zip(dose,r['width'],r['gap'],strict=True):
        for duration,rate in ((w,d/w),(g,0.)):
            src = source(r['let'],rate)
            def rhs(z,t):
                q = z.copy()
                q[15] = 1.
                out = MAP@events(q)
                out[:15] += src
                return out
            path,info = odeint(rhs,np.r_[y,0.,0.,0.],[0.,duration],Dfun=jac,rtol=2e-10,atol=1e-13,mxstep=20000,full_output=True)
            if info["message"] != "Integration successful.": raise RuntimeError(info["message"])
            y = path[-1,:15]
            rows.append(np.r_[path[-1],1e6*(PATHS@mass_action_rates(STATE.to_full_molar(y),K))])
    return np.split(np.array(rows),[15,18],axis=1)

def generate(k,regime,settings):
    oxygen,target,ph,let,lo,hi,x,z,noise = settings
    rng = np.random.default_rng(119088+k)
    U, G, I = rng.uniform,rng.normal,rng.integers
    n = 24+k%7
    i = np.arange(n)
    t = i-(n-1)/2
    u = 2*t/(n-1)
    nominal = U(.78,1.24,n)
    nominal *= 30/nominal.sum()
    width = np.exp(U(np.log(lo),np.log(hi),n))
    gap = np.exp(U(np.log(x),np.log(z),n))
    if regime=='burst':
        width[n//2] = gap[n//2] = 1e-6
    if k==0:
        width[0] = .6
    gap[-1] = 500-width.sum()-gap[:-1].sum()
    log_ratio = G(0,.13)*u+G(0,.11)*u**2
    phase = U(0,2*np.pi)+2*np.pi*U(.14,.35)*i+np.pi*rng.choice([-1,1])*U(.03,.11)*t*t/(n-1)
    log_ratio += U(.16,.29)*(1+U(-.28,.28)*u)*np.sin(phase)+G(0,.014,n)
    dose = nominal*np.exp(log_ratio)
    dose *= 30/dose.sum()
    mix = U(3,5)*(np.eye(4)+U(-.12,.15,(4,4)))
    memory = U(.05,.62,4)
    sigma = np.array([.00035,.00046,.00068,.00058])*noise
    r = dict(oxygen=float(oxygen),target=float(target),ph=float(ph),let=float(let),
             width=width,gap=gap,nominal=nominal,mix=mix,memory=memory,sigma=sigma)
    y = propagate(r,dose,'oxygen')[0]
    c = np.c_[y[:,1],oxygen-y[:,0],ph-6+np.log10(y[:,2]),y[:,4]]
    obs = np.empty_like(c)
    last = np.zeros(4)
    for j,row in enumerate(c):
        last = memory*last+(1-memory)*(mix@row)
        obs[j] = last
    err = G(size=c.shape)+G(0,1.5,4)+np.outer(np.linspace(-1,1,2*n),G(size=4))
    for _ in range(6):
        length = I(1,4)
        start = I(2*n-length+1)
        err[start:start+length,I(4)] += rng.choice([-1,1])*U(5,13)
    obs += sigma*err
    obs[U(size=c.shape)<.065] = np.nan
    length = I(2,4)
    start = I(2*n-length+1)
    obs[start:start+length] = np.nan
    r['obs'] = obs
    return r,dose

if __name__=='__main__':
    import json
    records = []
    for name,group in REGIMES.items():
        for params in group:
            r,dose = generate(len(records),name,params)
            truth = propagate(r,dose,'target')
            records.append([name,r,dose,truth])
    with open('fixtures.json','w') as f:
        json.dump(records,f,default=lambda x:x.tolist(),separators=(',',':'))
