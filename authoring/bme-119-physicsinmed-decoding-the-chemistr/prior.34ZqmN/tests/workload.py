import numpy as np
from scipy.integrate import solve_ivp
from water import K, S, PATHS, STATE, initial, source
from rates import mass_action_rates, mass_action_derivatives

B = np.vstack((S, PATHS))

def propagate(r,d,cell,method='LSODA'):
    y = initial(r[cell], r['ph'])
    out = []
    def events(z):
        return 1e6*mass_action_rates(STATE.to_full_molar(z[:15]),K)
    def rhs(t,z):
        return B @ events(z) + p
    def jac(t,z):
        j = np.zeros((18,18))
        j[:,:15] = B @ mass_action_derivatives(STATE.to_full_molar(z[:15]),K)[:,:15]
        return j
    for dose,w,g in zip(d,r['width'],r['gap']):
        for duration,rate in ((w,dose/w),(g,0.)):
            p = np.r_[source(r['let'],rate),np.zeros(3)]
            sol = solve_ivp(rhs,(0.,duration),np.r_[y,np.zeros(3)],method='Radau' if duration>0.05 else method,
                            jac=jac,rtol=3e-10,atol=2e-13,t_eval=[duration])
            if not sol.success:
                raise RuntimeError(sol.message)
            z = sol.y[:,0]
            y = z[:15]
            out.append(np.r_[z,PATHS @ events(z)])
    return np.split(np.array(out),[15,18],axis=1)

# measured O2, target O2, pH, LET, log10 width and dark interval ranges
design = [
 ('flash',273,18,6.8,.2,(-6,-5),(-5,-3)),
 ('flash',40,273,7.2,1.9,(-6,-4),(-6,-4)),
 ('depletion',22,.45,7.,.45,(-5,-3),(-4,-2)),
 ('depletion',100,1.6,6.65,1.3,(-5,-2),(-3,-1)),
 ('alkaline',190,6,7.6,.8,(-5,-3),(-3,0)),
 ('alkaline',12,140,7.48,1.1,(-6,-3),(-6,-1)),
 ('acidic',65,4,6.4,1.85,(-4,-2),(-4,-1)),
 ('acidic',240,0,6.5,.33,(-5,-3),(-5,-2)),
 ('fractionated',32,50,7.1,.6,(-4,-2),(-1,1)),
 ('fractionated',165,9,6.85,1.6,(-5,-3),(-2,1)),
 ('mixed',85,25,7.32,1.2,(-6,-2),(-6,0)),
 ('mixed',145,2.2,6.96,.7,(-5,-2),(-5,-1))]

def generate(k):
    name,o,target,ph,let,wx,gx = design[k]
    rng = np.random.default_rng(923181+103*k)
    U,G = rng.uniform,rng.normal
    n = 24+(k*5)%7
    w,g = 10**U(*wx,n),10**U(*gx,n)
    if k==0: w[0]=1e-6
    if k==1: g[1]=1e-6
    if k==11: w[[3,17]]=[.6,.12]
    g[-1]=500-w.sum()-g[:-1].sum()
    nominal=U(.56,1.52,n)
    nominal*=30/nominal.sum()
    t=np.arange(n)-(n-1)/2
    u=2*t/(n-1)
    phase=U(0,2*np.pi)+2*np.pi*U(.14,.35)*np.arange(n)+np.pi*(-1)**k*U(.03,.11)*t*t/(n-1)
    d=nominal*np.exp(.13*G()*u+.11*G()*u*u+U(.16,.29)*(1+U(-.28,.28)*u)*np.sin(phase)+.014*G(size=n))
    d*=30/d.sum()
    assert nominal.min()>=.35 and nominal.max()<=2.8 and g[-1]>0
    mix=np.eye(4)+U(-.09,.09,(4,4))
    memory=U(.12,.55,4)
    memory[k%4]=.7 if k%2 else 0.
    sigma=np.array([.00035,.00046,.00068,.00058])*(1+.16*(k%3))
    r=dict(nominal=nominal,width=w,gap=g,oxygen=float(o),target=float(target),
           ph=ph,let=let,mix=mix,memory=memory,sigma=sigma)
    y=propagate(r,d,'oxygen')[0]
    signal=np.column_stack((y[:,1],o-y[:,0],ph-6+np.log10(y[:,2]),y[:,4]))
    prev=np.zeros(4)
    obs=np.empty_like(signal)
    for j,row in enumerate(signal):
        prev=memory*prev+(1-memory)*(mix@row)
        obs[j]=prev
    err=1.5*G(size=4)+np.linspace(-1,1,2*n)[:,None]*G(size=4)+G(size=obs.shape)
    for _ in range(6):
        length=rng.integers(1,4)
        start=rng.integers(2*n-length+1)
        err[start:start+length,rng.integers(4)]+=rng.choice([-1,1])*U(5,13)
    obs+=sigma*err
    obs[U(size=obs.shape)<.065]=np.nan
    start=rng.integers(2,2*n-4)
    obs[start:start+2+(k%3==1)]=np.nan
    r['obs']=obs
    return r,d
