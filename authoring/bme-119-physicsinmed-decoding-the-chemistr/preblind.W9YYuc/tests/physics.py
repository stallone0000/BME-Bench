import numpy as np
from scipy.integrate import odeint
from water import initial, source, K, S, STATE, PATHS, N
from rates import mass_action_rates, mass_action_derivatives

B = np.vstack([S,PATHS])
def propagate(r,d,o):
    y=initial(o,r['ph'])
    out=[]
    def rates(x):
        return mass_action_rates(STATE.to_full_molar(x[:N]),K)*1e6
    def rhs(x,t):
        return B@rates(x)+q
    def jac(x,t):
        z=np.zeros((18,18))
        z[:,:N]=B@mass_action_derivatives(STATE.to_full_molar(x[:N]),K)[:,:N]
        return z
    for dose,w,g in zip(d,r['width'],r['gap']):
        for dt,p in ((w,dose/w),(g,0.)):
            q=np.r_[source(r['let'],p),np.zeros(3)]
            sol,info=odeint(rhs,np.r_[y,0.,0.,0.],[0.,dt],Dfun=jac,
                            rtol=3e-10,atol=3e-13,mxstep=2500,full_output=True)
            if info['message']!='Integration successful.':
                from scipy.integrate import solve_ivp
                alt=solve_ivp(lambda t,x:rhs(x,t),(0,dt),np.r_[y,0.,0.,0.],method="BDF",jac=lambda t,x:jac(x,t),rtol=2e-10,atol=2e-13)
                if not alt.success: raise RuntimeError(alt.message)
                sol=alt.y.T
            y=sol[-1,:N]
            out.append(np.r_[sol[-1],PATHS@rates(y)])
    return np.split(np.array(out),[15,18],axis=1)

# measured and target oxygen, pH, LET, shortest and longest pulse
plans=[
 ('flash',273,25,7,.2,1e-6,6e-5),('flash',85,180,6.6,.9,2e-6,.0002),
 ('depletion',4,.25,7.2,1.25,.003,.12),('depletion',9,0,6.8,1.9,.001,.09),
 ('acid',55,3,6.4,.7,.0004,.08),('acid',200,273,6.5,1.6,.01,.3),
 ('alkaline',125,8,7.6,.45,.0001,.01),('alkaline',30,150,7.5,1.8,.002,.2),
 ('fractionated',95,14,7.1,1,.08,.6),('fractionated',250,60,6.9,.3,.04,.55),
 ('mixed',70,2,7.35,1.4,1e-6,.5),('mixed',18,210,6.75,1.1,.00001,.4)]
def generate(k):
    family,o,target,ph,let,lo,hi=plans[k]
    rng=np.random.default_rng(119030+k)
    U=rng.uniform
    n=24+(5*k)%7
    nominal=U(.82,1.25,n)
    nominal*=30/nominal.sum()
    width=np.exp(U(np.log(lo),np.log(hi),n))
    width[:2]=lo,hi
    gap=np.exp(U(-12,1,n))
    if family=='flash': gap*=.025
    if family=='fractionated': gap=U(.2,12,n)
    gap=np.maximum(gap,1e-6)
    gap[-1]=500-width.sum()-gap[:-1].sum()
    i=np.arange(n)
    t=i-(n-1)/2
    u=2*t/(n-1)
    a,b=rng.normal(size=2)*[.13,.11]
    h=(-1)**k*U(.03,.11)
    theta=U(0,2*np.pi)+2*np.pi*U(.14,.35)*i+np.pi*h*t*t/(n-1)
    x=a*u+b*u*u+U(.16,.29)*(1+U(-.28,.28)*u)*np.cos(theta)+rng.normal(0,.014,n)
    d=nominal*np.exp(x)
    d*=30/d.sum()
    mix=U(-.14,.14,(4,4))+np.diag(U(1.45,1.85,4))
    memory=U(.06,.43,4)
    memory[k%4]=.7
    sigma=np.array([.00035,.00046,.00068,.00058])*[1,1.16,1.32][k%3]
    r=dict(nominal=nominal,width=width,gap=gap,oxygen=float(o),target=float(target),
           ph=float(ph),let=let,mix=mix,memory=memory,sigma=sigma)
    s=propagate(r,d,o)[0]
    c=np.c_[s[:,1],o-s[:,0],ph-6+np.log10(s[:,2]),s[:,4]]
    obs=np.empty_like(c)
    prev=np.zeros(4)
    for j,row in enumerate(c):
        prev=obs[j]=memory*prev+(1-memory)*(mix@row)
    noise=rng.normal(size=c.shape)+rng.normal(0,1.5,4)+np.linspace(-1,1,2*n)[:,None]*rng.normal(size=4)
    for _ in range(6):
        length=rng.integers(1,4)
        j=rng.integers(2*n-length+1)
        noise[j:j+length,rng.integers(4)]+=rng.choice([-1,1])*U(5,13)
    obs+=sigma*noise
    obs[rng.random(c.shape)<.065]=np.nan
    length=2+(k%4==2)
    start=rng.integers(2*n-length+1)
    obs[start:start+length]=np.nan
    r['obs']=obs
    return r,d

if __name__=='__main__':
    import json
    for k in range(12):
        r,d=generate(k)
        s,f,v=propagate(r,d,r['target'])
        print(k,s.min(),v.max(),flush=True)
        for name,value in dict(**r,truth=d,state=s,flux=f,speed=v).items():
            np.save(f'fixtures/{k}-{name}.npy',value,allow_pickle=False)
