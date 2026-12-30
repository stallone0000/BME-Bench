import numpy as np
from physiology import norm, pulse, streams
from scipy.ndimage import gaussian_filter1d as blur

# rate, breathing, reflection, rise, ectopy, wrist noise, color noise,
# wrist and camera outages, bursts, shift variability, field conditioning
PROFILES = [
    (63,.15,.33,1.,0,.042,.120,13,12,17,3,.85),
    (99,.08,.16,.92,0,.084,.082,19,3,24,4,1),
    (74,.11,.37,1.,0,.034,.235,3,29,24,4,1),
    (83,.13,.29,.85,.16,.060,.135,17,14,28,3,.85),
    (57,.09,.39,1.12,0,.046,.128,24,11,18,5,1),
    (106,.06,.21,1.,0,.047,.170,13,15,29,5,.78),
    (70,.17,.27,1.,0,.089,.100,28,6,32,4,.91),
    (90,.09,.18,1.13,.19,.054,.156,14,19,27,4,.75),
    (79,.08,.34,.82,0,.039,.194,10,21,35,4,.72),
    (68,.13,.27,.92,.12,.060,.148,25,13,32,5,.82),
    (97,.12,.31,.98,0,.069,.145,24,18,24,5,.91),
    (76,.16,.17,1.12,.2,.058,.151,21,19,38,5,.76),
]

def measure(g, x, wrist, noise, gap, bursts, sep):
    n=len(x)
    t=np.arange(n)/(60 if wrist else 30)
    if wrist:
        a=g.permutation(np.tile([1.,-1.],6))*g.uniform(.65,1.35,12)
        b=np.ones(12)
        c=norm(g.normal(size=12))
        a=sep*a+(1-sep)*c
    else:
        b=np.ones(12)
        a=np.outer(g.uniform(.86,1.14,4),[.54,1.75,.71]).ravel()
        c=np.repeat(norm(g.normal(size=4)),3) + np.tile([.28,0,-.28],4)
        a=sep*a+(1-sep)
    basis=np.stack((a,b,c),axis=1)
    # Quasi-periodic head motion, illumination drift and a tremor component.
    nuisance = np.array([norm(blur(g.normal(size=n),g.uniform(2,10)))+
                         np.sin(t*g.uniform(4,17)+t*t*.15) for _ in range(2)]).T
    level = (.37 if wrist else 1.7)
    values = np.column_stack((x, nuisance*level))@basis.T
    sd=noise*g.uniform(.6,1.45,12)*np.exp(.36*np.sin(t*g.uniform(1.,3.))[:,None])
    sd=np.broadcast_to(sd,values.shape).copy()
    valid=g.random(values.shape)>.05
    for j in range(5):
        k=g.integers(n)
        valid[k:k+g.integers(gap//2,gap+1)]=False
    for j in range(bursts):
        p=g.integers(n)
        q=min(n,p+g.integers(5,44))
        channels=g.choice(12,g.integers(1,4),replace=False)
        scale=g.uniform(6,35)*noise
        values[p:q,channels]+=scale*np.cos(np.arange(q-p)[:,None]*g.uniform(.08,.52)+g.uniform(0,6))
    if wrist:
        # Net polarity counts with a high background rate (Gaussian count limit).
        scale=512
        values=np.rint((values+sd*g.standard_normal(values.shape))*scale)/scale
    else:
        values+=sd*g.standard_normal(values.shape)
    values[~valid]=0.
    return dict(value=values,basis=basis,sd=sd,valid=valid)

def generate(i,j):
    g=np.random.default_rng([8204351,i,j])
    hr,swing,refl,width,irr,ne,nr,ge,gr,bursts,delay,sep=PROFILES[i]
    n=960
    x=pulse(g,n,hr+g.uniform(-3,3),swing,refl*g.uniform(.9,1.1),width,irr)
    d=g.uniform(-delay,delay,5)
    tt=np.arange(0,n,2)
    sample=tt+np.interp(tt,np.linspace(0,n-2,5),d)
    e,r=streams(x)
    obs={}
    for tag,vals in [('e',measure(g,e,True,ne,ge,bursts,sep)),
                     ('r',measure(g,np.interp(sample,np.arange(n),r),False,nr,gr,bursts,sep))]:
        obs.update({tag+'_'+k:v for k,v in vals.items()})
    return obs,x,d
