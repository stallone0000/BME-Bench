import numpy as np

# sensor noise, fail fraction, contact turnover, residual gain, noise multiplier,
# alpha centre, lateral contrast, ocular amplitude, dropout, rhythm persistence
PROFILES = [
    (.62,.34,.060,.35,2.4, 10,.42,3,.03,.954),
    (.75,.46,.050,.47,2.1, 11,.31,4,.07,.941),
    (.55,.49,.034,.23,3.3, 9,.46,5,.08,.960),
    (.66,.40,.110,.41,2.6, 12,.55,6,.05,.949),
    (.73,.37,.066,.25,3.2, 8,.33,4,.10,.966),
    (.58,.42,.085,.51,1.8, 10,.47,5,.04,.931),
    (.85,.50,.043,.38,2.7, 11,.58,3,.09,.956),
    (.64,.47,.072,.31,3.4, 9,.50,6,.06,.944),
    (.72,.36,.125,.28,2.2, 12,.36,5,.03,.929),
    (.54,.45,.054,.45,2.9, 8,.49,4,.12,.950),
    (.65,.52,.047,.33,2.3, 10,.60,5,.11,.961),
    (.71,.44,.092,.49,2.5, 11,.38,6,.09,.939),
]


def case(index, seed, n=3072):
    rng = np.random.default_rng([seed,index])
    sigma,p,h,g,k,alpha,contrast,blink,loss,r = PROFILES[index]
    # Interleaved cap, diffuse source and nuisance fields.
    j = np.arange(64)
    az = 2.4*j
    radius = np.sqrt((j+.5)/64)
    pos = np.c_[radius*np.cos(az),radius*np.sin(az)][rng.permutation(64)]
    centres = np.array([[-.45,-.4],[.45,-.4],[-.78,.12],[.78,.12],[0,.1],
                        [-.25,.62],[.21,-.78],[.55,.5],[0,.94]])
    centres += .035*rng.normal(size=centres.shape)
    a = np.exp(-np.sum((pos[:,None]-centres)**2,axis=-1)/.26)
    a -= a.mean(0)
    a /= a.std(0)
    a += .09*rng.normal(size=a.shape)
    a = np.column_stack((a, np.ones(64)))
    m = a[np.argsort(np.arctan2(*pos.T))[::8],:8].copy()
    m /= np.linalg.norm(m,axis=1,keepdims=True)
    # Smooth lateralized rhythms with changing attention, theta tracking and
    # independent frontal bursts and residual mains contamination.
    freq = np.array([alpha,alpha+.6,5,6.2,2,18,24,36,1.3,50])
    rho = np.array([r,r,.92,.92,.91,.89,.87,.83,.94,.985])
    ar = np.c_[2*rho*np.cos(2*np.pi*freq/128),-rho**2]
    a1,a2 = ar.T
    unit = np.sqrt((1+a2)*((1-a2)**2-a1*a1)/(1-a2))
    t = np.arange(n)/128
    amp = np.broadcast_to([1.4,1.4,1.,1.,1.25,.85,.7,.50,.6,.55],(n,10)).copy()
    side = np.tanh(4*np.sin(2*np.pi*t/8+rng.random()*5))
    amp[:,:2] *= 1 + contrast*side[:,None]*[1,-1]
    amp[:,2:4] *= 1 - .38*side[:,None]*[1,-1]
    amp[:,8] += blink*np.exp(-((t%2.3-.65)/.085)**2)
    sd = amp*unit
    x = rng.normal(size=sd.shape)*sd
    for i in range(1,n):
        x[i] += a1*x[i-1]
        if i>1:
            x[i] += a2*x[i-2]
    # Intermittent impedance changes and electrolyte bridges.
    p = .40 + .6*p
    h *= .075
    distance = ((pos[:,None]-pos)**2).sum(-1)
    neighbors = np.argsort(distance,axis=1)[:,1:4]
    fields = np.stack([a, g*a]+[(1-c)*a+c*a[v] for v in neighbors.T for c in (.42,.84)])
    scales = sigma*np.array([1.,k,1.,1.,1.,1.,1.,1.])
    pi = np.array([1-p,.16*p]+[.14*p]*6)
    delay = rng.choice([-2,-1,0,1,2],(n//32,4))
    delay[:,0] = 0
    clock = np.arange(n)[:,None]+delay.repeat(32,0)
    state = rng.choice(8,(n,64),p=pi)
    hold = rng.random(state.shape)>h
    for i in range(1,n):
        state[i] = np.where(hold[i],state[i-1],state[i])
    y = np.einsum('tcd,tcd->tc',x[clock.clip(0,n-1).repeat(16,axis=1)],
                  fields[state,np.arange(64)])
    y += scales[state]*rng.normal(size=y.shape)
    y[rng.random(y.shape)<loss] = np.nan
    y[[0,1,-2,-1]] = np.nan
    data = dict(y=y,lead=fields,ar=ar,sd=sd,montage=m,sigma=scales,
                contact=np.r_[h,pi])
    return data,x[:,:8].copy(),delay,state
