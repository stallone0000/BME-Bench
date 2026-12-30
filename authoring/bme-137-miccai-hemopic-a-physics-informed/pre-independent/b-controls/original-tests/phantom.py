"""Independent regional phantom and reporting equations."""
import numpy as np

# frame step, bolus width, reserve, transit, relaxation, branch separation,
# sharing, blood fraction, blur, read noise, defects, missing, initial conditions
REGIMES = [
    (.9,1.35,1.,1.,1.,4,.36,.10,.24,.004,.035,.04,.12,2.15),
    (.8,1.12,.72,1.38,.8,6,.53,.11,.26,.004,.03,.05,.13,2.3),
    (1.,1.75,.84,1.2,1.24,4,.40,.16,.22,.005,.05,.04,.25,1.9),
    (.85,1.1,1.05,.9,.9,5,.27,.15,.28,.004,.045,.08,.23,1.85),
    (1.,1.22,.8,1.18,1.,7,.60,.05,.235,.005,.065,.035,.1,2.3),
    (.95,1.5,1.,1.,1.3,3,.29,.14,.27,.004,.04,.1,.18,2.2),
    (.85,1.44,.72,1.34,1.,5,.46,.08,.255,.0055,.04,.04,.16,1.95),
    (1.,1.05,1.05,.86,.8,6,.34,.10,.295,.0035,.04,.06,.1,2.4),
    (.8,1.24,.9,1.1,1.,4,.51,.18,.25,.006,.045,.06,.12,2.15),
    (.95,1.36,.82,1.12,.88,5,.3,.07,.27,.004,.08,.08,.2,2.2),
    (1.,1.58,.92,1.,1.22,6,.47,.13,.23,.0045,.065,.08,.27,1.8),
    (.9,1.18,.75,1.25,.9,7,.56,.16,.28,.005,.06,.07,.16,2.1),
]


def simulate(data, arterial, p):
    F, V, tau, A, delay, share, h = np.moveaxis(p,-1,0)[...,None]
    T = arterial.shape[-1]
    t = np.arange(T)
    x = t-delay
    src = arterial[:,None,:]
    def shifted(z):
        k = np.floor(z).astype(int)
        w = z-k
        return ((1-w)*np.take_along_axis(src,k.clip(0,T-1),axis=-1)
                + w*np.take_along_axis(src,(k+1).clip(0,T-1),axis=-1))*(z>=0)
    u = A*((1-share)*shifted(x)+share*shifted(x-data['lag'][...,None]))
    q = F[...,None]*(1+(data['reset'][:,None]-1)*np.exp(-t*data['dt']/tau[...,None]))
    kd = data['dt']*q/(60*V[...,None])
    drive = -np.expm1(-kd)*F[...,None]/q*u[...,None,:]
    c = np.zeros_like(q)
    decay = np.exp(-kd)
    for j in range(1,T):
        c[...,j] = decay[...,j-1]*c[...,j-1]+drive[...,j-1]
    cbf = q[:,:,0,-max(3,T//5):].mean(-1)
    maps = np.stack([cbf,V[...,0],60*V[...,0]/cbf],-1)
    return c, maps, (1-h[...,None])*c+h[...,None]*u[...,None,:]


def make(seed, regime):
    dt,w,res,mt,rel,sep,mix,blood,blur,sd,imp,miss,low,high = REGIMES[regime]
    rng = np.random.default_rng([seed,regime])
    B,R,T = 36,32,60
    shape = (B,R)
    def noise(*dims):
        return rng.standard_normal(dims or shape)
    def unif(*dims):
        return rng.random(dims or shape)
    n = np.arange(T)
    def pulse(onset,width):
        x = np.maximum(n*dt-onset,0)/width
        return x**3*np.exp(-x)
    start = 3.2+1.4*unif(B,1)
    width = w*(.85+.3*unif(B,1))
    art = pulse(start,width)+(.1+.22*unif(B,1))*pulse(start+8+4*unif(B,1),1.62*width)
    art /= art.max(1,keepdims=True)
    delayed = pulse(start+2.5,1.5*width)
    delayed /= delayed.max(1,keepdims=True)
    panel = art[:,None,:] + .016*noise(B,40,T)
    bad = unif(B,40,1)<.36
    frac = bad*(.36+.64*unif(B,40,1))
    panel += frac*(delayed-art)[:,None,:]
    panel += (unif(B,40,T)<.025)*noise(B,40,T)*.2
    # Bilateral strips across grey/white interfaces and a hypoperfused territory.
    pos = np.arange(R)
    lesion = abs(pos-rng.integers(5,R-5,(B,1))) <= rng.integers(2,6,(B,1))
    gm = np.cos(.71*pos+6*unif(B,1))>0
    F = ((35+22*gm)*res*np.exp(.12*noise())*(1-.46*lesion)).clip(9,86)
    M = ((5.6-1.25*gm)*mt*np.exp(.16*noise())*(1+.7*lesion)).clip(2.6,16)
    V = F*M/60
    tau = (rel*(9+9*unif())*(1-.24*lesion)).clip(4,26)
    A = np.exp(.13*noise()).clip(.6,1.65)
    d = (.4+2.8*unif()+1.8*lesion).clip(.1,5.5)
    share = (mix+.36*(unif()-.5)+.11*lesion).clip(.04,.88)
    h = (blood+(.016+.016*unif(B,1))*np.sin((.18+.07*unif(B,1))*pos+6*unif(B,1))+.005*noise()).clip(.01,.25)
    p = np.stack([F,V,tau,A,d,share,h],-1)
    prior = np.stack([F*np.exp(.23*noise()),V*np.exp(.08*noise()),
                      d+.85*noise(), share+.19*noise()],-1)
    dims = (B,R,2,T)
    # Time-varying row-stochastic spatial response, including alternating readout shift.
    motion = .105*np.sin(.45*n+6*unif(B,1,2,1))+.04*noise(B,1,2,T)
    spread = blur+.023*noise(B,R,2,1)
    left,right = [(spread+sign*motion).clip(.035,.47) for sign in (-1,1)]
    left[:,0],right[:,-1] = 0,0
    data = dict(panel=panel, prior=prior, lag=rng.integers(sep-1,sep+2,shape),
                dt=np.array(dt), reset=np.array([low,high,2.85]),
                sigma=np.array(sd),psf=np.stack([left,right],-1))
    states,maps,clean = simulate(data,art,p)
    x = clean[:,:,:2]+.016*noise(B,R,2,1)+.013*noise(B,R,2,1)*np.linspace(-1,1,T)
    scan = (1-left-right)*x+left*np.roll(x,1,1)+right*np.roll(x,-1,1)
    scan += sd*noise(*dims)
    polarity = np.sign(np.cos(.32*n+6*unif(B,R,2,1)))
    burst = (n>=4)&(n<=31)
    scan += (unif(*dims)<imp+.19*burst)*(.072+.105*unif(*dims))*polarity
    scan[unif(*dims)<miss] = np.nan
    data['scan'] = scan
    return data, (art,p,states,maps)
