import numpy as np

B,R,T = 36,32,60
N = np.arange(T)
# sampling, observed resets, test reset, noise, side weight, loss, motion, blood, width
settings = [
 (1.,0,3.,1.6,.0016,.085,.04,.08,.10,1.35),
 (.85,.18,2.4,3.1,.002,.105,.06,.12,.16,1.65),
 (.95,0,3.6,.8,.0012,.07,.02,.06,.07,1.55),
 (.8,.04,3.,2.,.0017,.11,.06,.14,.21,1.15),
 (1.,.1,3.5,1.,.0012,.06,.05,.09,.05,1.85),
 (.9,0,4.,2.5,.001,.055,.03,.05,.14,1.4),
 (.85,.16,2.6,1.2,.002,.13,.07,.15,.18,1.6),
 (1.,0,3.3,2.,.0015,.09,.04,.11,.09,1.7),
 (.8,.2,2.2,3.,.0027,.145,.10,.28,.20,1.45),
 (.95,.05,3.7,1.5,.0013,.08,.05,.09,.12,1.8),
 (.9,0,3.8,2.8,.001,.065,.035,.06,.17,1.3),
 (1.,.22,2.4,.95,.0026,.135,.09,.24,.08,1.65)]

def replay(d,a,p):
    f,v,tau,amp,delay,s,h = np.moveaxis(p,-1,0)
    def shift(delta):
        x = N-delta[...,None]
        j = np.floor(x).astype(int)
        row = np.arange(B)[:,None,None]
        return ((1-(x-j))*a[row,j.clip(0)] + (x-j)*a[row,(j+1).clip(0,T-1)])
    u = amp[...,None]*((1-s[...,None])*shift(delay)+s[...,None]*shift(delay+d['lag']))
    ratio = 1+(d['reset'][:,None]-1)*np.exp(-N*d['dt']/tau[...,None,None])
    cbf = f*ratio[...,0,-12:].mean(-1)
    q = ratio.clip(.02)
    k = -np.expm1(-d['dt']*(f/(60*v))[...,None,None]*q)
    c = np.zeros_like(q)
    for n in range(T-1):
        c[...,n+1] = c[...,n]+k[...,n]*(u[...,None,n]/q[...,n]-c[...,n])
    return c,np.stack((cbf,v,60*v/cbf),-1),u

def batch(i,j):
    dt,r0,r1,r2,sigma,mix,loss,motion,blood,width = settings[i]
    rng = np.random.default_rng([781653,i,j])
    un,z = rng.uniform,rng.standard_normal
    shape = (B,R)
    x = np.arange(R)[None,:]
    def pulse(start,w):
        t = ((N*dt-start)/w).clip(0)
        return t**3*np.exp(-t)
    start = un(3,5,(B,1))
    w = un(width-.32,width+.32,(B,1))
    a = pulse(start,w)+un(.05,.4,(B,1))*pulse(start+un(7,13,(B,1)),1.62*w)
    a /= a.max(-1,keepdims=True)
    ret = pulse(start[:,None]+un(5,12,(B,40,1)),w[:,None]*un(1.25,2,(B,40,1)))
    ret /= ret.max(-1,keepdims=True)
    b = un(.35,1,(B,40,1))*(rng.random((B,40,1))<1/3)
    panel = (1-b)*a[:,None]+b*ret+.016*z(ret.shape)+.16*z(ret.shape)*(rng.random(ret.shape)<.009)
    left = rng.integers(0,21,(B,1))
    ill = (x>=left)&(x<left+rng.integers(6,13,(B,1)))
    high = ((x//rng.integers(2,6,(B,1)))%2)==1
    f = np.where(ill,un(10,29,shape),un(31,52,shape)+high*29)
    m = np.where(ill,un(7,15,shape),un(2.7,8,shape))
    tau = un(5,21,shape)+ill*4
    delay = un(0,3.2,shape)+ill*2.25
    s = un(.04,.53,shape)+ill*.34
    h = blood+un(.016,.032,(B,1))*np.sin(2*np.pi*x/R+un(0,2*np.pi,(B,1)))+.005*z(shape)
    p = np.stack((f,f*m/60,tau,np.exp(.13*z(shape)),delay,s,h.clip(.01,.25)),-1)
    prior = p[...,[0,1,4,5]].copy()
    prior[...,:2] *= np.exp(z((*shape,2))*[.23,.08])
    prior[...,2:] += z((*shape,2))*[.85,.19]
    d = dict(dt=np.array(dt),sigma=np.array(sigma),reset=np.array([r0,r1,r2],float),
             prior=prior,panel=panel,lag=rng.integers(2,9,shape))
    c,maps,u = replay(d,a,p)
    y = c[:,:,:2]*(1-h[...,None,None])+h[...,None,None]*u[:,:,None]
    y += .016*z((*shape,2,1))+.013*z((*shape,2,1))*(2*N/(T-1)-1)
    psf = mix*un(.72,1.28,(*y.shape,2))
    psf[:,0,...,0] = psf[:,-1,...,1] = 0
    scan = y.copy()
    for k,step in enumerate((1,-1)):
        scan += psf[...,k]*(np.roll(y,step,1)-y)
    scan += sigma*z(y.shape)
    block = (*shape,2,T//3)
    shocks = (rng.random(block)<motion)*rng.choice([-1,1],block)*un(.035,.18,block)
    scan[...,6:36] += shocks.repeat(3,-1)[...,6:36]
    scan[rng.random(y.shape)<loss] = np.nan
    d.update(scan=scan,psf=psf)
    return d,(a,p,c,maps)
