import numpy as np

# dt, width center, observed low/high and challenge, sigma, mix, motion, gaps, h, MTT multiplier
settings = [
 (1,1.25,0,2.9,4,.00045,.08,.04,.02,.12,1),
 (.9,1.45,.15,3,4,.0005,.1,.07,.04,.14,1),
 (.8,1.1,0,4,2,.00028,.06,.03,.01,.09,.85),
 (1,1,0,3,5,.00055,.12,.09,.05,.18,1.1),
 (.85,1.35,0,4,2,.00025,.08,.05,.03,.11,.9),
 (.9,.99,0,4,3,.0002,.06,.02,.02,.17,.85),
 (1,1.5,.2,2.8,4,.0005,.13,.1,.06,.15,1.1),
 (.8,1.55,0,4,3,.00032,.09,.04,.03,.12,.9),
 (1,1.6,.2,2.5,4,.0008,.15,.29,.10,.19,1.15),
 (.9,1.15,0,3.8,2,.00027,.09,.06,.04,.13,.9),
 (.8,1,0,4,3,.0002,.08,.05,.02,.16,.9),
 (1,1.95,.1,3,4,.00065,.13,.18,.08,.08,1.1)]
B,R,T=36,32,60
lo=np.array([3,.18,2,.25,0,0,0])
hi=np.array([140,13,40,2.5,7,1,.4])

def replay(a,p,data):
    f,v,tau,amp,d,s,h=p.transpose(2,0,1)[:,:,:,None]
    dt=data['dt']
    n=np.arange(T)
    def shift(delay):
        j=np.floor(delay).astype(int)
        z=delay-j
        ix=n-j
        def get(k):
            return a[np.arange(B)[:,None,None],k.clip(0,T-1)]*(k>=0)
        return (1-z)*get(ix)+z*get(ix-1)
    u=amp*((1-s)*shift(d)+s*shift(d+data['lag'][...,None]))
    ratio=1+(data['reset'][:,None]-1)*np.exp(-n*dt/tau[...,None])
    cbf=f[...,0]*ratio[:,:,0,-12:].mean(-1)
    q=ratio.clip(.02)
    beta=-np.expm1(-q*dt*(f/(60*v))[...,None])
    c=np.zeros_like(q)
    for i in range(T-1):
        last=c[...,i]
        c[...,i+1]=last+beta[...,i]*(u[...,i,None]/q[...,i]-last)
    return c,np.stack((cbf,v[...,0],60*v[...,0]/cbf),-1),u

def batch(i,k):
    dt,width,r0,r1,r2,sig,mix,motion,gaps,blood,scale=settings[i]
    rng=np.random.default_rng([837191 if k < 5 else 6098341, i, k % 5])
    U,N=rng.uniform,rng.normal
    n=np.arange(T)
    def pulse(on,w):
        x=((dt*n-on)/w).clip(0)
        return x**3*np.exp(-x)
    def norm(x):
        return x/x.max(-1,keepdims=True)
    on=U(3,5,(B,1))
    w=U(width-.19,width+.19,(B,1))
    a=norm(pulse(on,w)+U(.05,.4,(B,1))*pulse(on+U(7,13,(B,1)),1.62*w))
    z=(B,40,1)
    ret=norm(pulse(on[:,None]+U(4,10,z),w[:,None]*U(1.4,2,z)))
    frac=U(.35,1,z)*(rng.random(z)<1/3)
    panel=a[:,None]+frac*(ret-a[:,None])+N(0,.016,ret.shape)
    panel+=N(0,.12,panel.shape)*(rng.random(panel.shape)<.006)
    x=np.arange(R)
    shape=B,R
    start=rng.integers(1,21,(B,1))
    low=(x>=start)&(x<start+rng.integers(5,12,(B,1)))
    high=((x//3+rng.integers(2,size=(B,1)))%2).astype(bool)
    f=np.where(high,U(50,84,shape),U(26,48,shape))*np.where(low,.38,1)
    m=scale*(U(3.2,6,shape)+1.8*~high+low*U(3,6,shape))
    v=f*m/60
    tau=U(5,24,shape)
    amp=np.exp(N(0,.13,shape))
    d=U(0,3.4,shape)+2*low
    s=U(.04,.54,shape)+.33*low
    h=blood+U(.016,.032,(B,1))*np.sin(2*np.pi*x/R+U(0,6.283,(B,1)))+N(0,.005,shape)
    p=np.stack((f,v,tau,amp,d,s,h),-1).clip(lo,hi)
    prior=p[...,[0,1,4,5]].copy()
    prior[...,:2]*=np.exp(N(size=shape+(2,))*[.23,.08])
    prior[...,2:]+=N(size=shape+(2,))*[.85,.19]
    data=dict(prior=prior,dt=np.array(float(dt)),sigma=np.array(sig),panel=panel,
              lag=rng.integers(2,9,shape),reset=np.array([r0,r1,r2],float))
    c,maps,u=replay(a,p,data)
    h=p[...,6,None,None]
    y=(1-h)*c[:,:,:2]+h*u[:,:,None]
    z=y.shape[:-1]+(1,)
    y+=N(0,.016,z)+N(0,.013,z)*(2*n/59-1)
    shift=.42*np.sin(n*.47+U(0,6.28,z))
    l=mix*(1+shift)*U(.7,1.25,y.shape)
    r=mix*(1-shift)*U(.7,1.25,y.shape)
    l[:,0]=r[:,-1]=0
    data['psf']=np.stack((l,r),-1)
    scan=y*(1-l-r)+l*np.roll(y,1,1)+r*np.roll(y,-1,1)+N(0,sig,y.shape)
    z=y.shape[:-1]+(20,)
    scan+=np.repeat(U(-.18,.18,z)*(rng.random(z)<motion*np.where(np.arange(20)<11,1,.25)),3,-1)
    scan[rng.random(y.shape)<gaps]=np.nan
    data['scan']=scan
    return data,(a,p,c,maps)
