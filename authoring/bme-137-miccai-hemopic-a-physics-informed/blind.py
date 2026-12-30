import numpy as np

B,R,T=36,32,60
# dt, width, recirculation, sigma, neighbor, dropout, motion, h, low/high/test pressure, tau range, lesion length
settings=[
 (1.,1.05,.12,.003,.06,.01,.02,.10,.12,2.5,3.,7,19,8),
 (.85,1.48,.25,.004,.09,.05,.08,.16,.25,2.1,2.8,6,23,12),
 (1.,.91,.32,.0025,.05,.02,.02,.07,.08,2.8,1.6,6,20,9),
 (.9,1.22,.09,.0035,.10,.04,.05,.18,.16,2.6,3.2,6,22,10),
 (.8,1.98,.33,.0035,.08,.04,.06,.12,.10,2.7,2.,7,24,14),
 (1.,.96,.21,.0025,.06,.02,.03,.14,0.,3.,2.3,8,20,6),
 (.85,1.62,.36,.004,.12,.06,.09,.20,.16,2.4,3.,6,24,13),
 (.95,1.12,.11,.003,.07,.03,.045,.08,.12,2.5,2.,7,21,11),
 (.9,1.15,.28,.0045,.13,.09,.12,.17,.20,2.4,3.1,5,25,15),
 (.8,1.63,.16,.003,.09,.05,.08,.09,.08,2.8,2.1,7,23,12),
 (1.,1.02,.35,.0025,.06,.02,.03,.15,.15,2.7,3.,6,21,9),
 (.85,1.35,.22,.0045,.11,.08,.10,.11,.28,2.2,2.9,5,25,14)]

def replay(d,a,p):
    f,v,tau,amp,delay,s,h=p.transpose(2,0,1)
    n=np.arange(T)
    def shift(z):
        x=n-z[...,None]
        j=np.floor(x).astype(int)
        y=a[np.arange(B)[:,None,None],j.clip(0,T-1)]
        w=a[np.arange(B)[:,None,None],(j+1).clip(0,T-1)]
        return np.where(x<0,0,y+(x-j)*(w-y))
    u=amp[...,None]*((1-s[...,None])*shift(delay)+s[...,None]*shift(delay+d['lag']))
    ratio=1+(d['reset'][:,None]-1)*np.exp(-n*d['dt']/tau[...,None,None])
    cbf=f*ratio[:,:,0,-12:].mean(-1)
    r=np.maximum(.02,ratio)
    gain=-np.expm1(-d['dt']*(f/(60*v))[...,None,None]*r)
    c=np.zeros_like(r)
    for i in range(T-1):
        c[...,i+1]=c[...,i]+gain[...,i]*(u[...,i,None]/r[...,i]-c[...,i])
    return c,np.stack((cbf,v,60*v/cbf),-1),u

def generate(k,j):
    g=np.random.default_rng([137,42759316,k,j])
    dt,width,rec,sigma,mix,drop,motion,h0,l,r,z,t0,t1,length=settings[k]
    n=np.arange(T)
    def pulse(x):
        x=x.clip(0)
        return x**3*np.exp(-x)
    onset=g.uniform(3,5,(B,1))
    w=g.uniform(max(.8,width-.15),min(2.2,width+.15),(B,1))
    x=n*dt-onset
    a=pulse(x/w)+g.uniform(rec-.04,rec+.04,(B,1))*pulse((x-g.uniform(7,13,(B,1)))/(1.62*w))
    a/=a.max(1,keepdims=True)
    shape=B,40,1
    late=pulse((x[:,None]-g.uniform(4,10,shape))/(w[:,None]*g.uniform(1.3,2,shape)))
    frac=(g.random(shape)<1/3)*g.uniform(.35,1,shape)
    panel=(1-frac)*a[:,None]+frac*late/late.max(-1,keepdims=True)
    panel+=g.normal(0,.016,panel.shape)+(g.random(panel.shape)<.006)*g.normal(0,.12,panel.shape)
    i=np.arange(R)
    shape=B,R
    def rand(lo,hi): return g.uniform(lo,hi,shape)
    start=g.integers(0,R-length+1,(B,1))
    sick=(i>=start)&(i<start+length)
    f=np.where(sick,rand(10,28),np.where(i%2,rand(52,86),rand(28,50)))
    v=f*np.where(sick,rand(7,15),rand(2.8,8.5))/60
    tau=rand(t0,t1)
    amp=np.exp(g.normal(0,.13,shape)).clip(.25,2.5)
    delay=rand(0,3.2)+sick*rand(.5,2.3)
    s=rand(.04,.48)+sick*rand(.1,.40)
    h=h0+g.uniform(.016,.032,(B,1))*np.sin(2*np.pi*i/R+g.uniform(0,2*np.pi,(B,1)))+g.normal(0,.005,shape)
    p=np.stack((f,v,tau,amp,delay,s,h),-1)
    prior=np.stack((f*np.exp(g.normal(0,.23,shape)),v*np.exp(g.normal(0,.08,shape)),
                    delay+g.normal(0,.85,shape),s+g.normal(0,.19,shape)),-1)
    d=dict(dt=np.array(dt),sigma=np.array(sigma),panel=panel,prior=prior,
           lag=g.integers(2,9,shape),reset=np.array([l,r,z]))
    c,m,u=replay(d,a,p)
    y=c[:,:,:2]*(1-h[...,None,None])+h[...,None,None]*u[:,:,None]
    dims=B,R,2,1
    y+=g.normal(0,.016,dims)+g.normal(0,.013,dims)*(2*n/(T-1)-1)
    shift=.45*np.sin(.51*n+g.uniform(0,6.28,dims))
    left=mix*(1+shift); right=mix*(1-shift)
    left[:,0]=right[:,-1]=0
    d['psf']=np.stack((left,right),-1)
    scan=(1-left-right)*y+left*np.roll(y,1,1)+right*np.roll(y,-1,1)+g.normal(0,sigma,y.shape)
    spikes=(g.random(y.shape)<motion/3)*(n>=5)*(n<=30)*g.uniform(-.17,.17,y.shape)
    scan+=spikes+np.roll(spikes,1,-1)+np.roll(spikes,2,-1)
    scan[g.random(y.shape)<drop]=np.nan
    d['scan']=scan
    return d,(a,p,c,m)
