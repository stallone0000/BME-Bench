import numpy as np

REGIMES = ('brady','tachy','rising','falling','oscillation','transit','harmonics','gain',
           'glare','impulses','nir_loss','visible_loss','bed_gap','blackout','blur','mixed')

def clip(i,j):
    rng=np.random.default_rng(874319+101*i+j)
    u=rng.uniform
    T=np.arange(160)/30
    tau=2*np.pi
    base=[63,161,91,139,112,95,101,119,84,135,94,123,97,116,89,105][i]+4*(j-1)
    slope=[1,-2,5.7,-5.6][i] if i<4 else u(-3,3)
    freq=np.array([u(.14,.21),u(.34,.438)])
    amp=np.array([6.5,6.1]) if i==4 else u(2.3,5,2)
    angles=u(0,tau,2)
    def mod(t): return tau*t[...,None]*freq+angles
    def rate(t): return base+slope*(t-2.6)+np.sin(mod(t))@amp
    offsets=np.array([-1,-.36,.38,.98])*u(.023,.034)
    if i==5: offsets*=.043/max(abs(offsets))
    t=T[:,None]-rng.permutation(offsets)
    phase=tau/60*(base*t+.5*slope*(t-2.6)**2-np.cos(mod(t))@(amp/(tau*freq)))+u(0,tau)
    shape=np.cos(phase)
    for k,high in [(2,.25),(3,.105)]:
        shape+=high*u(.55,1,4)*(1.25 if i==6 else 1)*np.cos(k*phase+u(0,tau,4))
    gain=rng.permutation([.71,.89,1.08,1.23])
    gain=gain*(1+(.14 if i==7 else .065)*np.sin(tau*u(.17,.28)*T[:,None]+u(0,tau))
               +.021*np.sin(tau*.13*T[:,None]+u(0,tau,4)))
    Q=shape*gain
    y,x=np.indices((16,16))
    z=rng.permutation(4)[(x>=8+(y%3-1)).astype(int)+2*(y>=8)]
    flat=u(.31,.68,(16,16,4))
    s=u(.71,1.29,flat.shape)*[2.2,5.4,2.9,3.5]
    m=np.zeros((*flat.shape,6))
    density=np.zeros((160,*flat.shape))
    W=[]
    for b,channels in enumerate((slice(0,3),slice(3,4))):
        m[:,:,channels,3*b:3*b+3]=np.stack([np.ones_like(x),x/8-1,y/8-1],-1)[:,:,None,:]
        m[:,:,channels,3*b:3*b+3]*=u(.81,1.19,(1,1,3-2*b,3))
        drift=np.sin(T*1.3+u(0,tau))
        width=(.91 if i in (14,15) else .52)+.13*drift
        delta=np.arange(160)[None,:]-np.arange(160)[:,None]-(1-2*b)*(.41+.34*drift[:,None])
        w=np.exp(-.5*(delta/width[:,None])**2)
        w/=w.sum(1,keepdims=True)
        W.append(w)
        density[...,channels]=(w@Q)[:,z,None]*s[...,channels]
    L=rng.normal(0,4,(160,6))+9*np.sin(tau*T[:,None]*u(1,2.5,6)+u(0,tau,6))
    density+=(L@m.reshape(-1,6).T).reshape(density.shape)
    sigma=u(.085,.17,density.shape)*(1+.35*np.sin(T[:,None,None,None]*2+x[...,None]))
    density+=rng.normal(size=density.shape)*sigma
    for _ in range(4 if i in (8,15) else 1):
        a,b,h=rng.integers([0,0,0],[13,13,142])
        density[h:h+18,a:a+3,b:b+3]-=u(6,22)
    density+=(rng.random(density.shape)<(.035 if i in (9,15) else .003))*rng.normal(0,11,density.shape)
    bad=rng.random(density.shape)<.09
    k=50+22*j
    if i==10: bad[33:124,...,3]=True
    if i==11: bad[k:k+26,...,:3]=True
    if i in (12,15): bad[k:k+6,z==j]=True
    if i==13: bad[k:k+3]=True
    video=flat*np.exp(-density/1000)
    video[bad]=sigma[bad]=0
    return dict(video=video,flat=flat,sigma=sigma,sensitivity=s,zone=z,shutter=np.stack(W),modes=m),Q,rate(T[20:-20])
