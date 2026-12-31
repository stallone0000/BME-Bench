"""Reduced-order walking phantom. Time is measured in 10 ms ticks."""
import numpy as np
from scipy.ndimage import gaussian_filter1d as blur
from scipy.spatial.transform import Rotation

G = 9.80665
# nominal step, within-walk modulation, alternating asymmetry, double support,
# lift, vertical excursion scale, mounting noise, clock wander, packet loss
profiles = [
 (53,.12,.04,13,.95,.17,1,1,1),
 (66,.12,.07,21,.59,.10,1,1,1),
 (45,.11,.04,10,1.2,.21,1,1,1),
 (57,.19,.12,16,.78,.15,1,1,1),
 (55,.25,.03,14,.9,.16,1,1.6,1),
 (60,.14,.09,19,.51,.11,1.4,1,1),
 (52,.13,.05,12,1,.18,1.8,1,1),
 (53,.18,.07,14,.9,.16,1,2,1),
 (55,.15,.07,15,.85,.16,1,1,3),
 (61,.21,.10,20,.58,.12,1.3,1.6,2),
 (48,.16,.06,11,1.1,.20,1.4,1.5,2),
 (57,.18,.13,17,.69,.13,1.6,1.8,2.5)]
def patient(r):
    return (r.uniform(.42,.95),r.uniform(1,3),r.uniform(-2.2,2.2),
            r.uniform(.82,1.22),r.uniform(.05,.29),r.uniform(-.19,.19),
            r.uniform(-.7,.7),r.uniform(-.16,.16),r.uniform(.75,1.2))

def walk(r,p,profile,n):
    width,lag,delay,gain,sway,bias,skew,asym,amplitude=p
    step,mod,side,ds,lift,amp,noise,*_=profile
    step *= r.uniform(.96,1.04)
    hand=r.choice([-1,1])
    phase=r.uniform(0,6.28)
    t=np.arange(-300,n+300)
    events=[]
    k=-500+r.uniform(0,50)
    while k<n+500:
        s=(-1)**len(events)*hand
        speed=mod*np.sin(k*.008+phase)+r.normal(0,.042)
        dur=np.clip(ds*(1+speed*.72+asym*s+r.normal(0,.09)),8,27)
        events.append((k,s,dur,r.uniform(.8,1.2)))
        k+=np.clip(step*(1+speed+side*s),36,81)
    k,s,d,strength=np.array(events).T
    frac=np.interp(t,k,np.arange(len(k)))
    a=np.interp(t,k,strength)*amp*amplitude
    z=a*(np.cos(2*np.pi*(frac-.042))-.19*np.cos(4*np.pi*frac))
    share=np.zeros_like(z)
    feet=np.zeros((2,len(t),6))
    shock=np.zeros_like(z)
    for i,(c,h,m,b) in enumerate(events[:-2]):
        start=c-m*.5
        stop=k[i+1]+d[i+1]*.5
        if h==1:
            u=np.clip((t-start)/m,0,1)
            v=np.clip((stop-t)/d[i+1],0,1)
            w=u*v
            w=w+skew*w*(1-w)
            share+=w*w*(3-2*w)
        j=int(h<0)
        f=feet[j]
        end=k[i+2]-d[i+2]*.5
        q=np.clip((t-stop)/(end-stop),0,1)
        mag=lift*b*(1+h*asym)
        arc=np.sin(np.pi*q)**2
        # Swing excursion, pitch and braking impulse.
        f[:,0]+=mag*.70*10000/(end-stop)**2 * (60*q*(1-q)*(1-2*q))
        f[:,2]+=mag*.085*10000*np.gradient(np.gradient(arc))
        f[:,1]+=h*mag*1.7*np.sin(2*np.pi*q)
        f[:,4]+=100*mag*np.gradient(arc*(.34+.46*np.cos(np.pi*q)))
        f[:,3]+=h*mag*.6*np.sin(2*np.pi*q)
        f[:,5]+=h*mag*.8*np.sin(4*np.pi*q)
        hit=mag*np.exp(-.5*((t-start)/1.24)**2)
        f[:,2]+=8*hit
        f[:,0]-=4*hit
        f[:,4]-=1.4*hit
        shock+=hit
    z+=.055*shock
    z-=blur(z,62)
    y=(1+z[:,None])*np.stack((share,1-share),1)
    # Pelvic acceleration about COM. Foot loading drives lateral acceleration.
    lat=1-2*share
    def shift(v,dt):
        return np.interp(t-dt,t,v)
    ap=-.83*np.sin(2*np.pi*frac)+.43*shift(shock,1.7)
    ml=width*shift(blur(lat,lag)-sway*blur(lat,12),delay)+bias
    vert=G*gain*shift(blur(z,.85),delay*.55)+.18*ap
    pelvis=np.stack((ap,ml,vert,.23*np.gradient(blur(lat,5))*10,
                     .14*np.cos(2*np.pi*frac),.36*blur(lat,7)),1)
    x=np.stack((pelvis,*feet),1)
    x+=r.normal(size=x.shape)*[.085,.065,.105,.027,.026,.035]*noise
    x+=blur(r.normal(size=x.shape),5,axis=0)*[.29,.19,.45,.07,.07,.09]*noise
    return x[300:-300],y[300:-300]

def trial(seed,index,rep):
    r=np.random.default_rng([seed,index,rep])
    p=patient(r)
    profile=profiles[index]
    lab=walk(r,p,profiles[r.choice([0,1,3,4,7])],1536)
    n=2048
    clean,y=walk(r,p,profile,n)
    t=np.arange(n)
    _,_,_,_,_,_,noise,wander,loss=profile
    if index in (2,4,6,8,9,10,11):
        loss = 3.12
    local=np.empty_like(clean)
    quats=np.empty((n,3,4))
    stamps=np.full((n,2),np.nan)
    truth=np.empty_like(stamps)
    vib=np.random.default_rng([seed,index,rep,558])
    for j in range(3):
        ts=t
        if j:
            # Reconstruction from irregularly buffered device streams.
            drift=blur(r.normal(size=n),82)*18*wander
            drift+=np.linspace(*r.uniform(-4,4,2),n)
            ts=t+drift+r.uniform(-5,5)
            truth[:,j-1]=ts
            b=np.arange(r.integers(20),n,20)
            b=b[r.random(len(b))>.09*loss]
            eps=r.normal(0,1.4,len(b))
            for _ in range(int(loss*4)):
                i=r.integers(len(b))
                eps[i:i+3]+=r.choice([-1,1])*r.uniform(4,11)
            stamps[b,j-1]=ts[b]+eps
        data=np.stack([np.interp(ts,t,v) for v in clean[:,j].T],axis=1)
        data[:,2]+=G
        # Sensor frame follows segment angular velocity, with fixed mounting.
        rot=Rotation.from_rotvec(np.cumsum(data[:,3:]*.01,axis=0))*Rotation.random(random_state=r)
        q=rot.as_quat()[:,[3,0,1,2]]
        if j == 0:
            # Elastic mount resonance in vertical trunk acceleration, with
            # drifting frequency and intermittent strap excitation.
            freq = vib.uniform(5.2,8.3)+.74*np.sin(t*.009)
            if index in (9,11):
                # Slow, high-amplitude bounce on a loose strap.
                freq = vib.uniform(4.8,5.8)+.5*np.sin(t*.011)
            env = (.5+.5*np.sin(.017*t+vib.uniform(0,6)))**2
            data[:,2] += noise*(.39+1.21*env)*(1.35 if index in (9,11) else 1)*np.cos(np.cumsum(freq)*2*np.pi/100)
        quats[:,j]=q*r.choice([-1,1],(n,1))
        local[:,j]=np.c_[rot.inv().apply(data[:,:3]),rot.inv().apply(data[:,3:])]
        for _ in range(int(9*loss)):
            i=r.integers(n)
            local[i:i+r.integers(1,6),j]=np.nan
        for _ in range(int(6*noise)):
            i=r.integers(n)
            local[i,j]+=r.normal(size=6)*[3,3,3,.4,.4,.4]
    return (local,quats,stamps,*lab), (truth,y)
