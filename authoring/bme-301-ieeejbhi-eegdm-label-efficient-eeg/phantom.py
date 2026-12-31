"""Mixed EEG phantom. Each row defines a separate acquisition domain."""
import numpy as np

# pink noise, alpha, blink, pop, EMG, drop, drift, spread, coactivation, width, gain
REGIMES = {
    'ocular':    (7, 10, 3,1,1,0,.08,.10,.2,1,1),
    'temporal':  (8, 11, 1,1,5,0,.08,.12,.2,.95,1),
    'contact':   (7,  9, 1,5,1,1,.07,.10,.3,1,1),
    'posterior': (8, 24, 1,1,2,0,.06,.14,.3,.93,1),
    'bilateral': (8, 11, 1,1,2,0,.08,.24,.85,1,1),
    'low_gain':  (9, 10, 1,1,1,0,.07,.12,.3,1,.80),
    'slow':      (8, 10, 2,1,1,1,.10,.12,.4,1.22,1),
    'sharp':     (7, 13, 1,2,2,0,.08,.14,.3,.79,1),
    'loose':     (7, 10, 1,1,1,3,.09,.13,.3,1,1),
    'wander':    (8, 11, 2,1,2,0,.18,.14,.3,1,1),
    'deep':      (8, 10, 1,1,1,0,.07,.37,.6,1,1),
    'mixed':     (8, 14, 2,3,3,1,.10,.18,.4,1,.94),
}

def phantom(seed, regime, size=64):
    rng=np.random.default_rng(seed)
    normal, rand, ri=rng.normal,rng.uniform,rng.integers
    noise, alpha, blink, pop, emg, drop, drift, spread, co, width, gain=REGIMES[regime]
    maps=np.array([[.23,.81,1,.32,-.12,-.33,-.17,.02],
                   [-.12,-.33,-.17,.02,.23,.81,1,.32]]).T
    maps=maps+spread*maps[:,::-1]+normal(0,.09,maps.shape)
    maps/=np.max(abs(maps),axis=0)
    ts=np.arange(1000)
    u=np.arange(-32,69)
    def g(x):
        return np.exp(-.5*x*x)
    def shape(t,s,k=1,tail=1,lag=0):
        return (-g(t/(sigma[s]*k))+.24*g((t+7*k)/(3.8*k))+
                tail*rebound[s]*g((t-(delay[s]+lag)*k)/(10*k)))
    sigma=rand(2.3,3.4,2)
    rebound=rand(.32,.49,2)
    delay=rand(16,22,2)
    proto=np.stack([shape(u,s) for s in range(2)])
    proto/=abs(proto).max(1,keepdims=True)
    raw=[]; truth=[]; weak=[]
    eye=np.array([1,.44,.21,.08,.94,.42,.18,.07])
    # Stable pulse pickup, strongest around one temporal/auricular contact.
    side=ri(2)
    cardiac=np.roll(np.array([-.14,.28,.83,1.,.09,-.13,-.4,-.66]),4*side)
    cardiac+=normal(0,.095,8)
    heart=rand(129,205)
    for j in rng.permutation(size):
        # 1/f-like background and spatially coherent waxing rhythms
        f=np.fft.rfftfreq(1000,1/200)
        bg=np.fft.irfft(np.fft.rfft(normal(size=(11,1000)))/(1+(f/1.6)**1.6)**.5)
        bg*=noise/bg.std()
        x=.68*bg[:8]+normal(0,.43,(8,3))@bg[8:]
        for h in range(2):
            field=normal(0,.35,8)
            field[h*4+2:h*4+4]+=[.6,1]
            a=rand(.4,1.3)*alpha*(.8+.4*np.cos(ts*rand(.007,.02)))
            x+=np.outer(field,a*np.sin(ts*rand(.255,.385)+rand(0,6)))
        y=np.zeros((2,1000))
        isweak=j%4==1
        # independent trains and contralateral recruitment
        centres=[]
        if j%8:
            for t in np.linspace(92,888,ri(4,9)):
                t=int(t+ri(-38,39))
                s=ri(2)
                centres.append((s,t))
                if rand()<co:
                    centres.append((1-s,t+ri(-10,22)))
        gains=normal(0,drift,(8,1))
        for s,t in centres:
            amp=rand(31,52) if isweak else rand(48,94)
            scale=width*rand(.76,1.26)
            wave=amp*gain*shape(ts-t,s,scale,rand(.72,1.28),normal(0,1.8))
            y[s]+=wave
            lead=maps[:,s]*(1+gains[:,0]*np.sin(t*.006))+normal(0,.045,8)
            x+=np.outer(lead,wave)
        beat=rand(0,heart)
        while beat<1000:
            u0=(ts-beat)/rand(.88,1.14)
            pulse=-g(u0/3.3)+.23*g((u0+7)/2.5)+.33*g((u0-12)/6)+.15*g((u0-50)/10)
            x+=np.outer(cardiac+normal(0,.035,8),rand(35,66)*pulse)
            beat+=heart*rand(.91,1.09)
        for _ in range(blink):
            x+=np.outer(eye+normal(0,.04,8),rand(55,154)*g((ts-ri(1000))/rand(12,34)))
        for _ in range(pop):
            dt=ts-ri(1000)
            x[ri(8)]+=rng.choice([-1,1])*rand(75,185)*(dt>=0)*np.exp(-np.maximum(dt,0)/rand(6,48))
        for _ in range(emg):
            z=normal(size=1001)
            x[ri(8)]+=np.diff(z)*rand(14,36)*g((ts-ri(1000))/rand(12,65))
        for _ in range(drop):
            t=ri(950)
            x[ri(8),t:t+ri(56,330)]=0
        raw.append(np.clip(x,-240,240)); truth.append(y); weak.append(isweak)
    return np.array(raw),maps,proto,np.array(truth),np.array(weak)
