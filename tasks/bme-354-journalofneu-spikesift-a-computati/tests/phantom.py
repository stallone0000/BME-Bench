import numpy as np
from scipy.signal import lfilter

# RMS electronics, spatial spread of noise, shared reference RMS, synchrony,
# depression, rare-unit fraction, local micromotion, transient density, motion.
REGIMES = [
 (22,.22,11,.13,.20,.10,1.8,12,'ramp'),
 (27,.15,12,.10,.19,.15,1.2,10,'steps'),
 (23,.40,16,.16,.21,.05,1.4,14,'reverse'),
 (21,.20,27,.16,.24,.15,1.9,15,'sine'),
 (22,.23,13,.36,.19,.10,1.4,10,'jump'),
 (22,.26,16,.17,.35,.10,1.2,14,'walk'),
 (23,.19,13,.18,.22,.32,1.6,12,'sine'),
 (22,.14,14,.20,.21,.12,2.7,12,'steps'),
 (22,.24,17,.13,.23,.11,1.4,46,'jump'),
 (24,.28,19,.25,.28,.15,1.8,18,'ramp'),
 (25,.30,12,.20,.24,.13,1.6,21,'reverse'),
 (23,.18,21,.25,.27,.17,2.1,24,'walk'),
]
N = 20000
EPOCHS = 64
Y = np.arange(16)*15.
SITES = np.column_stack((Y*0,Y)).astype('f')
LAG = np.arange(-20,20)[:,None]

def pulse(center, radius, width, speed, rebound, peak, phase=0):
    dist = (Y-center)/radius
    field = (1+dist**2)**(-1.32)
    t = (LAG-phase-speed*dist)/width
    return peak*field*(.14*np.exp(-.5*((t+2.3)/1.1)**2)
                       - np.exp(-.5*t*t) + rebound*np.exp(-.5*((t-2.85)/1.45)**2))

def synthesize(seed, regime):
    rng = np.random.default_rng([seed,regime])
    noise, corr, common, sync, dep, rare, jitter, density, motion = REGIMES[regime]
    u = rng.uniform
    phase = u(-.6,.6)
    walk = 0.
    for epoch in range(EPOCHS):
        # Consecutive acquisitions in a small cohort, new shank every four epochs.
        if epoch%4==0:
            pos = np.linspace(39,186,8) + u(-3,3,8)
            params = list(zip(pos,u(17,24,8),rng.permutation(np.linspace(1.85,3.2,8)),
                              u(-.78,.78,8),u(.27,.54,8),
                              rng.permutation(np.linspace(78,128,8))))
            ref = np.rint([pulse(*p) for p in params]).astype('int16')
        s = epoch/(EPOCHS-1)
        walk = np.clip(walk + rng.normal(0,11),-24,24)
        d = dict(ramp=44*s-22, steps=12*((epoch//16)-1.5),
                 reverse=23-88*abs(s-.5), sine=21*np.sin(6.28*s+phase),
                 jump=(-1)**epoch*u(9,23), walk=walk)[motion]+u(-1,1)
        # Each input is a short, independent recording with calibrated electronics.
        white = rng.normal(size=(N,16))
        white[:,1:] += corr*white[:,:-1]
        raw = lfilter([1,.23],[1],white,axis=0)*noise*u(.78,1.18,16)
        raw += lfilter([1,.42,.24],[1],rng.normal(size=N))[:,None]*common*u(.87,1.13,16)
        raw += np.sin(np.arange(N)[:,None]*u(.003,.04)+u(0,6,16))*u(15,45,16)
        # Spatially coherent narrowband pickup, with slow amplitude modulation.
        clock = np.arange(N)
        for _ in range(3):
            phi = u(.23,.64)*clock+u(0,6)
            env = u(10,22)*(1+.22*np.cos(u(.0006,.003)*clock))
            field = np.cos(Y*u(.025,.095)+u(0,6))
            raw += (env*np.cos(phi))[:,None]*field
        # Local contact transients with heterogeneous footprints.
        for t in rng.integers(50,N-50,density):
            e = rng.integers(16)
            raw[t-20:t+20] += (u(70,180)*np.exp(-abs(Y-Y[e])/u(6,26))*
                       np.sin(LAG*u(.42,1.2)+u(0,6))*np.exp(-.5*(LAG/5)**2))
        anchors = rng.integers(65,N-65,round(sync*65))
        truth = []
        for j,(center,radius,width,speed,rebound,peak) in enumerate(params):
            rate = u(18,41) if rng.random()>rare else u(2,9)
            train = rng.integers(48,N-48,rng.poisson(rate*(1-.55*sync)))
            joined = (anchors+rng.integers(-10,11,len(anchors)))[rng.random(len(anchors))<.35]
            train = np.r_[train,joined,train[rng.random(len(train))<.23]+rng.integers(42,115)]
            dc = rng.normal(0,jitter*.6)
            gain = u(.88,1.08)
            last = -1000
            for t in sorted(train):
                if t-last < 36 or t>=N-40:
                    continue
                a = np.clip(gain*rng.normal(1,.128)*(1-dep*(t-last<140)),.4,1.55)
                last = t
                w = pulse(center+d+dc+rng.normal(0,jitter), radius,
                          width*u(.95,1.06),speed,rebound,peak,u(-.5,.5))
                raw[t-20:t+20] += a*w
                truth.append((t,j,a))
        yield np.ascontiguousarray(np.rint(raw),dtype='int16'),ref,SITES,d,np.array(sorted(truth))
