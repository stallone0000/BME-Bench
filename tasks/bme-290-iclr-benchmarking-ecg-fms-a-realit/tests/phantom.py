"""Paired clean and corrupted vectorcardiograms. No filesystem inputs."""
import numpy as np

clock = np.arange(1000)
sec = clock * .01

def source(g, rr0=None, width=None, shift=0., pvc=.1, alternans=.06):
    u, n = g.uniform, g.normal
    rr = rr0 or u(66,105)
    w = width or u(8,14)
    angle = u(-.45,1.65)
    ta = angle + u(-1.,1.)
    gain = u(.7,1.45)
    def vec(phi,z):
        return np.array([np.cos(phi),np.sin(phi),z])
    limb = np.array([[1,0,0],[.5,np.sqrt(.75),0]])
    chest = np.linspace(2.26,.1,6)+n(0,.09,6)
    field = np.vstack(([[1,0],[0,1],[-1,1],[-.5,-.5],[1,-.5],[-.5,1]]@limb,
                       np.stack((np.cos(chest),n(.1,.13,6),-np.sin(chest)),axis=1)*u(.85,1.5,(6,1))))
    q = vec(angle,n(-.14,.21))
    s = vec(angle+u(-1.3,1.3),u(.5,1.8))
    p = vec(u(.2,1.4),n(0,.25))
    t = vec(ta,n(-.14,.24))*u(.18,.45)
    st = vec(ta+.3,n(0,.5))
    qt = u(35,46)*np.sqrt(rr/90)
    x = np.zeros((1000,3))
    centers = []
    r = g.integers(23,65)
    phase = u(0,6.28)
    while r < 990:
        centers.append(r)
        ect = g.random()<pvc
        b = (1.35 if ect else 1)*w*n(1,.04)
        a = (1+.09*np.sin(.019*r+phase))*gain*n(1,.04)
        d = clock-r
        def wave(c,sd):
            return np.exp(-.5*((d-c)/sd)**2)[:,None]
        if not ect:
            x += wave(-17+n(0,1),2.7)*p*u(.07,.15)
        v = (.35*q-.78*s if ect else q)
        x += a*(wave(0,.118*b)*v - .19*wave(-.24*b,.095*b)*s
                - wave(.23*b,.134*b)*(.27*q+.18*s))
        j = (.5*b)
        peak = qt-w*.44-10+n(0,1)
        x += wave(peak,u(4.8,6.6)) * t * (-1 if ect else 1+(-1)**len(centers)*alternans)
        x += (np.clip((d-j+2)/3,0,1)*np.clip((peak-d+2)/8,0,1))[:,None]*shift*st
        r += round(rr*(1+.06*np.sin(.013*r+phase))+n(0,2))
    labels = [rr,w,qt,angle,ta]
    return x@field.T, field, np.array(centers), labels

# interval, width, plateau, premature morphology, alternation, wander, upper rate,
# white floor, bursts, missing blocks, simultaneous missing, coherent tremor
profiles = [
 (90,10,.03,.04,.03,.18,.55,.043,16,12,2,.022),
 (68,9,.06,.08,.08,.23,.65,.033,12,11,3,.026),
 (105,11,-.04,.08,.08,.21,.48,.034,18,10,3,.024),
 (82,15,.05,.15,.05,.19,.58,.036,12,12,2,.022),
 (88,11,-.08,.26,.05,.16,.60,.032,13,11,3,.028),
 (80,11,.11,.06,.12,.19,.54,.034,16,12,2,.026),
 (83,12,-.05,.08,.31,.21,.62,.039,14,11,2,.021),
 (94,10,.05,.05,.06,.29,.73,.031,12,12,2,.021),
 (86,11,.05,.07,.06,.17,.58,.055,17,11,2,.031),
 (84,12,-.06,.09,.08,.20,.63,.032,30,10,2,.023),
 (91,10,.04,.07,.06,.18,.50,.037,14,15,4,.024),
 (77,12,.08,.15,.16,.22,.67,.041,20,12,3,.034)
]

def sample(g, profile):
    rr,w,level,pvc,alt,amp,top,floor,bursts,gaps,size,tremor = profiles[profile]
    y,h,r,_=source(g,rr+g.uniform(-4,4),w+g.uniform(-1,1),level*g.uniform(.45,1.2),pvc,alt)
    # Apparent vector offset due to respiration and slowly moving electrodes.
    freq=g.uniform(.09,top,(1,7))
    d=np.sin(sec[:,None]*freq*2*np.pi+g.uniform(0,6.28,(1,7)))@g.normal(size=(7,3))
    d*=amp/np.sqrt(7)
    d+=g.normal(0,.06,(1,3))
    z=y+(d+g.normal(0,tremor,(1000,3)))@h.T
    z+=g.normal(size=y.shape)*floor*g.uniform(.6,1.4,(1,12))
    z+=np.sin(2*np.pi*g.uniform(30,47)*sec[:,None]+g.uniform(0,6.28,(1,12)))*.018
    for i in range(bursts):
        start=g.integers(950)
        length=min(g.integers(12,103),1000-start)
        channel=g.integers(12)
        noise=g.normal(0,.27,length)
        if i%3==0:
            noise=g.choice([-1,1])*g.uniform(.28,.85)*np.exp(-np.arange(length)/30)+noise*.12
        z[start:start+length,channel]+=noise
    for i in range(gaps):
        start=g.integers(950)
        z[start:start+g.integers(30,105),g.choice(12,size,replace=False)]=np.nan
    return z,h,r,y,d
