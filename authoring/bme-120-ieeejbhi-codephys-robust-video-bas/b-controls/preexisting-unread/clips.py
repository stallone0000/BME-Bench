"""Pressure-modulated reflectance phantom. The private seed covers all random inputs."""
import numpy as np

names = ('ventilation','slew','focus','color_motion','pad_shadow','combined')
runs = 6
t = np.arange(300)/30
r,c = np.mgrid[-1:1:8j,-1:1:8j]
basis = np.stack([r*0+1,r,c,r*c,r*r,c*c]).reshape(6,64)
edges = np.diff(np.eye(8),axis=0)
lap = np.kron(edges.T@edges,np.eye(8)) + np.kron(np.eye(8),edges.T@edges)

def cycle(seed,k,b):
    g = np.random.default_rng([seed,k,b])
    def osc(lo=.7,hi=2.6,n=1):
        return np.sin(2*np.pi*t[:,None]*g.uniform(lo,hi,n)+g.uniform(0,6.28,n))
    ref = np.zeros((8,8),bool)
    for i,j in np.ndindex(4,4):
        ref[2*i+g.integers(2),2*j+g.integers(2)] = True
    B = g.uniform(5,8,(8,8))+.7*r-.55*c
    L = B*g.uniform(.44,.77,(8,8))
    F = 1-np.exp(-1/g.uniform(.65,2.3,(8,8)))
    maps = np.array([B,L,12*F])
    maps[:,ref] = 0
    skin = (~ref).ravel()
    q = np.zeros(64)
    f = g.uniform(*[(.95,1.28),(1.3,1.82),(1.85,2.34)][b%3])
    u,v,w,h = g.uniform(0,2*np.pi,4)
    second = g.uniform(.11,.225)
    for e in range(3):
        a = 2*np.pi*(t+10*e)
        resp = .24*a+u
        angle = f*a+v+(.74 if k==1 else .35)*np.sin(.133*a+w)+.08*np.cos(resp)
        p = (1+(.14 if k==0 else .065)*np.sin(resp))*(
            np.sin(angle)+second*np.sin(2*angle+w)+.055*np.cos(3*angle+h))
        p = (p-p.mean())/p.std()
        command = np.zeros(300)
        if e==1:
            command[g.integers(32,75):] = 1
        elif e==2:
            command[:g.integers(7,28)] = 1
            command[g.integers(88,115):g.integers(142,169)] = 1
            command[g.integers(218,240):g.integers(258,276)] = 1
        hold = .32+.18*command+.065*osc(.09,.27).ravel()
        lag = .22+.09*osc(.13,.29).ravel()
        if k in (1,5): lag += .20
        hold[0]=lag[0]=0
        ac = np.empty((300,64))
        vasc = 0
        for j in range(300):
            q = command[j]+(q-command[j])*(np.exp(-1/6) if command[j] else (1-F.ravel())**(1/30))
            vasc = hold[j]*vasc+(1-hold[j])*p[j]
            ac[j] = skin*((B.ravel()*(1-q)+L.ravel()*q)*vasc-32*q)
        s = np.array([g.uniform(.22,.4),1.,g.uniform(.33,.54)])
        light = (osc(n=6)*[3,2,2,1.5,1,1])@basis
        if k in (2,4): light *= 1.8
        drift = g.uniform(.5,1.45,64)*osc(.04,.155,64)
        color = (osc(n=64)+.58*osc()@g.normal(size=(1,64)))*(4.6 if k in (3,5) else 2.8)
        blood = ac+light+drift+color*g.uniform(-.95,.95,64)
        neutral = 19*osc()+5*osc(n=64)
        D = neutral[...,None]+blood[...,None]*s+color[...,None]*[1,0,-1]
        for j in range(1,300):
            D[j] += lag[j]*(D[j-1]-D[j])
        I = g.uniform(.41,.82,(64,3))*np.exp(-D/1000)
        for m in range(5 if k in (4,5) else 3):
            candidates = np.flatnonzero(ref if k==4 else ~ref)
            z = g.choice(candidates)
            idx = [z,z+1 if z%8<7 else z-1]
            start = 55*m+g.integers(3,35)
            alpha = (.035+.75*np.hanning(22))[:,None,None]
            part = I[start:start+22,idx]
            I[start:start+22,idx] = part+alpha*((1.13 if m%2 else [.15,.23,.31])-part)
        blur = (.069 if k in (2,5) else .044)+.019*osc(.07,.32).ravel()
        I -= blur[:,None,None]*(lap@I)
        I += g.normal(size=I.shape)*np.sqrt(I)*(.000155 if k==5 else .00010)
        rgb = (np.clip(np.rint(I*4095),1,4095)/4095).astype('f')
        for j in range(4 if k==5 else 2):
            start = 68*j+g.integers(10,61)
            rgb[start:start+g.integers(2,6)] = np.nan
        yield (rgb.reshape(300,8,8,3),ref,s,lag,command,hold,blur),p,maps[e],ac
