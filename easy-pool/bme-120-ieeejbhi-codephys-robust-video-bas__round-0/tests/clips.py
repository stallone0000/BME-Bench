import numpy as np

names = ('respiration','slow','rapid','chirp','persistence','mixed_light',
         'color_motion','reference_shadow','glare','weak_tiles','dropout','combined')
t = np.arange(300)/30
r,c = np.mgrid[-1:1:8j,-1:1:8j]
basis = np.stack([r*0+1,r,c,r*c,r*r,c*c])

def target(k,b,attempt):
    g = np.random.default_rng([93761,k,b,attempt])
    f = g.uniform(*{1:(.82,1.05),2:(2.12,2.59)}.get(k,(1.1,1.96)))
    a = 2*np.pi*t
    u,v,w = g.uniform(0,2*np.pi,3)
    resp = .24*a+u
    phase = f*a+v+(.75 if k==3 else .22)*np.sin(.14*a+w)+.08*np.cos(resp)
    p = (1+(.115 if k==0 else .055)*np.sin(resp))*(
        np.sin(phase)+g.uniform(.12,.23)*np.sin(2*phase+w)+.049*np.cos(3*phase+u))
    return (p-p.mean())/p.std()

def expose(k,b,p):
    g = np.random.default_rng([12289,k,b])
    def osc(lo=.7,hi=2.6,n=1):
        return np.sin(2*np.pi*t[:,None]*g.uniform(lo,hi,n)+g.uniform(0,6.28,n))
    ref = np.zeros((8,8),bool)
    for i,j in np.ndindex(4,4):
        ref[2*i+g.integers(2),2*j+g.integers(2)] = True
    G = g.uniform(4,8,(8,8)) + .9*r-.5*c
    if k==9:
        G[2:4,1:6] = g.uniform(.02,.55,(2,5))
        G[6] += 1.6
    G[ref]=0
    s = np.array([g.uniform(.22,.4),1.,g.uniform(.33,.54)])
    lag = (.15+.07*osc(.13,.29).ravel())
    if k in (4,11): lag += .29
    if b==0 and k<4: lag *= 0
    lag[0]=0
    light = (osc(n=6)*[2,1,1,1,.8,.8])@basis.reshape(6,-1)
    light *= 3 if k==5 else 1
    drift = 1.2*osc(.04,.16,64)
    color = (osc(n=64)+.55*osc()@g.normal(size=(1,64)))
    color *= 5 if k in (6,11) else 2.6
    blood = p[:,None]*G.ravel()+light+drift+color*g.uniform(-.94,.94,64)
    neutral = 19*osc()+5*osc(n=64)
    D = neutral[...,None]+blood[...,None]*s+color[...,None]*[1,0,-1]
    for i in range(1,300):
        D[i] += lag[i]*(D[i-1]-D[i])
    I = g.uniform(.42,.82,(64,3))*np.exp(-D/1000)
    if k in (7,8,11):
        for h in range(4):
            candidates = np.flatnonzero(ref if k==7 else ~ref)
            z = g.choice(candidates)
            idx = [z,z+1 if z%8<7 else z-1]
            start = 20+65*h+b
            alpha = (.04+.78*np.hanning(24))[:,None,None]
            part = I[start:start+24,idx]
            I[start:start+24,idx] = part+alpha*((1.37 if k==8 else [.15,.23,.31])-part)
    I += g.normal(size=I.shape)*np.sqrt(I)*(.00018 if k==11 else .000085)
    rgb = (np.clip(np.rint(I*4095),1,4095)/4095).astype('f')
    if k in (10,11):
        for i in (52,141,235):
            rgb[i+b:i+b+(4 if k==10 else 2)] = np.nan
    return (rgb.reshape(300,8,8,3),ref,s,lag),G
