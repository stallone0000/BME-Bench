import numpy as np

# family, support, RMS, peak displacement, forced pairs, artifact count
profiles = [
 ('sparse_reference',5,6,5,28,52),
 ('sparse_reference',6,7,6,34,65),
 ('common_motion',12,7,14,32,48),
 ('common_motion',10,6,16,36,55),
 ('differential_motion',11,7,11,32,68),
 ('differential_motion',10,6,13,38,63),
 ('collisions',12,7,7,72,42),
 ('collisions',15,6,9,80,45),
 ('transients',10,7,6,40,170),
 ('transients',11,6,8,38,190),
 ('noise_shift',14,8,6,34,62),
 ('noise_shift',15,8,5,39,67),
]

def recording(i):
    family,s,sigma,motion,pairs,art = profiles[i]
    r = np.random.default_rng(927541+179*i)
    n = 128000 if i%2 else 112000
    geo = np.array([(x,z) for z in range(0,128,16) for x in (-10,10)],'f')
    sites = np.array([(-14,11),(15,22),(-13,49),(14,63),(-14,90),(13,104)])[r.permutation(6)] + r.uniform(-3,3,(6,2))
    radius = r.uniform(14,20,6)
    amp = r.uniform(104,143,6)
    width = r.uniform(2.1,3.2,6)
    offset = r.uniform(-5,5,(6,2))
    delay = r.uniform(6,9,6)
    def spike(u,d=0,j=0):
        xy = geo-sites[u]-[0,d]
        t = np.arange(-48,48)[:,None]-j-.012*xy[:,1]
        def phase(pos,w,loc):
            field = (1+(loc**2).sum(1)/radius[u]**2)**(-.95)
            return field*np.exp(-.5*((t-pos)/w)**2)
        return amp[u]*(-phase(0,width[u],xy)+.31*phase(delay[u],4,xy-offset[u])+.14*phase(-6,3,xy+offset[u]))
    clean = np.stack([spike(u)[19:79] for u in range(6)])
    def noise(size):
        x = r.standard_normal((size,16))+.33*r.standard_normal((size,1))
        return sigma*(.60*x+.54*np.roll(x,1,axis=0)+.32*r.standard_normal(x.shape))
    bg = noise(128*96).reshape(128,96,16)
    refs = noise(6*s*96).reshape(6,s,96,16)
    for u in range(6):
        scales = r.normal(1,.075,s)
        for k in range(s):
            refs[u,k] += scales[k]*spike(u,0,r.uniform(-.48,.48))
            if k < s//5:
                refs[u,k] += np.roll(spike((u+r.integers(1,6))%6),r.integers(-13,14),0)
    rec = noise(n)
    if family=='noise_shift':
        rec *= np.linspace(.78,1.32,n)[:,None]
    truth = [(64,0),(n-65,5),(10027,1),(10059,1)]
    def legal(t,u):
        return all(v!=u or abs(t-b)>=32 for b,v in truth)
    for k in range(pairs):
        while True:
            u,v = r.choice(6,2,replace=False)
            t = r.integers(96,n-96)
            b = t+(0 if k%6==0 else 12 if k%6==1 else r.integers(-11,12))
            if legal(t,u) and legal(b,v):
                truth.extend([(t,u),(b,v)])
                break
    while len(truth)<360+20*(i%2):
        t,u=r.integers(70,n-70),r.integers(6)
        if legal(t,u):
            truth.append((t,u))
    for t,u in truth:
        f=t/n
        d=motion*np.sin(2*np.pi*f)
        if family=='differential_motion':
            d=motion*np.sin((2+u*.4)*np.pi*f)*(-1)**u
        scale=np.clip(r.normal(1,.12),.68,1.35)
        rec[t-48:t+48]+=scale*spike(u,d,r.uniform(-.5,.5))
    for k in range(art):
        t=r.integers(48,n-48)
        x=np.arange(-48,48)[:,None]
        shape=np.exp(-.5*(x/r.uniform(.7,4))**2)
        weights=r.normal(1,.14,16) if k%2 else np.eye(16)[r.integers(16)]
        rec[t-48:t+48]+=r.choice([-1,1])*r.uniform(40,145)*shape*weights
    return refs.astype('f'),bg.astype('f'),geo,clean,rec.astype('f'),np.array(sorted(truth))


def session(i):
    """Keep regression recordings, independently randomize reference order and identity."""
    refs,bg,geometry,target,trace,events = recording(i)
    rng = np.random.default_rng(892365+i)
    order = rng.permutation(6)
    refs = refs[order]
    for group in refs:
        rng.shuffle(group)
    events[:,1] = np.argsort(order)[events[:,1]]
    assert np.all(np.isfinite(trace)) and np.isfinite(refs).all()
    assert all(np.all(np.diff(events[events[:,1]==u,0]) >= 32) for u in range(6))
    return refs,bg,geometry,target[order],trace,events
