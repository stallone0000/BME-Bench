import numpy as np

# fields, aperture, fractions, Gy per fraction, scatter modes, shift, organ offset
REGIMES = {
    'opposed': (3, 5, 6, 2, 4., 4, .075, 1.05),
    'drift': (4, 5, 7, 6, 2., 6, .17, 1.25),
    'outage': (5, 5, 5, 5, 3., 5, .10, .95),
    'abutting': (4, 6, 6, 4, 5., 7, .09, .70),
    'elongated': (4, 8, 5, 7, 1.8, 6, .12, 1.15),
    'alternating': (6, 5, 6, 8, 2.5, 8, .13, .90),
}


def course(name, rep):
    rng = np.random.default_rng(92731 + 19*list(REGIMES).index(name) + rep)
    b,h,w,F,u,r,shift,offset = REGIMES[name]
    n = b*h*w
    region = np.repeat(np.arange(4), [n//2, 61+rep*17, 89, 144])
    rng.shuffle(region)
    m = len(region)
    cc = rng.lognormal(-2, .65, m)
    p = rng.normal(size=(m,3))
    p /= np.linalg.norm(p,axis=1)[:,None]
    p *= rng.random((m,1))**(1/3)
    p *= np.array([[1,.80,.92],[.45,.68,.71],[.64,.42,.60],[1.7,1.7,1.6]])[region]
    p += np.array([[0,0,0],[offset,.28,.12],[-.4,-offset,-.12],[0,0,0]])[region]
    xyz = p * [19,19,32 if name=='elongated' else 18]
    # Primary pencil beams, truncated at the four nearest beamlets per view.
    i,l = np.indices((h,w)).reshape(2,-1)
    core = np.zeros((m,b,h*w))
    for j,angle in enumerate(np.arange(b)*2*np.pi/b + .31*rep):
        x,y,z = p.T
        col = (w-1)*(.5+.36*(x*np.cos(angle)+y*np.sin(angle)))
        row = (h-1)*(.5+.37*z)
        dist = (l-col[:,None])**2 + (i-row[:,None])**2
        ix = dist.argsort(axis=1)[:,:4]
        weights = np.exp(-.78*np.take_along_axis(dist,ix,axis=1))
        weights = .12 + .52*weights/weights.sum(axis=1,keepdims=True)
        gain = np.exp(.12*(y*np.cos(angle)-x*np.sin(angle)))
        gain *= 1+.32*(region==1)*np.cos(angle)-.32*(region==2)*np.cos(angle)
        np.put_along_axis(core[:,j],ix,weights*gain[:,None],axis=1)
    scatter = rng.uniform(.06,1,(m,r)) @ rng.uniform(.06,1,(r,n))
    scatter *= (.31*b/scatter.sum(1))[:,None]
    A = core.reshape(m,n) + scatter*rng.uniform(.915,1.085,(m,n))
    ideal = np.tile(.54+.093*np.cos(3*(l/(w-1)-.5))+.045*i/(h-1),b)
    level = np.array([1,.49,.51,.425])[region]*rng.uniform(.96,1.04,m)
    level[region==0] = 1 + .32*(level[region==0]-1)
    A *= (level/(A@ideal))[:,None]
    windows = rng.uniform(.77,.98,(F,b))
    windows[np.arange(F),np.arange(F)%b] = .53
    if name=='outage':
        windows[2:4,:2] = .34
    if name=='alternating':
        windows[np.arange(F),np.arange(F)%b] = .84
        windows[(np.indices((F,b)).sum(0)+rep)%2==0] = .49
    case = dict(shape=(b,h,w), region=region, xyz=xyz, cc=cc, fractions=F,
                rx=F*u, cap=.91*u, windows=windows, rank=r, threshold_perc=10.,
                max_gy=F*u*np.array([1.10,.67,.68,.62]),
                mean_gy=F*u*np.array([.515,.535]), ab=np.array([2.,3.5]),
                hot=np.array([.434,.48]))
    transfers = []
    for t in range(F):
        T = np.zeros((n,n))
        for j in range(b):
            gain = rng.uniform(.94,1.09)
            if name=='outage' and j==2 and t==2:
                gain = .7
            if name=='alternating':
                gain = 1.2 if (t+j+rep)%2==0 else .90
            dx,dy = shift*rng.uniform(-1,1,2)
            if name=='drift':
                dx = shift*(2*t/(F-1)-1)*(-1)**rep
            base = j*h*w
            for a in (0,1):
                for c in (0,1):
                    dest = (i+a*int(np.sign(dy))).clip(0,h-1)*w+(l+c*int(np.sign(dx))).clip(0,w-1)
                    T[base+dest,base+i*w+l] += gain*abs(a-1+abs(dy))*abs(c-1+abs(dx))
        transfers.append(T)
    return case,A,transfers
