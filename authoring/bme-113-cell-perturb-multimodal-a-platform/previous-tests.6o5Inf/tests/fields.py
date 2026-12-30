"""Independent optical simulations for the held-out evaluation."""
import numpy as np
from itertools import combinations

# z, y, x, number, paired fraction, lateral/axial width, photon scale,
# pedestal, gain variation, max bleed, bit loss, affine scale, fiducial loss, clutter
CASES = [
(4,112,128,460,.22,1.18,.54,129,31,.25,.09,.045,.86,.13,.42),
(5,128,120,610,.32,1.35,.64,112,38,.28,.10,.055,.62,.16,.28),
(4,120,136,540,.18,1.09,.51, 85,52,.24,.11,.050,1.2,.12,.31),
(5,112,136,590,.29,1.26,.58,139,28,.48,.18,.070,.94,.19,.45),
(4,128,128,680,.34,1.34,.59,127,36,.34,.10,.042,.77,.14,.50),
(5,136,112,495,.19,1.46,.69,111,39,.26,.16,.065,1.1,.20,.46),
(4,112,144,580,.28,1.11,.55,130,43,.44,.14,.085,1.3,.12,.35),
(5,128,128,710,.33,1.21,.49,121,34,.34,.13,.048,1.0,.26,.58),
(4,120,128,515,.24,1.39,.68, 96,49,.32,.12,.041,.57,.21,.30),
(5,120,136,640,.26,1.24,.56,107,41,.25,.19,.075,1.4,.19,.61),
(4,136,120,625,.33,1.32,.57,143,33,.49,.14,.061,1.1,.24,.52),
(5,128,144,720,.30,1.16,.62, 99,46,.38,.13,.050,1.2,.20,.43),
]


def panel(r):
    triples = set()
    rows = []
    for bits in r.permutation(list(combinations(range(21), 4))):
        subsets = set(combinations(bits, 3))
        if not triples.intersection(subsets):
            triples.update(subsets)
            rows.append(bits)
        if len(rows) == 234:
            break
    assert len(rows) == 234
    return np.eye(21, dtype='f')[rows].sum(1)


def move(q, a, h, w):
    return q + a[:,0] + (2*q/[h-1, w-1]-1) @ a[:,1:].T


def render(h, w, centers, weights, sigma):
    # Directly sample the continuous Gaussian at detector pixel centres.
    d = np.arange(-6,7)
    y, x = centers.T
    iy = np.rint(y).astype(int)[:,None]+d
    ix = np.rint(x).astype(int)[:,None]+d
    value = weights[:,None,None]*np.exp(-.5*(((iy-y[:,None])[:,:,None]/sigma)**2+
                                             ((ix-x[:,None])[:,None,:]/sigma)**2))
    flat = ((iy+10)[:,:,None]*(w+20)+(ix+10)[:,None,:]).ravel()
    return np.bincount(flat, value.ravel(), minlength=(h+20)*(w+20)).reshape(h+20,w+20)[10:-10,10:-10]


def check_envelope(bits, active_codes, n, level, loss, clutter):
    """Reject out-of-contract fixtures before rendering, including chance triples."""
    if not (85 <= level <= 145 and .04 <= loss <= .085 and .28 <= clutter <= .61):
        raise ValueError("Acquisition parameters outside published ranges")
    remaining = bits[:n].sum(axis=1)
    single = np.count_nonzero(remaining == 3)
    multiple = np.count_nonzero(remaining <= 2)
    debris = bits[n:]
    triples = debris[debris.sum(axis=1) == 3]
    compatible = np.count_nonzero((triples @ active_codes.T == 3).any(axis=1))
    if not (.10*n <= single <= .30*n and multiple <= .05*n
            and compatible <= min(.021*n, .12*single)):
        raise ValueError("Dropout or compatible debris outside published bounds")


def field(i):
    r = np.random.default_rng(342517+709*i)
    z,h,w,n,pair,s,t,level,bg,spread,bleed,loss,drift,fdrop,clutter = CASES[i]
    code = panel(r)
    y,x = np.indices((h,w))
    a = r.uniform(-drift,drift,(7,2,3))
    a[:,:,0] = r.uniform(-3.6,3.6,(7,2))
    a[0] = 0
    points = r.uniform(8, [h-8,w-8], (92,2))
    light = r.uniform(130,390,len(points))
    fid = []
    for j in range(7):
        ok = r.random(len(points)) > (fdrop if j else 0)
        centers = np.vstack([move(points[ok],a[j],h,w),r.uniform(5,[h-5,w-5],(13,2))])
        weights = np.r_[light[ok]*r.uniform(.72,1.22,sum(ok)), r.uniform(90,350,13)]
        frame = render(h,w,centers,weights,1.28) + bg*(1+.26*np.cos(.05*y+.04*x+j))
        fid.append(r.poisson(frame).astype('f'))
    # A cropped group of cells with irregular and depth-dependent interfaces.
    sites = r.uniform(0,[h,w],(9,2))
    slope = r.normal(0,1.6,sites.shape)
    mask = []
    for k in range(z):
        d2 = np.stack([(y-cy)**2+(x-cx)**2 for cy,cx in sites+slope*(k-z/2)])
        label = d2.argmin(0)+1
        label[(x<5)|(x>w-6)|(y<5)|(y>h-6)] = 0
        mask.append(label)
    mask = np.array(mask, dtype='i')
    m = int(n*clutter)
    q = r.uniform([.09,9,9],[z-1.09,h-10,w-10],(n+m,3))
    count = int(n*pair)
    angle = r.uniform(0,2*np.pi,count)
    delta = r.uniform(.65,2.8,count)
    q[:count] = q[count:2*count] + np.c_[r.normal(0,.27,count),delta*np.sin(angle),delta*np.cos(angle)]
    q[:,0] = q[:,0].clip(.06,z-1.06)
    cells = mask[tuple(np.floor(q[:n]+.5).astype(int).T)]
    rates = r.lognormal(0,1,(9,209))
    ids = np.array([r.choice(209,p=row/row.sum()) for row in rates[cells-1]])
    amp = level * np.clip(r.lognormal(0,.42,n+m),.37,2.7)
    bits = np.zeros((n+m,21))
    bits[:n] = code[ids]*(r.random((n,21))>=loss)
    for row in bits[n:]:
        row[r.choice(21,r.choice([1,2,3],p=[.54,.42,.04]),replace=False)] = 1
    check_envelope(bits, code[:209], n, level, loss, clutter)
    strengths = bits*amp[:,None]*r.lognormal(0,.135,bits.shape)
    gains = r.uniform(1-spread,1+spread,21)
    mixing = r.uniform(.015,bleed,(3,3))
    np.fill_diagonal(mixing,1)
    strengths = ((strengths*gains).reshape(-1,7,3)@mixing.T).reshape(-1,21)
    noise = r.uniform(2.1,4.2)
    data = np.empty((z,21,h,w),'f')
    for b in range(21):
        active = strengths[:,b]>0
        centers = move(q[active,1:],a[b//3],h,w)
        base = bg*r.uniform(.72,1.25)*(1+.18*np.sin(.08*y+r.random()*6)+.17*np.cos(.06*x+r.random()*6))
        for k in range(z):
            weight = strengths[active,b]*np.exp(-.5*((k-q[active,0])/t)**2)
            mean = base+render(h,w,centers,weight,s)
            data[k,b] = r.poisson(mean)+r.normal(0,noise,(h,w))
    inputs = (data,np.array(fid),code,209,np.array([t,s,s]),gains,mixing,noise,mask)
    truth = (a,q[:n],ids,amp[:n],cells)
    return inputs, truth
