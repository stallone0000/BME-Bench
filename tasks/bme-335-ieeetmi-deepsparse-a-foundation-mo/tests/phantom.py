import numpy as np
from scipy.ndimage import gaussian_filter, shift
from system_cbct import Scan, Model_mv, embed

# count, flux/1e3, wobble, faults, branch radius, focus size, arc, magnification adjustment
PROTOCOLS = [
    (6, 100, 1.2, 2, .76, 1.45, 1., .98),
    (8,  58, 1.0, 3, .98, 1.28, .92, .94),
    (10, 82, 1.6, 4, .70, 1.12, .84, .93),
    (6, 135,  .8, 4, .85, 1.05, .85, 1.02),
    (8, 125, 1.5, 1, .68, 1.30, .96, 1.04),
    (10, 52,  .9, 3, .97, 1.50, .88, .99),
    (6,  72, 1.4, 1, .90, 1.47, .94, .93),
    (8,  95,  .7, 5, .87, 1.21, .85, 1.05),
    (10,110, 1.2, 4, .75, 1.31, 1., 1.02),
    (6, 120, 1.5, 3, .73, 1.26, .90, .95),
    (8,  63, 1.6, 2, .85, 1.05, .99, .98),
    (10, 75, 1.0, 5, .81, 1.41, .93, .96),
]


def project(scan, volume):
    d = scan.ref.shape[-1]
    p = (scan.coordinates()+1)*((d-1)/2)
    ij = np.floor(p).astype(int)
    f = p-ij
    values = volume.ravel()*scan.spacing
    out = np.zeros((len(p), d*d))
    for u in range(2):
        for v in range(2):
            i, j = (ij+[u,v]).transpose(2,0,1)
            ok = (i>=0)&(i<d)&(j>=0)&(j<d)
            w = (f[:,:,0] if u else 1-f[:,:,0])*(f[:,:,1] if v else 1-f[:,:,1])
            for k in range(len(p)):
                mask = ok[k]
                out[k] += np.bincount((d*i[k]+j[k])[mask], (w[k]*values)[mask], minlength=d*d)
    return out.reshape(-1,d,d)


def anatomy(rng, n, radius, size, protocol):
    grid = np.moveaxis(np.indices((n,)*3),0,-1)-(n-1)/2
    x,y,z = grid.T
    def length(q):
        return np.sqrt((q*q).sum(-1))
    skin = length(grid/[9.35,8.85,10.8])
    tissue = .018 + gaussian_filter(rng.normal(0,.004,skin.shape),1.1)
    tissue += .009*(skin>.89)
    for sign in (-1,1):
        r = length((grid-[sign*4,1.6,0])/[2.3,3.1,8])
        tissue[r<1] *= (.4 if protocol%3==0 else .87)
        tissue[(r>.84)&(r<1)] += .009
    spine = length((grid-[0,-5,0])/[2,1.6,12])
    tissue[spine<1] += .019
    if protocol%4 == 2:
        tissue[length(grid-[.7,-5,0])<1.35] += .058
    tissue = gaussian_filter(np.where(skin<=1,tissue,0),.47)
    # Branching vascular trees with changing direction and calibre
    perm = np.eye(3)[rng.permutation(3)]
    rot = rng.uniform(-.65,.65)
    c,s = np.cos(rot),np.sin(rot)
    q = grid @ perm @ [[c,s,0],[-s,c,0],[0,0,1]]
    field = np.zeros_like(skin)
    def tube(a,b,r,v):
        delta = b-a
        t = np.clip(((q-a)*delta).sum(-1)/(delta@delta),0,1)
        dist = length(q-a-t[...,None]*delta)
        np.maximum(field, v*np.clip(.5+(r-dist)*2.8,0,1),out=field)
    root = rng.uniform(-1,1,3)
    start = root+[.3,-.4,-6.4]
    tube(start,root,1.22*radius,.014)
    for sign in [-1,1]:
        mid = root + [sign*2.6,rng.uniform(-1,1),2.1]
        tube(root,mid,radius,.013)
        for j in [-1,1]:
            tip = mid + [sign*rng.uniform(.4,2),j*rng.uniform(1.8,3.4),rng.uniform(1,3)]
            tube(mid,tip,.82*radius,rng.uniform(.010,.015))
    for sign in [-1,1]:
        loc = [sign*rng.uniform(2.5,4.5),rng.uniform(-3,3),rng.uniform(-4,-1)]
        dist = length((q-loc)/rng.uniform(.87,1.16,3))
        field += rng.uniform(.007,.012)*np.clip(.5+2*(size-dist),0,1)
    return tissue, gaussian_filter(field,rng.uniform(.52,.66),mode='constant')


def case(seed, k, rep):
    m,flux,wobble,faults,r,size,arc,scale = PROTOCOLS[k]
    rng = np.random.default_rng([seed,k,rep])
    n,d = 20,28
    b,x = anatomy(rng,n,r,size,k)
    theta = rng.uniform(0,np.pi) + np.pi*arc*(np.arange(m)+rng.uniform(-.12,.12,m))/m
    dso = rng.uniform(360,700)
    dsd = dso*rng.uniform(1.38,1.72)
    def make(angles):
        z = np.zeros((len(angles),d,d))
        return Scan(z,z.copy(),flux*1000*rng.uniform(.8,1.2,len(z)),angles,
                    n,4.,4*dsd/dso*scale,dso,dsd)
    scan = make(theta)
    scan.ref = project(scan,b)
    clean = project(scan,x)
    u,v = np.mgrid[-1:1:complex(d),-1:1:complex(d)]
    for j,raw in enumerate(scan.ref+clean):
        drift = wobble*rng.uniform(-1,1,2)
        warped = shift(raw,drift,order=1,mode='grid-constant')
        y = warped*(rng.uniform(.92,1.08)-rng.uniform(0,.045)*warped)
        y += rng.uniform(-.02,.02) + u*rng.uniform(-.02,.02) + v*rng.uniform(-.02,.02)
        counts = rng.poisson(scan.flux[j]*np.exp(-y))+rng.normal(0,10,y.shape)
        scan.log[j] = np.log(scan.flux[j]/np.maximum(counts,1))
        for _ in range(faults):
            a,h = rng.integers(4,d-4,2)
            scan.log[j,a:a+2,h:h+2] += rng.uniform(.06,.19)*rng.choice([-1,1])
    dense = make(np.pi*(np.arange(24)+.5)/24)
    return scan, clean, x, dense


def metrics(clean, truth, dense, views, volume):
    def norm(x):
        return np.sqrt((x*x).sum())
    def edges(x):
        return np.concatenate([np.diff(x,axis=i).ravel() for i in range(3)])
    model = Model_mv()
    def response(x):
        return embed(model, dense, project(dense,x)).astype(float)
    t = response(truth)
    return np.array([norm(views-clean)/norm(clean), norm(volume-truth)/norm(truth),
                     norm(edges(volume-truth))/norm(edges(truth)),
                     norm(volume[truth < .0003])/norm(truth),norm(response(volume)-t)/norm(t)])
