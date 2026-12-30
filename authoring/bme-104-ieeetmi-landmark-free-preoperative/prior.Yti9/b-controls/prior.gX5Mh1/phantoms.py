import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter, binary_dilation, binary_erosion
from numpy.linalg import norm

# Depth noise, descriptor noise, aliases, tilt, tool count, contact strength, bias, segmentation.
REGIMES = [
    ('oblique',      .85, .118,.21, 39,1,.84,.18, 0),
    ('dropout',     1.15, .133,.23,-22,2,.86,.24,-1),
    ('compression',  .77, .121,.22, 17,1,1.25,.21,0),
    ('haze',        1.60, .126,.18,-17,1,.88,.33, 1),
    ('repetition',  1.05, .135,.39, 18,1,.82,.20,0),
    ('scope_roll',   .88, .126,.28,-28,1,1.08,.18,0),
    ('capsule',     1.12, .110,.23, 25,2,1.05,.29,1),
    ('left_crop',    .81, .121,.25,-32,2,.98,.21,0),
    ('glare',       1.43, .135,.25, 16,2,.89,.28,-1),
    ('deep_flex',   1.02, .119,.22,-23,1,1.14,.23,0),
    ('cross_tools',  .95, .136,.26, 27,3,1.01,.21,0),
    ('drift',       1.30, .118,.25,-18,1,1.09,.47,0),
]


def unit(x):
    return x / norm(x,axis=-1,keepdims=True)


def render(p, faces, k, shape):
    # Project triangles and enumerate integer centers in their bounding boxes.
    h,w = shape
    xy = (p @ k.T)[:,:2] / p[:,2,None]
    tri = xy[faces]
    lo = np.maximum(np.ceil(tri.min(1)).astype(int),0)
    hi = np.minimum(np.floor(tri.max(1)).astype(int),[w-1,h-1])
    sizes = np.maximum(0,hi-lo+1)
    counts = sizes.prod(1)
    ids = np.repeat(np.arange(len(tri)),counts)
    pos = np.arange(len(ids)) - (counts.cumsum()-counts)[ids]
    u = pos%sizes[ids,0]+lo[ids,0]
    v = pos//sizes[ids,0]+lo[ids,1]
    a,b,c = tri.transpose(1,0,2)
    e,g = b-a,c-a
    den = e[:,0]*g[:,1]-e[:,1]*g[:,0]
    dx,dy = u-a[ids,0], v-a[ids,1]
    with np.errstate(all='ignore'):
        b1 = (dx*g[ids,1]-dy*g[ids,0])/den[ids]
        b2 = (dy*e[ids,0]-dx*e[ids,1])/den[ids]
    keep = (b1>=-1e-10)&(b2>=-1e-10)&(b1+b2<=1+1e-10)
    q = (v*w+u)[keep]
    ids = ids[keep]
    bc = np.stack([1-b1-b2,b1,b2],1)[keep]/p[faces[ids],2]
    z = 1/bc.sum(1)
    order = np.lexsort((ids,z,q))
    first = order[np.r_[True,np.diff(q[order])!=0]] if len(q) else order
    d = np.zeros(h*w)
    d[q[first]] = z[first]
    return d.reshape(shape),faces[ids[first]],bc[first]*z[first,None]


def anatomy(rng,n):
    i = np.arange(n)
    z = (2*i+1)/n-1
    a = 2.3999632297*i
    sphere = unit(np.c_[np.cos(a)*np.sqrt(1-z*z), np.sin(a)*np.sqrt(1-z*z), z]
                  + rng.normal(0,.006,(n,3)))
    f = ConvexHull(sphere).simplices.astype(np.int64)
    x,y,z = sphere.T
    notch = np.exp(-((x-.18)/.135)**2)*np.maximum(y,0)**2
    ridge = np.exp(-((y-.37)/.23)**2)
    V = np.c_[x+.09*y*z, y*(1-.26*x)-.24*notch+.13*x*x,
              z*(1-.31*x-.18*y)-.2*x*x+.19*x*y+.10*ridge+.15*notch]
    V *= rng.uniform([80,51,32],[104,66,42])
    V -= V.mean(0)
    # Differential mode fields in CT coordinates, with rigid components removed.
    def centered(b):
        b = b-b.mean(0)
        inertia = (V*V).sum()*np.eye(3)-V.T@V
        return b - np.cross(np.linalg.solve(inertia,np.cross(V,b).sum(0)),V)
    bulk = [np.c_[3*x,-1.7*y,-.65*z],np.c_[.4*x,3*y,-2*z],
            np.c_[2*y,2*x,5*x*y],np.c_[2*z,1.7*y,9*x*x],
            np.c_[x*y,2*z,7*y*y],np.c_[3*y*z,2*x*z,6*x*y]]
    gate = .74-.2*z+.04*y
    local = []
    for j in range(16):
        center = V[np.argmin(norm(sphere-unit(rng.normal(size=3)*[1,1,.6]-[0,0,.95]),axis=1))]
        radius = rng.uniform(14,28)
        direction = unit(rng.normal(size=3)*[.45,.45,.22]+[0,0,1])
        displacement = np.exp(-.5*(norm(V-center,axis=1)/radius)**2)[:,None]*direction*5.5
        local.append(centered(displacement*gate[:,None])/gate[:,None])
    return V, f, np.stack(list(map(centered,bulk)),2), np.stack(local,2), gate


def case(i,j):
    name,noise,feature,alias,tilt,tools,contact,bias,seg = REGIMES[i]
    rng = np.random.default_rng(710518+2219*i+37*j)
    n = (1088,1344,1536)[j]
    v,f,b,l,g = anatomy(rng,n)
    bulk = rng.uniform(-1.35,1.35,b.shape[2])
    if name=='deep_flex':
        bulk[3:5] = [1.66,-1.5]
    weights = np.zeros(l.shape[2])
    weights[rng.choice(len(weights),4,replace=False)] = rng.uniform(.83,1.52,4)*[1,-1,1,1]*contact
    move = b@bulk+g[:,None]*(l@weights)
    # Field mismatch represents unmodeled residual tissue motion.
    move += np.sin(v@rng.normal(0,.031,(3,4))) @ rng.normal(0,.18,(4,3))
    while True:
        a,c,d = v[f].transpose(1,0,2)
        a1,c1,d1 = (v+move)[f].transpose(1,0,2)
        ratios = norm(c1-a1,axis=1)/norm(c-a,axis=1)
        if np.min(ratios)>.64 and np.max(ratios)<1.42 and np.min((unit(np.cross(c-a,d-a))*unit(np.cross(c1-a1,d1-a1))).sum(1))>.65:
            break
        move *= .92
    r = Rotation.from_euler('xyz',[rng.uniform(-28,28),tilt+rng.uniform(-6,6),
                                    rng.uniform(75,130) if name=='scope_roll' else rng.uniform(-42,42)],degrees=True).as_matrix()
    t = rng.uniform([-19,-13,187],[19,13,244])
    if name=='left_crop':
        t[0] = -38
    p = (v+move)@r.T+t
    h,w = 132,180
    fx = rng.uniform(162,203)
    k = np.array([[fx,0,89+rng.uniform(-5,5)],[0,fx*rng.uniform(.98,1.02),65+rng.uniform(-4,4)],[0,0,1]])
    clean,tri,bc = render(p,f,k,(h,w))
    y,x = np.indices((h,w))
    mask = clean>0
    occl = np.zeros_like(mask)
    for tool in range(tools):
        phi = rng.uniform(-1.5,1.5)
        dx,dy = x-rng.uniform(64,116),y-rng.uniform(52,80)
        occl |= (abs(dx*np.cos(phi)+dy*np.sin(phi)) < rng.uniform(4,10)) & (dy*np.cos(phi)-dx*np.sin(phi)<17)
    observed = (binary_dilation(mask) if seg>0 else binary_erosion(mask) if seg<0 else mask) & ~occl
    valid = mask & observed & (rng.random((h,w)) > (.44 if name=='dropout' else .09))
    smooth = gaussian_filter(rng.normal(size=(h,w)),6)
    z = clean + rng.normal(0,noise,(h,w)) + bias*smooth/smooth.std()
    bad = rng.random((h,w)) < .055
    for _ in range(5 if name=='glare' else 2):
        bad |= (x-rng.uniform(40,140))**2+(y-rng.uniform(35,95))**2 < rng.uniform(4,11)**2
    z[bad] += rng.uniform(-24,18,bad.sum())
    scale = rng.uniform(.76,1.31)
    depth = np.where(valid,z/scale,0.)
    sample = rng.choice(valid.sum(),min(800,valid.sum()),replace=False)
    ix = np.flatnonzero(valid[mask])[sample]
    # Dense geometric embeddings with local correlation, feature aliases and decorrelation.
    nb = cKDTree(v).query(v,k=7)[1]
    base = rng.normal(size=(n,32))
    src = unit(base+.64*base[nb[:,1:]].mean(1))
    dst = unit((src[tri[ix]] * bc[ix,:,None]).sum(1))
    alt = rng.choice(n,len(ix))
    corrupt = rng.random(len(ix)) < alias
    dst[corrupt] = unit(.24*dst[corrupt]+src[alt[corrupt]])
    dst = unit(dst+rng.normal(0,feature,dst.shape))
    raw = dict(V=v,F=f,K=k,depth=depth,mask=observed,sample=sample,src=src,dst=dst,bulk=b,local=l,gate=g)
    return raw,(r,t,p,clean,scale)
