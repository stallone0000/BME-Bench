import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

SEED = 947263
STEPS = 7
names = ['roll','range','instrument','clipping','reversal','combined']
limits = np.array([[1.59, 1.657, 1.71], [0.111, 0.113, 0.116], [0.0845, 0.086, 0.088], [0.0825, 0.084, 0.0855], [0.355, 0.359, 0.365], [0.109, 0.117, 0.128]])
metrics = ['initial','material','bed','lift','strain','increment']
norm = lambda a: np.linalg.norm(a,axis=-1)
unit = lambda a: a/norm(a)[...,None]
center = lambda a: a-a.mean(0)
rms = lambda a: np.sqrt(np.mean(a*a))
yy,xx = np.indices((132,180))

def render(p,f,k):
    proj = p @ k.T
    uv = proj[:,:2]/proj[:,2:]
    tri = uv[f]
    lo = np.maximum(0,np.ceil(tri.min(1)-1e-7)).astype(int)
    hi = np.minimum([179,131],np.floor(tri.max(1)+1e-7)).astype(int)
    sizes = np.maximum(0,hi-lo+1)
    count = sizes.prod(1)
    fi = np.repeat(np.arange(len(f)),count)
    off = np.arange(len(fi))-(count.cumsum()-count)[fi]
    x,y = lo[fi].T
    x += off%sizes[fi,0]
    y += off//sizes[fi,0]
    a,b,c = tri.transpose(1,0,2)
    cross = lambda u,v: u[:,0]*v[:,1]-u[:,1]*v[:,0]
    det = cross(b-a,c-a)[fi]
    q = np.stack([x,y],1)-a[fi]
    with np.errstate(divide='ignore',invalid='ignore'):
        j = cross(q,(c-a)[fi])/det
        h = cross((b-a)[fi],q)/det
    w = np.stack([1-j-h,j,h],1)
    ok = (w>=-1e-10).all(1)
    pixel,fi = (180*y+x)[ok],fi[ok]
    w = w[ok]/p[f[fi],2]
    z = 1/w.sum(1)
    order = np.lexsort((z,pixel))
    take = order[np.r_[True,np.diff(pixel[order])!=0]] if len(order) else order
    return pixel[take],f[fi[take]],w[take]*z[take,None],z[take]

def interp(a,i,w):
    return np.einsum('ij,ij...->i...',w,a[i])

def lengths(p,edges):
    return norm(p[edges[:,0]]-p[edges[:,1]])

def geometry(v,p,f,r,edges):
    def face(y):
        a,b,c = y[f].transpose(1,0,2)
        n = np.cross(b-a,c-a)
        return unit(n),np.sum(n*(a-y.mean(0)),1)
    n,t = face(v)
    m,u = face(p)
    ratio = lengths(p,edges)/lengths(v,edges)
    return (p[:,2].min()>=105 and (ratio>=.52).all() and (ratio<=1.64).all()
            and (np.sum(m*(n@r.T),1)>=.59).all() and (u/t>=.32).all() and (u/t<=2.1).all())

def swept(v,f,start,end):
    # Centroid fan determinants along the linear warp are cubics. Bound all
    # four Bernstein coefficients to certify the entire interval.
    def det(a,b,c):
        return np.einsum('ij,ij->i',a,np.cross(b,c))
    den = det(*center(v)[f].transpose(1,0,2))
    a,b,c = center(start)[f].transpose(1,0,2)
    x,y,z = center(end)[f].transpose(1,0,2)
    controls = np.stack([det(a,b,c),(det(x,b,c)+det(a,y,c)+det(a,b,z))/3,
                         (det(a,y,z)+det(x,b,z)+det(x,y,c))/3,det(x,y,z)])/den
    return np.all((controls>=.32)&(controls<=2.1))

def reference(v,m,B,e,r,p,i,w,b):
    u = interp(p,i,w)
    axis = np.eye(3)
    cols = np.concatenate([interp(B[:,:,:22 if e<3 else 16],i,w),
        *[interp(fn(6*m),i,w)[:,:,None]*axis for fn in (np.sin,np.cos)],
        np.broadcast_to(axis,(len(i),3,3)),
        ((u/u[:,2:]@r)[:,:,None]*b[:,None,:])],2)
    d = cols.reshape(len(i)*3,-1)
    y = interp(v,i,w).ravel()
    extra = (axis[None,:,:,None]*center(u)[:,None,None,:]/50).reshape(len(y),9)
    return (norm(y-d@np.linalg.lstsq(d,y,rcond=None)[0])/np.sqrt(len(i)),
            np.linalg.svd(np.column_stack([d,extra]),compute_uv=False)[-1]/np.sqrt(len(i)))


def patient(g,j):
    # Rejection uses only physical and acquisition conditions, never an estimator.
    for attempt in range(100):
        series = generate(np.random.default_rng([SEED,g,j,attempt]),g,j)
        if series is not None:
            return series
    raise RuntimeError('no valid series')

def generate(rng,g,j):
    uniform = rng.uniform
    n = [1093,1321,1579][(j+g)%3]
    z = (np.arange(n)+.5)*2/n-1
    theta = np.arange(n)*np.pi*(3-np.sqrt(5))
    rad = np.sqrt(1-z*z)
    m = np.column_stack([rad*np.cos(theta),rad*np.sin(theta),z])@Rotation.random(random_state=rng).as_matrix()
    f = ConvexHull(m).simplices.astype(np.int64)
    edges = np.unique(np.sort(np.vstack([f[:,[k,k-1]] for k in range(3)]),1),axis=0)
    x,y,z = m.T
    v = center(m*([78,58,49]*uniform(.96,1.05,3))*
               (1+.08*x*y-.06*np.sin(3*x+z)+.04*np.cos(4*y-x))[:,None])
    gate = .82+.17*np.sin(3*y+2*z)
    def modes(k,freq):
        phase = m@unit(rng.normal(size=(3*k,3))).T*freq+uniform(-3,3,3*k)
        return np.sin(phase).reshape(n,3,k)
    bulk = modes(6,2.9)*.52
    local = modes(16,5.3)*.51
    local[:,:,10:] *= (2*np.clip((-x-.42)/.31,0,1))[:,None,None]
    B = np.concatenate([bulk,gate[:,None,None]*local],2)
    src = unit(rng.normal(size=(n,32)))
    a = uniform(.35,.76,22)

    G = uniform(-.70,.70,(6,3))
    phi = uniform(-np.pi,np.pi)
    loads = phi+np.array([0,np.pi/2+uniform(-.22,.22),uniform(-3,3),
                          .6,3.74,-.82,2.84])
    loads = np.column_stack([np.cos(loads),np.sin(loads)])
    loads[2] *= .23
    loads[3:] *= 1.24 if g>=4 else 1.02
    pressure = uniform(-.64,.64,STEPS)
    pressure[:2] *= .25
    pressure[2] = 1.
    k = np.array([[uniform(202,219),0,uniform(85,95)],[0,uniform(202,219),uniform(62,70)],[0,0,1]])
    u,h = (xx-k[0,2])/90,(yy-k[1,2])/66
    b = np.stack([u+.18*np.sin(12*u),h+.18*np.sin(11*h),u*h+.12*np.cos(9*(u-h)),
                  u*u+h*h+.16*np.sin(10*(u+h))],2).reshape(-1,4)
    mem = np.zeros(22)
    drag = np.zeros(3)
    series, probes = [], []
    previous = v
    for e,load in enumerate(loads):
        # Midpoint command, velocity of the bulk modes and delayed shear.
        rate = uniform(-.50,.50,3)
        front = unit(uniform(-1,1,16))*2.05
        if abs(front).max()>1.10:
            return
        drive = np.r_[load,pressure[e]] + .56*rate + .92*drag + .24*np.tanh(front[:3])
        if e<3:
            probes.append(drive)
            if e==2 and np.linalg.svd(probes,compute_uv=False)[-1]<.58:
                return
        force = G@drive + .42*np.tanh(front[3:9]-mem[16:])
        bed = force.copy()
        for _ in range(10):
            bed -= (bed+.24*bed**3-force)/(1+.72*bed**2)
        c = np.r_[front,bed]
        X = v+B@(c+.65*mem)+.055*np.sin(6*m+uniform(-3,3,3))
        mem = a*mem+(1-a)*c
        drag = .74*drag+.26*rate
        r = Rotation.from_euler('ZYX',[uniform(-3.14,3.14),(-1 if e<3 else 1)*uniform(.68,.88),uniform(-.20,.20)]).as_matrix()
        t = np.array([uniform(-12,12),uniform(-10,10),uniform(218,241)])
        if g in (3,5): t[1] += (-1)**e*14
        p = X@r.T+t
        if not geometry(v,p,f,r,edges) or not swept(v,f,previous,X):
            return
        previous = X
        _,clean_i,clean_w,_ = render(p,f,k)
        omega = unit(rng.normal(size=3))*uniform(.009,.022)
        vel = unit(rng.normal(size=3))*uniform(.85,1.75)
        s = [1.4,.7][e%2] if g in (1,5) else uniform(.72,1.38)
        gamma = uniform(.009,.020)*rng.choice([-1,1])
        polarity = rng.choice([-1,1])
        line = (np.arange(132)%2*2-1)*polarity
        mask = np.zeros_like(xx,bool)
        D = np.zeros_like(xx,float)
        samples,features,records = [],[],[]
        tool_center = uniform(-39,39)
        for tau in (-1,1):
            rt = Rotation.from_rotvec(tau*omega).as_matrix()@r
            pt = (X+tau*(bulk[:,:,:3]@rate))@rt.T+t+tau*vel
            if not geometry(v,pt,f,rt,edges):
                return
            pixel,i,w,depth = render(pt,f,k)
            visible = line[pixel//180]==tau
            if e>=3:
                visible &= (x[i]>=-.42).all(1)
            tool = (pixel%180-90)*.68+pixel//180-66
            visible &= abs(tool-tool_center) > [3,4,12,5,5,9][g]
            mask.flat[pixel[visible]] = True
            keep = np.flatnonzero(visible & (rng.random(len(i))>[.09,.12,.23,.1,.14,.24][g]))
            L = len(keep)
            if L<1600:
                return
            spike = rng.permutation(L)<int(L*[.12,.2,.15,.14,.13,.2][g])
            noise = rng.normal(0,.018,L)
            if abs(noise[~spike].mean())>.002 or abs(noise).max()>.15:
                return
            beta = uniform(-.84,.84,4)
            D.flat[pixel[keep]] = (depth[keep]+b[pixel[keep]]@beta+noise+spike*uniform(-18,18,L))/(s*np.exp(tau*gamma))
            sample = rng.choice(L,400,replace=False)
            hit = keep[sample]
            good = rng.permutation(400)<[308,274,268,286,272,227][g]
            dst = unit(interp(src,i[hit],w[hit]))
            dst[~good] = src[rng.integers(n,size=(~good).sum())]
            features.append(unit(dst+rng.normal(0,.023,dst.shape)))
            samples.append(pixel[hit])
            reliable = hit[good & ~spike[sample]]
            bounds = reference(v,m,B,e,rt,pt,i[reliable],w[reliable],b[pixel[reliable]])
            if len(reliable)<150 or bounds[0]<1.5 or bounds[1]<.0005:
                return
            records.append((pt,rt,beta,len(reliable),bounds))
        order = rng.permutation(800)
        sample = np.searchsorted(np.flatnonzero(D),np.concatenate(samples)[order])
        raw = dict(V=v,material=m,F=f,K=k,mask=mask,depth=D,sample=sample,src=src,dst=np.vstack(features)[order],
                   bulk=bulk,local=local,gate=gate,epoch=np.array(e),load=load,retention=a,
                   pressure=np.array(pressure[e]),line=line)
        diag = (records,c,rate,gamma,r,t,G)
        series.append((raw,(X,p,s,clean_i,clean_w,edges,diag)))
    return series

def errors(raw,truth,init,result,X,prev,previous):
    Y,q,scale,i,w,edges,_ = truth
    _,r0,t0 = init
    s,r,p = result
    v,f = raw['V'],raw['F']
    if not geometry(v,p,f,r,edges) or not len(render(p,f,raw['K'])[0]):
        raise ValueError('geometry')
    if not swept(v,f,previous,X):
        raise ValueError('swept volume')
    dist = norm(p-q)
    A = center(X)-center(Y)
    return [rms(norm(v@r0.T+t0-q)),np.percentile(dist,95),rms(dist[raw['material'][:,0]<-.5]),
            rms(norm(interp(p,i,w)-s/scale*interp(q,i,w))),
            100*rms((lengths(p,edges)-lengths(q,edges))/lengths(v,edges)),rms(norm(A-prev))],A
