import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from numpy.linalg import norm

H,W = 132,180
# name, scale, roll, tilt, lateral offset, tool radius, dropout, spikes, reliable, descriptor sigma, range sigma, motion
REGIMES = [
 ('short-scale',.70, 10, 15, 0, 4,.12,.04,650,.014,.009,.85),
 ('long-scale',1.40,179,-22, 5, 7,.12,.09,560,.018,.013,1),
 ('oblique',.83,-27,47,-4, 8,.15,.07,510,.020,.012,1),
 ('lateral-cut',1.19,15,-18,38, 6,.09,.11,540,.016,.014,.94),
 ('tool',.96,162,25,-6,19,.10,.08,520,.016,.010,1),
 ('dropout',1.26,-12,-13,3,8,.42,.06,500,.018,.012,1),
 ('spikes',.76,186,17,4,6,.10,.20,520,.019,.013,.95),
 ('decoys',1.09,24,-27,2,8,.12,.09,366,.024,.011,.92),
 ('local-load',.92,-159,19,-9,6,.08,.12,610,.017,.010,1.21),
 ('high-roll',1.31,91,21,0,5,.09,.08,540,.018,.010,1),
 ('low-snr',.79,-11,-8,4,4,.06,.10,610,.025,.026,.9),
 ('combined',1.16,154,-32,-17,11,.24,.16,423,.022,.014,1.06)]
LIMIT = np.array([[2.85,.083,.05,.0034,.074,.022],
                  [3.85,.13,.11,.009,.097,.054],
                  [5.3,.22,.176,.0165,.167,.087]])

def unit(x):
    return x/norm(x,axis=1,keepdims=True)

def render(p,f,k):
    # Expand each triangle's clipped pixel box, resolve collisions by axial depth.
    uv = p[:,:2]/p[:,2:] * k.diagonal()[:2]+k[:2,2]
    tri = uv[f]
    low = np.maximum(np.ceil(tri.min(1)-1e-7).astype(int),0)
    high = np.minimum(np.floor(tri.max(1)+1e-7).astype(int),[W-1,H-1])
    widths = np.maximum(high-low+1,0)
    count = widths.prod(1)
    i = np.repeat(np.arange(len(f)),count)
    off = np.arange(len(i))-np.repeat(count.cumsum()-count,count)
    x,y = low[i].T
    x += off%widths[i,0]
    y += off//widths[i,0]
    a,b,c = tri.transpose(1,0,2)
    bx,by = (b-a).T
    cx,cy = (c-a).T
    dx,dy = x-a[i,0],y-a[i,1]
    det = (bx*cy-by*cx)[i]
    with np.errstate(invalid='ignore',divide='ignore'):
        u = (dx*cy[i]-dy*cx[i])/det
        v = (dy*bx[i]-dx*by[i])/det
    bary = np.stack([1-u-v,u,v],axis=1)
    ok = (bary>=-1e-10).all(1)
    pix,i = (y*W+x)[ok],i[ok]
    w = bary[ok]/p[f[i],2]
    z = 1/w.sum(1)
    order = np.lexsort((z,pix))
    pick = order[np.r_[True,np.diff(pix[order])!=0]] if len(order) else order
    dep = np.zeros(H*W)
    dep[pix[pick]] = z[pick]
    return dep.reshape(H,W), f[i[pick]], w[pick]*z[pick,None]

def points(d,k):
    y,x = np.nonzero(d)
    return np.column_stack(((x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones(len(x))))*d[y,x,None]

def edges(f):
    return np.unique(np.sort(np.vstack([f[:,[i,i-1]] for i in range(3)]),axis=1),axis=0)

def lengths(x,e):
    return norm(x[e[:,0]]-x[e[:,1]],axis=1)

def safety(v,f,p,r,e):
    def normals(x):
        a,b,c = x[f].transpose(1,0,2)
        return unit(np.cross(b-a,c-a))
    ratio = lengths(p,e)/lengths(v,e)
    cos = (normals(p)*(normals(v)@r.T)).sum(1)
    return bool(p[:,2].min()>=105 and ratio.min()>=.52 and ratio.max()<=1.64 and cos.min()>=.59)

def anchor(v,h,fields,mat,p):
    tri,w = h
    def stack(x):
        return np.einsum('ij,ijc...->ic...',w,x[tri]).reshape(3*len(w),-1)
    resid = np.concatenate([np.eye(3)*fn(6*mat)[:,:,None] for fn in [np.sin,np.cos]],2)
    d = np.hstack([stack(fields),stack(resid),np.tile(np.eye(3),(len(w),1))])
    u = stack(p).reshape(-1,3)
    extra = (np.eye(3)[None,:,:,None]*((u-u.mean(0))/50)[:,None,None,:]).reshape(-1,9)
    a = stack(v)
    dist = norm(a-d@np.linalg.lstsq(d,a,rcond=None)[0])/np.sqrt(len(w))
    sv = np.linalg.svd(np.hstack([d,extra])/np.sqrt(len(w)),compute_uv=False)[-1]
    return dist,sv

def generate(i):
    g,j = divmod(i,3)
    name,s,roll,tilt,shift,tool,drop,rate,reliable,sd,noise,motion = REGIMES[g]
    motion *= .79
    noise *= .80
    rng = np.random.default_rng(387210+i)
    rand = rng.uniform
    n = [1000,1319,1600][j]
    z = (np.arange(n)+.5)*2/n-1
    a = np.arange(n)*np.pi*(3-np.sqrt(5))
    mat = np.column_stack([np.cos(a)*np.sqrt(1-z*z),np.sin(a)*np.sqrt(1-z*z),z])
    mat = mat[rng.permutation(n)]@Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
    f = ConvexHull(mat).simplices.astype(np.int64)
    x,y,z = mat.T
    v = np.column_stack([x*rand(76,84), y*(1-.21*x)*rand(49,56)+6*x*x,
                         z*(1-.25*x)*rand(32,40)+6*x*y+4*np.sin(4*x+rand(-1,1))])
    v -= v.mean(0)
    r = Rotation.from_euler('zyx',[roll+rand(-6,6),tilt+rand(-4,4),rand(-19,19)],degrees=True).as_matrix()
    t = np.array([shift+rand(-4,4),rand(-8,8),rand(231,252)])
    k = np.array([[245.,0,89.5],[0,246.,65.5],[0,0,1.]])
    gate = .54+.43*np.sin(2*x+y+rand(-3,3))
    e = edges(f)
    for attempt in range(100):
        # Smooth mixtures of compressive and shear responses with different support widths.
        axes = unit(rng.normal(size=(66,3)))
        wave = np.sin((mat@axes.T)*np.repeat([2.5,4.7],[18,48])+rand(-3,3,66))
        bulk = .56*wave[:,:18].reshape(n,3,6)
        local = .60*wave[:,18:].reshape(n,3,16)
        fields = np.concatenate([bulk,gate[:,None,None]*local],2)
        coeff = rand(-1.5,1.5,22)*motion
        if name=='local-load':
            coeff[:6] *= .5
            coeff[6:10] = [2,-2,1.8,-1.8]
        residual = .006*np.sin(6*mat+rand(-np.pi,np.pi,3))
        if abs((v*residual).sum()) > .00005*(v*v).sum():
            continue
        p = (v+fields@coeff+residual)@r.T+t
        if not safety(v,f,p,r,e):
            continue
        clean,tri,w = render(p,f,k)
        row,col = np.indices(clean.shape)
        mask = (clean>0)&(abs(col-90-.32*(row-66))>tool)
        keep = mask & (rng.random(mask.shape)>drop)
        l = int(keep.sum())
        sample = rng.choice(l,800,replace=False)
        spike = np.zeros(l,bool)
        spike[rng.choice(l,int(l*rate),replace=False)] = True
        good = ~spike[sample[:reliable]]
        if good.sum()<300:
            continue
        hit = np.flatnonzero(keep[clean>0])[sample]
        dist,sv = anchor(v,(tri[hit[:reliable][good]],w[hit[:reliable][good]]),fields,mat,p)
        if dist>=1.5 and sv>=.0018:
            break
    else:
        raise RuntimeError('unobservable')
    src = unit(rng.normal(size=(n,32)))
    desc = unit(np.einsum('ij,ijk->ik',w[hit],src[tri[hit]]))
    decoys = rng.integers(n,size=800-reliable)
    while True:
        bad = (decoys[:,None]==tri[hit[reliable:]]).any(1)
        if not bad.any():
            break
        decoys[bad] = rng.integers(n,size=bad.sum())
    desc[reliable:] = src[decoys]
    dst = unit(desc+rng.normal(scale=sd,size=desc.shape))
    perm = rng.permutation(800)
    drift = noise*.24*np.sin(.33*row[keep]+.21*col[keep])
    err = rng.normal(scale=noise,size=l)+drift
    normal = err[~spike]
    assert abs(normal.mean())<=.002 and norm(normal)/np.sqrt(normal.size)<=.07 and abs(normal).max()<=.32
    err[spike] += rand(-18,18,spike.sum())
    depth = np.zeros_like(clean)
    depth[keep] = (clean[keep]+err)/s
    raw = dict(V=v,F=f,material=mat,K=k,depth=depth,mask=mask,sample=sample[perm],
               src=src,dst=dst[perm],bulk=bulk,local=local,gate=gate)
    return raw,(s,r,t,p,clean,e),(good.sum(),dist,sv,l,attempt)

def measure(raw,truth,initial,result):
    s,r,t,p,d,e = truth
    _,r0,t0 = initial
    scale,rot,q = result
    v,f,k = (raw[key] for key in ('V','F','K'))
    if not safety(v,f,q,rot,e):
        raise ValueError('unsafe geometry')
    pred = render(q,f,k)[0]
    if not pred.any():
        raise ValueError('empty mask')
    u,b = points(d,k),points(pred,k)
    def mse(x):
        return np.mean(x*x)
    def nn(a,b):
        return mse(cKDTree(b).query(a)[0])
    return np.array([np.sqrt(mse(norm(v@(r0-r).T+t0-t,axis=1))),
        np.percentile(norm(p-q,axis=1),95),np.sqrt((nn(u,b)+nn(b,u))/2),
        100*(1-2*((d>0)&(pred>0)).sum()/(len(u)+len(b))),
        100*np.sqrt(mse((lengths(p,e)-lengths(q,e))/lengths(v,e))),
        100*abs(scale/s-1)])
