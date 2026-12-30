import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from numpy.linalg import norm

H,W = 132,180

# protocol, nominal scale, roll, tilt, lateral, probe tool, dropout, spikes, reliable, descriptor and axial noise
REGIMES = [
    ('retroflex',1.33,170,-12,0,6,.17,.09,510,.019,.013),
    ('resection-edge',.84,15,12,18,5,.12,.06,530,.016,.012),
    ('grasp',1.12,95,-8,1,12,.14,.11,490,.018,.012),
    ('specular',.76,-16,9,-6,4,.29,.19,500,.018,.014),
    ('alias',1.24,42,5,2,7,.14,.10,395,.024,.012),
    ('thermal',.96,-145,-6,0,6,.18,.12,480,.020,.019)]
SEED = 582916
REPEATS, STEPS = 3, 5
COUNT = len(REGIMES)*REPEATS*STEPS
# Pooled, regime and individual sequence ceilings.
LIMIT = np.array([[1.970,.115,.086,.082,.398,.110],
                  [2.090,.119,.090,.084,.410,.116],
                  [2.335,.127,.095,.086,.425,.125]])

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

def edges(f):
    return np.unique(np.sort(np.vstack([f[:,[i,i-1]] for i in range(3)]),axis=1),axis=0)

def lengths(x,e):
    return norm(x[e[:,0]]-x[e[:,1]],axis=1)

def fan(x,f):
    a,b,c = (x-x.mean(0))[f].transpose(1,0,2)
    return np.einsum('ij,ij->i',a,np.cross(b,c))


def safety(v,f,p,r,e):
    def normals(x):
        a,b,c = x[f].transpose(1,0,2)
        return unit(np.cross(b-a,c-a))
    ratio = lengths(p,e)/lengths(v,e)
    cos = (normals(p)*(normals(v)@r.T)).sum(1)
    jac = fan(p,f)/fan(v,f)
    return bool(p[:,2].min()>=105 and ratio.min()>=.52 and ratio.max()<=1.64
                and cos.min()>=.59 and jac.min()>=.32 and jac.max()<=2.1)


def sensor(k):
    row,col = np.indices((H,W))
    u,v = (col-k[0,2])/90,(row-k[1,2])/66
    return np.stack([u+.18*np.sin(12*u),v+.18*np.sin(11*v),u*v+.12*np.cos(9*(u-v)),u*u+v*v+.16*np.sin(10*(u+v))],axis=2)


def anchor(v,h,fields,mat,p,drift,r):
    tri,w = h
    def stack(x):
        return np.einsum('ij,ijc...->ic...',w,x[tri]).reshape(3*len(w),-1)
    resid = np.concatenate([np.eye(3)*fn(6*mat)[:,:,None] for fn in [np.sin,np.cos]],2)
    d = np.hstack([stack(fields),stack(resid),np.tile(np.eye(3),(len(w),1))])
    u = stack(p).reshape(-1,3)
    extra = (np.eye(3)[None,:,:,None]*((u-u.mean(0))/50)[:,None,None,:]).reshape(-1,9)
    sensor_columns = ((u/u[:,2:]@r)[:,:,None]*drift[:,None,:]).reshape(-1,4)
    a = stack(v)
    d = np.hstack([d,sensor_columns])
    dist = norm(a-d@np.linalg.lstsq(d,a,rcond=None)[0])/np.sqrt(len(w))
    sv = np.linalg.svd(np.hstack([d,extra])/np.sqrt(len(w)),compute_uv=False)[-1]
    return dist,sv


def series(index):
    g,j = divmod(index,REPEATS)
    name,base,roll,tilt,shift,tool,drop,rate,reliable,sd,noise = REGIMES[g]
    rng = np.random.default_rng([SEED,index])
    rand = rng.uniform
    n = [1050,1300,1550][j]
    z = (np.arange(n)+.5)*2/n-1
    a = np.arange(n)*np.pi*(3-np.sqrt(5))
    mat = np.column_stack([np.cos(a)*np.sqrt(1-z*z),np.sin(a)*np.sqrt(1-z*z),z])
    mat = mat[rng.permutation(n)]@Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
    f = ConvexHull(mat).simplices.astype(np.int64)
    x,y,z = mat.T
    v = np.column_stack([x*rand(76,84), y*(1-.21*x)*rand(49,56)+6*x*x,
                         z*(1-.25*x)*rand(32,40)+6*x*y+4*np.sin(4*x+rand(-1,1))])
    v -= v.mean(0)
    k = np.array([[245.,0,89.5],[0,246.,65.5],[0,0,1.]])
    gate = .73+.24*np.sin(2*x+y+rand(-3,3))
    e = edges(f)
    src = unit(rng.normal(size=(n,32)))
    # Retractor bed. Only the first two views expose this localized response.
    bed = np.clip((-x-.42)/.40,0,1)
    bed = bed*bed*(3-2*bed)
    affected = f[(bed[f]>0).any(1)]
    row,col = np.indices((H,W))
    sensor_map = sensor(k)
    for attempt in range(120):
        axes = unit(rng.normal(size=(66,3)))
        wave = np.sin((mat@axes.T)*np.repeat([2.5,4.7],[18,48])+rand(-3,3,66))
        bulk = .56*wave[:,:18].reshape(n,3,6)
        local = .60*wave[:,18:].reshape(n,3,16)
        local[:,:,10:] *= bed[:,None,None]*1.6
        fields = np.concatenate([bulk,gate[:,None,None]*local],2)
        gain = rand(-1.05,1.05,(6,2))
        theta = rand(-np.pi,np.pi)+np.array([0,rand(1.25,1.85),2.85,4.3,5.6])
        load = np.column_stack([np.sin(theta),np.cos(theta)])*np.array([1,1,1.25,1.15,.28])[:,None]
        decay = rand(.35,.76,22)
        memory = np.zeros(22)
        angles = roll+rand(-7,7,STEPS)
        frames = []
        for epoch,force in enumerate(load):
            r = Rotation.from_euler('ZYX',[angles[epoch],tilt+rand(-4,4),rand(-11,11)],degrees=True).as_matrix()
            t = np.array([shift+rand(-4,4),rand(-7,7),rand(231,252)])
            s = base*rand(.96,1.04)
            c = np.r_[rand(-1.1,1.1,16),gain@force]
            residual = .055*np.sin(6*mat+rand(-np.pi,np.pi,3))
            obj = v+fields@(c+.65*memory)+residual
            memory = decay*memory+(1-decay)*c
            p = obj@r.T+t
            if not safety(v,f,p,r,e):
                break
            clean,tri,w = render(p,f,k)
            mask = (clean>0)&(abs(col-90-.32*(row-66))>tool)
            if epoch>=2:
                axis = r[:2,0]/norm(r[:2,0])
                uv = p[:,:2]/p[:,2:]*k.diagonal()[:2]+k[:2,2]
                edge = np.ceil(np.max(uv[affected]@axis)/5)*5+rand(2,6)
                mask &= col*axis[0]+row*axis[1]>edge
                if (bed[tri[mask[clean>0]]]>0).any():
                    raise ValueError('leaking bed')
            keep = mask & (rng.random(mask.shape)>drop)
            l = int(keep.sum())
            if l<1200:
                break
            sample = rng.choice(l,800,replace=False)
            spike = np.zeros(l,bool)
            spike[rng.choice(l,int(l*rate),replace=False)] = True
            good = ~spike[sample[:reliable]]
            if good.sum()<300:
                break
            hit = np.flatnonzero(keep[clean>0])[sample]
            ix = hit[:reliable][good]
            active = 22 if epoch<2 else 16
            dist,sv = anchor(v,(tri[ix],w[ix]),fields[:,:,:active],mat,p,
                             sensor_map[clean>0][ix],r)
            if dist<1.5 or sv<.0005:
                break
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
            bias = rand(-1,1,4)*(.85 if name=='thermal' else .50)
            err = rng.normal(scale=noise,size=l)
            normal = err[~spike]
            if abs(normal.mean())>.002 or abs(normal).max()>.15:
                break
            err[spike] += rand(-18,18,spike.sum())
            depth = np.zeros_like(clean)
            depth[keep] = (clean[keep]+sensor_map[keep]@bias+err)/s
            raw = dict(V=v,F=f,material=mat,K=k,depth=depth,mask=mask,sample=sample[perm],
                       src=src,dst=dst[perm],bulk=bulk,local=local,gate=gate,
                       epoch=np.array(epoch),load=force,retention=decay)
            truth = (s,r,t,p,e,tri,w,obj,c,bias)
            frames.append((raw,truth,(good.sum(),dist,sv,l,attempt)))
        if len(frames)==STEPS:
            return frames
    raise RuntimeError('unobservable series')


def measure(raw,truth,initial,result,previous):
    s,r,t,p,e,tri,w,obj,_,_ = truth
    _,r0,t0 = initial
    scale,rot,q = result
    v,f,k = (raw[key] for key in ('V','F','K'))
    if not safety(v,f,q,rot,e):
        raise ValueError('unsafe geometry')
    if not render(q,f,k)[0].any():
        raise ValueError('empty mask')
    def rms(x):
        return np.sqrt(np.mean(x*x))
    delta = q-p
    # Compare the same clean material hits in the two calibrated point clouds.
    lift = np.einsum('ij,ijk->ik',w,(q-p*(scale/s))[tri])
    region = raw['material'][:,0]<-.50
    err = (q-q.mean(0))@rot-(obj-obj.mean(0))
    return np.array([rms(norm(v@r0.T+t0-p,axis=1)),
        np.percentile(norm(delta,axis=1),95),rms(norm(delta[region],axis=1)),
        rms(norm(lift,axis=1)),100*rms((lengths(p,e)-lengths(q,e))/lengths(v,e)),
        rms(norm(err-previous,axis=1))]),err
