import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation
from numba import njit
from observability import validate

groups = ('oblique','low_scale','high_scale','inverted','clipped','instrument',
          'dropout','decoys','range_spikes','drift','focal_load','combined')
H,W=132,180
norm=lambda a: np.linalg.norm(a,axis=-1)
def unit(a):
    return a/norm(a)[...,None]

@njit
def render(p,f,k):
    xy=p[:,:2]/p[:,2:] * np.array([k[0,0],k[1,1]]) + k[:2,2]
    z=np.zeros((H,W))
    hit=np.zeros((H,W),np.int64)
    bary=np.zeros((H,W,3))
    for i in range(len(f)):
        a,b,c=f[i]
        x,y=xy[a]
        u,v=xy[b]-xy[a]
        r,s=xy[c]-xy[a]
        det=u*s-v*r
        if det==0: continue
        for j in range(max(0,int(np.floor(y+min(0.,v,s)))-1),min(H,int(np.ceil(y+max(0.,v,s)))+2)):
            for l in range(max(0,int(np.floor(x+min(0.,u,r)))-1),min(W,int(np.ceil(x+max(0.,u,r)))+2)):
                m=((l-x)*s-(j-y)*r)/det
                n=((j-y)*u-(l-x)*v)/det
                if min(m,n,1-m-n)<-1e-10: continue
                A,B,C=(1-m-n)/p[a,2],m/p[b,2],n/p[c,2]
                d=1/(A+B+C)
                if z[j,l]==0 or d<z[j,l]:
                    z[j,l]=d
                    hit[j,l]=i
                    bary[j,l,0]=A*d
                    bary[j,l,1]=B*d
                    bary[j,l,2]=C*d
    return z,hit,bary

def acquisition(g,j):
    rng=np.random.default_rng([901734,g,j])
    rand,normal=rng.uniform,rng.standard_normal
    N=[1000,1321,1600][j]
    h=np.arange(N)+.5
    z=1-2*h/N
    w=h*np.pi*(3-np.sqrt(5))
    q=unit(np.c_[np.sqrt(1-z*z)*np.cos(w),np.sqrt(1-z*z)*np.sin(w),z]+.006*normal((N,3)))
    F=ConvexHull(q).simplices.astype('int64')
    x,y,z=q.T
    V=np.c_[x,y*(1-.23*x)+.10*x*x,z*(1-.32*x)+.21*x*y-.13*y*y]
    V*=rand([73,47,29],[84,55,36])
    V-=V.mean(0)
    R=Rotation.from_euler('xyz',[rand(-.42,.42),rand(-.52,.52),
        np.pi+rand(-.1,.1) if g==3 else rand(-np.pi,np.pi)]).as_matrix()
    t=np.array([40 if g==4 else rand(-10,10),rand(-8,8),rand(205,230)])
    K=np.array([[rand(204,222),0,89.5],[0,rand(204,222),65.5],[0,0,1.]])
    # Nonuniform stretch, torsion and bending. Avoid a global dilation mode.
    bulk=np.stack([np.c_[x,-y,0*z],np.c_[0*x,y,-z],np.c_[y,x,0*z],
        np.c_[z,0*x,x],np.c_[0*x,z,y],np.c_[0*x,0*y,3*x*x-1]],2)*1.15
    gate=np.clip(.87-.18*x+.08*y,0,1)
    # Distributed smooth radial responses to loads at multiple attachment sites.
    dirs=unit(normal((16,4,3)))
    response=np.exp(4*((q@dirs.reshape(-1,3).T).reshape(N,16,4)-1))
    local=q[:,:,None]*(response@np.array([1.,-.9,.75,-.65]))[:,None,:]*.78
    b=rand(-1.25,1.25,6)
    l=rand(-1,1,16)
    if g==10: l[:4]=[1.8,-1.7,1.65,-1.5]
    residual=.006*np.sin(q*6+rand(0,6,3))
    X=V+bulk@b+gate[:,None]*(local@l)+residual
    P=X@R.T+t
    scale={1:.7,2:1.4}.get(g,rand(.72,1.38))
    clean,hit,bary=render(P,F,K)
    row,col=np.indices(clean.shape)
    tool=np.abs(col-85-(row-66)*.45)<(12 if g in (5,11) else 3)
    mask=(clean>0)&~tool
    keep=mask & (rand(size=mask.shape)>(.51 if g in (6,11) else .12))
    keep &= (row-52)**2+(col-112)**2>100
    noise=normal(clean.shape)*(.065 if g in (9,11) else .035)
    noise+=(.023 if g==9 else .006)*np.sin(row*.15+col*.08)
    spikes=rand(size=mask.shape)<(.18 if g in (8,11) else .04)
    depth=np.where(keep,(clean+noise+spikes*rand(-18,18,mask.shape))/scale,0.)
    sample=rng.choice(keep.sum(),800,replace=False)
    src=unit(normal((N,32)))
    ids=F[hit[keep][sample]]
    dst=unit((src[ids]*bary[keep][sample,:,None]).sum(1))
    bad=rand(size=800)<(.48 if g in (7,11) else .19)
    dst[bad]=src[rng.integers(N,size=bad.sum())]
    dst=unit(dst+normal(dst.shape)*.021)
    raw=dict(V=V,F=F,K=K,mask=mask,depth=depth,sample=sample,src=src,dst=dst,
             bulk=bulk,local=local,gate=gate,material=q)
    validate(raw,P,scale,clean,hit,bary,spikes,bad,residual)
    return raw,(V@R.T+t,P,scale,clean)

def score(raw,truth,initial,final):
    V,F,K=(raw[k] for k in ('V','F','K'))
    rigid,Q,scale,clean=truth
    _,r,t=initial
    s,R,P=final
    if P[:,2].min()<105: raise ValueError('axial bound')
    edges=np.unique(np.sort(np.vstack([F[:,[i,i-1]] for i in range(3)]),axis=1),axis=0)
    def lengths(X): return norm(X[edges[:,0]]-X[edges[:,1]])
    def normals(X):
        a,b,c=X[F].transpose(1,0,2)
        return unit(np.cross(b-a,c-a))
    ref=lengths(V)
    d=lengths(P)
    if not ((d/ref>=.52)&(d/ref<=1.64)).all(): raise ValueError('edge')
    if not ((normals(P)*(normals(V)@R.T)).sum(1)>=.59).all(): raise ValueError('face')
    pred=render(P,F,K)[0]
    if not pred.any(): raise ValueError('empty')
    def points(z):
        y,x=np.nonzero(z)
        return np.c_[x,y,np.ones(len(x))]@np.linalg.inv(K).T*z[y,x,None]
    a,b=points(pred),points(clean)
    def mse(a,b): return np.mean(cKDTree(b).query(a)[0]**2)
    return [np.sqrt(np.mean(norm(V@r.T+t-rigid)**2)),np.percentile(norm(P-Q),95),
            np.sqrt((mse(a,b)+mse(b,a))/2),100*(1-2*np.count_nonzero((pred>0)&(clean>0))/(len(a)+len(b))),
            100*np.sqrt(np.mean(((d-lengths(Q))/ref)**2)),100*abs(s/scale-1)]
