import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation
from scipy.optimize import newton

H,W=132,180
rows,cols=np.indices((H,W))
names=['roll','spikes','bias','shutter','relaxation','occlusion',
       'pressure','dropout','reversal','combined']
SEED = 385021
def rot(x):
    return Rotation.from_rotvec(x).as_matrix()

def render(p,F,K):
    q=p@K.T
    xy=(q[:,:2]/q[:,2:])[F]
    lo=np.maximum(0,np.ceil(xy.min(1)-1e-7).astype(int))
    hi=np.minimum([W-1,H-1],np.floor(xy.max(1)+1e-7).astype(int))
    size=np.maximum(hi-lo+1,0)
    count=size.prod(1)
    i=np.repeat(np.arange(len(F)),count)
    offset=np.arange(len(i))-(count.cumsum()-count)[i]
    y,x=divmod(offset,size[i,0])
    x+=lo[i,0]
    y+=lo[i,1]
    A,B,C=xy.transpose(1,0,2)
    def cross(a,b): return a[:,0]*b[:,1]-a[:,1]*b[:,0]
    det=cross(B-A,C-A)[i]
    d=np.c_[x,y]-A[i]
    with np.errstate(invalid='ignore',divide='ignore'):
        b=cross(d,(C-A)[i])/det
        c=cross((B-A)[i],d)/det
        l=np.c_[1-b-c,b,c]
    ok=(det!=0)&(l>=-1e-10).all(1)
    pix=(y*W+x)[ok]
    i=i[ok]
    w=l[ok]/p[F[i],2]
    z=1/w.sum(1)
    depth=np.full(H*W,np.inf)
    np.minimum.at(depth,pix,z)
    first=np.full(H*W,len(i))
    np.minimum.at(first,pix,np.where(z==depth[pix],np.arange(len(i)),len(i)))
    hit=first<len(i)
    k=first[hit]
    depth[~hit]=0
    faces=np.zeros((H*W,3),int)
    weights=np.zeros_like(faces,float)
    faces[hit]=F[i[k]]
    weights[hit]=w[k]*z[k,None]
    return depth.reshape(H,W),faces,weights

def interp(x,tri,w):
    return np.einsum('ij,ij...->i...',w,x[tri])

def centered(x): return x-x.mean(0)
def edges(F):
    return np.unique(np.sort(np.vstack([F[:,[j,j-1]] for j in range(3)]),1),axis=0)
def length(x,e): return np.linalg.norm(x[e[:,0]]-x[e[:,1]],axis=1)
def det(a,b,c): return (np.cross(a,b)*c).sum(1)
def barriers(raw,X,P,R,prev):
    V,F=raw['V'],raw['F']
    e=edges(F)
    ratio=length(P,e)/length(V,e)
    def face(x): return centered(x)[F].transpose(1,0,2)
    def normal(x):
        a,b,c=face(x)
        n=np.cross(b-a,c-a)
        return n/np.linalg.norm(n,axis=1)[:,None]
    assert P[:,2].min()>=105 and ratio.min()>=.52 and ratio.max()<=1.64,'edge or depth'
    assert ((normal(V)@R.T)*normal(P)).sum(1).min()>=.59,'normal'
    a,b,c=face(prev)
    d,e,f=face(X)
    r=np.array([det(*face(P)),det(a,b,c),(det(d,b,c)+det(a,e,c)+det(a,b,f))/3,
                (det(a,e,f)+det(d,b,f)+det(d,e,c))/3,det(d,e,f)])/det(*face(V))
    assert r.min()>=.32 and r.max()<=2.1,'volume'
    assert render(P,F,raw['K'])[0].any(),'empty'

def reference(V,B,m,P,R,b,tri,w):
    n=len(w)
    U=interp(P,tri,w)
    eye=np.eye(3)
    waves=[interp(fn(6*m),tri,w)[:,:,None]*eye for fn in (np.sin,np.cos)]
    # During retraction the wave columns are already spanned by visible modes.
    if B.shape[2]==16:
        assert np.allclose(interp(B[:,:,10:16],tri,w),.30*np.concatenate(waves,2))
        waves=[]
    D=np.concatenate([interp(B,tri,w),*waves,
        np.broadcast_to(eye,(n,3,3)),((U/U[:,2,None])@R)[:,:,None]*b[:,None]],2).reshape(n*3,-1)
    v=interp(V,tri,w).ravel()
    assert np.linalg.norm(v-D@np.linalg.lstsq(D,v,rcond=None)[0])/np.sqrt(n)>=1.5
    extra=(centered(U)[:,None,:,None]*eye[None,:,None,:]/50).reshape(n*3,9)
    assert np.linalg.svd(np.c_[D,extra],compute_uv=False)[-1]/np.sqrt(n)>=.0005

def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True)
def sequence(j):
    g=j//2
    rng=np.random.default_rng(SEED+j)
    rand,norm=rng.uniform,rng.normal
    N=1200+100*(j%3)
    z=(np.arange(N)+.5)*2/N-1
    phi=np.arange(N)*2.399963229728653
    m=np.c_[np.cos(phi)*np.sqrt(1-z*z),np.sin(phi)*np.sqrt(1-z*z),z][rng.permutation(N)]
    F=ConvexHull(m).simplices.astype(np.int64)
    V=centered(m*rand([77,61,50],[84,67,57])*(1+.045*np.sin(4*m[:,0:1])*m[:,1:2]))
    src=unit(norm(size=(N,32)))
    B=np.sin(m@norm(size=(3,66))*3.7+rand(-3,3,66)).reshape(N,3,22)*.39
    gate=.87+.12*m[:,2]
    bed=np.clip((-m[:,0:1]-.42)*4,0,1)[:,None]
    wave=np.concatenate([fn(6*m)[:,:,None]*np.eye(3) for fn in (np.sin,np.cos)],2)
    B[:,:,10:16]=.30*wave+1.45*bed*B[:,:,10:16]
    B[:,:,16:]*=bed*1.55
    a=rand(.35,.76,22)
    K=np.array([[318.,0,89.5],[0,315.,65.5],[0,0,1.]])
    raw=dict(V=V,F=F,material=m,src=src,bulk=B[:,:,:6],local=B[:,:,6:]/gate[:,None,None],gate=gate,retention=a,K=K)
    u,v=(cols-K[0,2])/90,(rows-K[1,2])/66
    sensor=np.stack([u+.18*np.sin(12*u),v+.18*np.sin(11*v),u*v+.12*np.cos(9*(u-v)),u*u+v*v+.16*np.sin(10*(u+v))],2)
    G=rand(-.59,.59,(6,3))
    h=np.zeros(22)
    relax=np.zeros(3)
    prev=V
    us=[]
    phase=rand(-np.pi,np.pi,3)
    for e in range(6):
        early=e<3
        load=np.eye(3)[e,:2] if early else unit(norm(size=2))*(1.24 if g==4 else rand(.6,1.2))
        pressure=float(e==2) if early else rand(-1,1)
        if not early:
            if g==6: pressure=(-1.)**e
            if g==8: load=1.22*(-1.)**e*np.array([.8,-.6])
        f=rand(-.46,.46,16)
        w=rand(-1,1,3)*(.15 if early else .49 if g in (3,4) else .32)
        U=np.r_[load,pressure]+.56*w+.92*relax+.24*np.tanh(f[:3])
        us.append(U)
        if e==2: assert np.linalg.svd(us,compute_uv=False)[-1]>=.58
        y=G@U+.42*np.tanh(f[3:9]-h[16:])
        c=np.r_[f,newton(lambda x:x+.24*x**3-y,y,fprime=lambda x:1+.72*x*x)]
        X=V+B@(c+.65*h)+.055*np.sin(6*m+phase)
        phase+=2.1+.55*np.r_[load,pressure]+.6*w+.35*np.tanh(c[16:19])
        h=a*h+(1-a)*c
        relax=.74*relax+.26*w
        R=rot([0,0,rand(-3.14,3.14) if g in (0,9) else rand(-.65,.65)])@rot([rand(-.23,.23),-.61 if early else .54,0])
        t=rand([-8,-5,285],[8,5,310])
        P=X@R.T+t
        barriers(raw,X,P,R,prev)
        prev=X
        s=rand(.7,1.4)
        omega=unit(norm(size=3))*(.0219 if g in (3,9) else .013)
        vel=unit(norm(size=3))*(1.74 if g in (3,9) else 1.1)
        gamma=rand(-1,1)*(.02 if g in (3,9) else .014)
        line=(-1)**(e+j)*(2*(np.arange(H)%2)-1)
        depth=np.zeros((H,W))
        mask=depth>0
        samples=[]
        dst=[]
        for sign in [-1,1]:
            Rt=rot(sign*omega)@R
            Xt=X+sign*B[:,:,:3]@w
            Pt=Xt@Rt.T+t+sign*vel
            barriers(raw,Xt,Pt,Rt,Xt)
            Z,T,L=render(Pt,F,K)
            visible=(Z>0)&(line[:,None]==sign)&(abs(cols+rows*.25-114)>(12 if g in (5,9) else 3))
            if not early: visible &= (m[T,0].min(1)>=-.42).reshape(H,W)
            mask|=visible
            ids=np.flatnonzero(visible&(rng.random(Z.shape)>(.49 if g==7 else .28)))
            assert len(ids)>=1600
            spike=np.zeros(len(ids))
            n=int(len(ids)*(.199 if g in (1,9) else .12))
            spike[rng.choice(len(ids),n,replace=False)]=rand(-18,18,n)
            eps=norm(scale=.012,size=len(ids))
            assert abs(eps[spike==0].mean())<=.002 and abs(eps).max()<=.15
            beta=rand(-1,1,4)*(.85 if g in (2,9) else .55)
            depth.flat[ids]=(Z.flat[ids]+sensor.reshape(-1,4)[ids]@beta+eps+spike)/(s*np.exp(sign*gamma))
            ix=rng.choice(len(ids),400,replace=False)
            pix=ids[ix]
            reliable=np.arange(400)<(242 if g in (1,9) else 290)
            clean=pix[reliable&(spike[ix]==0)]
            assert len(clean)>=150
            reference(V,B[:,:,:22 if early else 16],m,Pt,Rt,sensor.reshape(-1,4)[clean],T[clean],L[clean])
            desc=unit(interp(src,T[pix],L[pix]))
            desc[~reliable]=src[rng.integers(N,size=(~reliable).sum())]
            dst.extend(unit(desc+norm(scale=.016,size=desc.shape)))
            samples.extend(pix)
        order=rng.permutation(800)
        yield dict(raw,epoch=np.array(e),load=load,pressure=np.array(pressure),line=line,depth=depth,mask=mask,
                   sample=np.searchsorted(np.flatnonzero(depth),samples)[order],dst=np.array(dst)[order]),(X,P,s)

