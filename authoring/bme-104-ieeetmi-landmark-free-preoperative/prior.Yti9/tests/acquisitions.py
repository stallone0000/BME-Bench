import numpy as np
from numba import njit
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

groups = ('scale_low','scale_high','oblique','roll','clipping','retractor',
          'dropout','drift','speckle','aliases','compression','focal')

@njit
def render(p,f,k):
    z=np.full((132,180),np.inf)
    face=np.full(z.shape,-1)
    bary=np.zeros((132,180,3))
    u=k[0,0]*p[:,0]/p[:,2]+k[0,2]
    v=k[1,1]*p[:,1]/p[:,2]+k[1,2]
    for h in range(len(f)):
        a,b,c=f[h]
        x,y=u[a],v[a]
        i,j=u[b]-x,v[b]-y
        m,n=u[c]-x,v[c]-y
        det=i*n-j*m
        if det==0: continue
        for r in range(max(0,int(np.floor(min(y,v[b],v[c])))),min(132,int(np.ceil(max(y,v[b],v[c])))+1)):
            for l in range(max(0,int(np.floor(min(x,u[b],u[c])))),min(180,int(np.ceil(max(x,u[b],u[c])))+1)):
                B=((l-x)*n-(r-y)*m)/det
                C=(i*(r-y)-j*(l-x))/det
                A=1-B-C
                if min(A,B,C)<-1e-10: continue
                A/=p[a,2]
                B/=p[b,2]
                C/=p[c,2]
                d=1/(A+B+C)
                if 0<d<z[r,l]:
                    z[r,l]=d
                    face[r,l]=h
                    bary[r,l,0]=A*d
                    bary[r,l,1]=B*d
                    bary[r,l,2]=C*d
    z=np.where(face<0,0.,z)
    return z,face,bary

def unit(a):
    return a/np.linalg.norm(a,axis=-1,keepdims=True)

def build(g,q):
    rng=np.random.default_rng([704219, g,q])
    U=rng.uniform
    G=rng.standard_normal
    N=(1000,1291,1600)[q]
    t=np.arange(N)+.5
    z=1-2*t/N
    phi=2.399963229728653*t
    h=np.sqrt(1-z*z)
    D=unit(np.c_[h*np.cos(phi),h*np.sin(phi),z]+.006*G((N,3)))
    F=ConvexHull(D).simplices.astype(np.int64)
    x,y,z=D.T
    V=np.c_[79*x,54*y*(1-.20*x)+7*x*x,39*z*(1-.32*x)+9*x*y+5*y*y]
    V*=U(.94,1.06,3)
    V-=V.mean(0)
    R=Rotation.from_euler('zyx',[U(-.6,.6),U(-.6,.6),U(-.5,.5)]).as_matrix()
    if g==2: R=Rotation.from_euler('y',1.0+.13*q).as_matrix()@R
    R=Rotation.from_euler('z',([1.55,3.13,-2.2][q] if g==3 else U(-np.pi,np.pi))).as_matrix()@R
    T=np.array([U(-10,10),U(-7,7),U(264,307)])
    if g==4: T[1]=(-1)**q*24
    fx,fy=T[2]*U(.82,.96,2)
    K=np.array([[fx,0,U(86,94)],[0,fy,U(62,70)],[0.,0.,1.]])
    # Independent bending, shear and compression modes
    B=np.stack([np.c_[x,-y,z*0],np.c_[y,x,x*0],np.c_[z,z*0,x],
                np.c_[z*0,z,y],np.c_[x*0,x*0,x*x-.33],np.c_[y*z,x*z,x*y]],2)*2.3
    B-=B.mean(0)
    centers=V[rng.choice(np.where(D@R[2]<.18)[0],16,replace=False)]
    kernel=np.exp(-np.sum((V[:,None]-centers)**2,2)/(2*19**2))
    L=kernel[:,None,:]*unit(G((16,3))).T[None]*2.6
    gate=.8+.19*np.sin(3*y+x)
    b=U(-1,1,6)*(1.55 if g==10 else .86)
    l=U(-1,1,16)*(1.65 if g==11 else .88)
    # A tool contacts a camera-facing patch. Its shaft obscures part of
    # the resulting displacement, including the strongest local indentation.
    contact=np.argmin(centers@R[2])
    direction=L[:,:,contact]
    l[contact]=np.copysign(1.55 if g in (5,11) else 1.1, direction.mean(0)@R[2])
    X=V+B@b+gate[:,None]*(L@l)+.09*np.sin(V[:,[1,2,0]]/13)
    P=X@R.T+T
    clean,face,bary=render(P,F,K)
    s=(.7+.02*q if g==0 else 1.4-.02*q if g==1 else U(.76,1.34))
    r,c=np.indices(clean.shape)
    tip=P[np.argmin(np.linalg.norm(V-centers[contact],axis=1))]
    u,v=(K@tip)[:2]/tip[2]
    angle=U(-np.pi,np.pi)
    along=(c-u)*np.cos(angle)+(r-v)*np.sin(angle)
    across=(r-v)*np.cos(angle)-(c-u)*np.sin(angle)
    width=13 if g==5 else 6
    clearance=np.hypot(np.minimum(along,0),across)-width
    mask=(clean>0)&(clearance>0)
    valid=mask&(U(size=r.shape)>(.42 if g==6 else .08))
    for _ in range(10 if g==6 else 3):
        valid&=(r-U(30,105))**2+(c-U(44,134))**2>U(4,10)**2
    noise=(.84 if g==8 else .34)*G(r.shape)
    noise+=(.42 if g==7 else .11)*np.sin(c/13+r/18)*np.cos(r/15)
    noise+=U(-34,34,r.shape)*(U(size=r.shape)<(.17 if g==8 else .035))
    # Range bias and descriptor uncertainty rise together near the tool.
    fringe=np.exp(-np.maximum(clearance,0)/6)
    noise+=fringe*U(-1.4,1.4)
    depth=np.where(valid,(clean+noise)/s,0.)
    sample=rng.choice(valid.sum(),800,replace=False)
    hits=F[face[valid][sample]]
    src=unit(np.sin(V@G((3,32))*.126+U(0,6.28,32))+.30*G((N,32)))
    dst=unit((src[hits]*bary[valid][sample,:,None]).sum(1))
    bad=U(size=800)<(.43 if g==9 else .16)
    dst[bad]=src[rng.integers(N,size=bad.sum())]
    uncertainty=fringe[valid][sample,None]
    dst=unit(dst+(.054+.085*uncertainty)*G(dst.shape))
    raw=dict(V=V,F=F,K=K,mask=mask,depth=depth,sample=sample,src=src,dst=dst,bulk=B,local=L,gate=gate)
    return raw,(R,T,P,s,clean)
