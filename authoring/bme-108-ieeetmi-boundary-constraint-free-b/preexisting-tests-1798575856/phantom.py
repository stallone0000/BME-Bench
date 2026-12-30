import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from io import StringIO

families = ['polar gap','opposed contacts','cluster clutter','incompressible','sparse view','unequal noise']
# mean noise, Poisson ratio, surface count, contact width, contamination, cap cut
design = [
 (.17,.45,120,39,.05,.65), (.32,.47,145,34,.06,.72),
 (.25,.46,132,31,.04,.79), (.54,.48,152,42,.05,.74),
 (.21,.47,140,30,.14,.82), (.56,.465,128,39,.12,.78),
 (.28,.49,150,36,.06,.77), (.60,.489,160,40,.06,.82),
 (.22,.475,138,37,.05,.80), (.53,.455,130,41,.05,.76),
 (.82,.46,142,43,.04,.84), (.86,.48,155,40,.05,.82)]

def norm(v):
    return np.linalg.norm(v,axis=-1)

def unit(v):
    return v/norm(v)[...,None]

def edges(x,t):
    return x[t[:,1:]]-x[t[:,:1]]

def cross(x,f):
    a,b=edges(x,f).transpose(1,0,2)
    return np.cross(a,b)

def mesh(r,ns):
    i=np.arange(ns)
    z=1-(2*i+1)/ns
    a=i*2.399963+r.uniform(0,6)
    xy=np.sqrt(1-z*z)
    shell=np.c_[xy*np.cos(a),xy*np.sin(a),z]
    inside=[]
    while len(inside)<100:
        p=r.uniform(-.84,.84,3)
        if norm(p)<.84 and (not inside or norm(p-inside).min()>.178):
            inside.append(p)
    x,y,z=np.vstack((shell,inside)).T
    X=np.c_[x*99,y*(70-13*x),z*(49-10*x)+10*x*y-7*x*x]*r.uniform(.92,1.08,3)
    # Triangulate in sphere coordinates, warp only meshes with good elements.
    d=Delaunay(np.c_[x,y,z])
    t=d.simplices.copy()
    f=d.convex_hull.copy()
    neg=np.linalg.det(edges(X,t))<0
    t[neg]=t[neg,::-1][:,[0,1,3,2]]
    rev=(cross(X,f)*X[f].mean(1)).sum(1)<0
    f[rev]=f[rev,::-1]
    return X,t,f

def stiffness(X,t,ns,nu):
    A=edges(X,t)
    V=np.linalg.det(A)/6
    g=np.linalg.inv(A).transpose(0,2,1)
    g=np.concatenate((-g.sum(1,keepdims=True),g),1)
    mu=.5/(1+nu)
    lam=2*mu*nu/(1-2*nu)
    K=lam*np.einsum('tia,tjb->tiajb',g,g)
    K+=mu*np.einsum('tib,tja->tiajb',g,g)
    K+=mu*np.einsum('tik,tjk,ab->tiajb',g,g,np.eye(3))
    idx=(3*t[:,:,None]+np.arange(3)).reshape(-1,12)
    u,v=np.broadcast_arrays(idx[:,:,None],idx[:,None,:])
    M=coo_matrix(((V[:,None,None]*K.reshape(-1,12,12)).ravel(),
                  (u.ravel(),v.ravel())),shape=(3*len(X),)*2).tocsc()
    M.setdiag(M.diagonal()+.01*(np.arange(M.shape[0])<3*ns))
    return M,V

def generate(case):
    s,nu,ns,width,frac,cut=design[case]
    r=np.random.default_rng(381200+case)
    while True:
        X,t,f=mesh(r,ns)
        vol=np.linalg.det(edges(X,t))/6
        if vol.min()>9 and abs(vol.sum()-np.sum(X[f[:,0]]*cross(X,f))/6)<1e-6:
            break
    M,V=stiffness(X,t,ns,nu)
    assert V.min()>0 and len(np.unique(f))==ns
    lu=splu(M)
    axis=unit(r.normal(size=(2,3)))
    P=X[:ns]-X[:ns].mean(0)
    rigid=np.column_stack([np.tile(np.eye(3),(ns,1)),
                          np.stack([np.cross(P,e).ravel() for e in np.eye(3)],1)])
    Q=np.linalg.qr(rigid)[0]
    fields=[]
    for j in range(2):
        ids=r.choice(ns,5,replace=False)
        if case//2==1:
            ids[1]=norm(P-P[ids[0]]).argmax()
        dist=norm(P[:,None]-P[ids])
        w=np.exp(-.5*(dist/(width*r.uniform(.86,1.14,5)))**2)
        amps=r.uniform(.45,1,5)*[1,-1,1,-1,1]
        load=(w@(amps[:,None]*axis[j]+.18*r.normal(size=(5,3)))).ravel()
        load-=Q@(Q.T@load)
        u=lu.solve(np.pad(load,(0,300))).reshape(-1,3)
        u*=([1.25,.94][j]/np.sqrt(np.mean(norm(u)**2)))
        u+=r.uniform(-3,3,3)+np.cross(X,r.uniform(-.025,.025,3))
        fields.append(u)
    Y=np.array(fields)
    levels=r.permutation([-1,-.92,-.53,.55,.94,1])
    scales=s*np.array([.90,1.1,.95,1.05,1,1])
    if s>=.5:
        scales=np.array([.23,.25,.32,.36,0.,0.])
        scales[4:]=(6*s-1.16)/2
        # Spread the accurate views over both load signs.
        scales=scales[[0,2,4,5,3,1]][levels.argsort().argsort()]
    if case==11:
        scales[scales>1]=[2,2]
    area=norm(cross(X,f))
    dirs=unit(X[f].mean(1))
    gap=dirs@unit(r.normal(size=3))<cut
    buf=StringIO()
    def emit(*args):
        print(*args,file=buf)
    emit(len(X),ns,len(t),len(f),6,1,nu,.01)
    for arr in (axis,X,t,f):
        np.savetxt(buf,arr,fmt='%d' if arr.dtype.kind=='i' else '%.17g')
    for k,(h,sig) in enumerate(zip(levels,scales)):
        Z=X+Y[0]+h*Y[1]
        m=100 if case//2==4 and k==0 else int(r.integers(728,801))
        b=round(m*frac)
        p=area*gap*(dirs@unit(r.normal(size=3))>-.66)*r.uniform(.65,1.35,len(f))
        tri=f[r.choice(len(f),m-b,p=p/p.sum())]
        clean=np.einsum('ij,ijk->ik',r.dirichlet(np.ones(3),m-b),Z[tri])
        noisy=clean+sig*r.normal(size=clean.shape)
        centers=clean[:5]+unit(r.normal(size=(5,3)))*r.uniform(10,24,(5,1))
        bad=centers[r.integers(5,size=b)]+r.normal(size=(b,3))*3
        emit(h,sig,m)
        np.savetxt(buf,r.permutation(np.vstack([noisy,bad])),fmt='%.17g')
    fid=t[r.choice(len(t),256,p=V/V.sum())]
    return buf.getvalue().encode(),(X,t,f,ns,M,V,Y,levels,scales.mean(),fid,r.dirichlet(np.ones(4),256))
