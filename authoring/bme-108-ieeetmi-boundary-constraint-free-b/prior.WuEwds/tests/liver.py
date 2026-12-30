import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from io import StringIO

# label, surface count, nu, noise, crop fraction, clutter fraction,
# Gaussian footprint (mm), RMS contact displacement (mm)
REGIMES = [
 ('focal',144,.46,.20,.24,.09,24,1.35),
 ('focal',170,.47,.54,.26,.10,25,1.32),
 ('occlusion',132,.47,.23,.38,.08,28,1.25),
 ('occlusion',162,.46,.53,.36,.09,30,1.35),
 ('stiff',155,.49,.21,.23,.09,26,1.25),
 ('stiff',179,.488,.82,.20,.08,29,1.25),
 ('clusters',150,.45,.22,.21,.19,27,1.30),
 ('clusters',176,.465,.52,.22,.18,26,1.34),
 ('anisotropy',156,.48,.54,.24,.10,31,1.45),
 ('anisotropy',186,.47,.81,.21,.09,30,1.42),
 ('heterogeneous',137,.46,.82,.19,.08,29,1.25),
 ('heterogeneous',160,.48,.83,.20,.09,28,1.35)
]

def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def edges(x,t):
    return x[t[:,1:]]-x[t[:,:1]]

def surface(x,f):
    a,b=edges(x,f).transpose(1,0,2)
    v=np.cross(a,b)
    return unit(v),np.linalg.norm(v,axis=1)/2

def geometry(r,m,thin):
    z=1-(2*np.arange(m)+1)/m
    a=np.arange(m)*np.pi*(3-np.sqrt(5))+r.uniform(0,6)
    p=np.c_[np.cos(a)*np.sqrt(1-z*z),np.sin(a)*np.sqrt(1-z*z),z]
    scale=r.uniform([94,65,42],[110,76,53])
    if thin: scale[[0,2]]=[115,38]
    for _ in range(100):
        # Spread internal nodes by farthest point insertion.
        pool=unit(r.normal(size=(3000,3)))*r.uniform(0,.76**3,(3000,1))**(1/3)
        dist=np.ones(len(pool))*10
        inner=[]
        for j in range(m*2//3):
            q=pool[dist.argmax()]
            inner.append(q)
            dist=np.minimum(dist,((pool-q)**2).sum(1))
        u=np.vstack([p,inner])
        mesh=Delaunay(u)
        t=mesh.simplices.copy()
        f=mesh.convex_hull.copy()
        x,y,z=u.T
        notch=np.exp(-((x-.18)**2/.047+(y+.67)**2/.17))
        X=np.c_[x+.08*y*z,y*(1-.20*x)+.17*notch,
                z*(1-.28*x+.09*y)-.16*x*x+.09*y+.09*notch]*scale
        D=edges(X,t)
        det=np.linalg.det(D)
        if np.min(det*np.sign(np.linalg.det(edges(u,t))))>55: break
    else: raise ValueError('mesh')
    t[det<0]=t[det<0][:,[1,0,2,3]]
    flip=(surface(X,f)[0]*X[f].mean(1)).sum(1)<0
    f[flip]=f[flip,::-1]
    assert f.max()<m and len(f)==2*m-4 and len(t)<=3500
    return X+r.uniform(-36,36,3),t,f

def elasticity(X,t,m,nu):
    D=edges(X,t)
    vol=np.linalg.det(D)/6
    inv=np.linalg.inv(D)
    g=np.concatenate([-inv.sum(2,keepdims=True),inv],axis=2).transpose(0,2,1)
    mu=.5/(1+nu)
    lam=2*mu*nu/(1-2*nu)
    outer=np.einsum('tia,tjb->tiajb',g,g)
    local=lam*outer+mu*(outer.transpose(0,3,2,1,4)+
          np.einsum('tij,ab->tiajb',g@g.transpose(0,2,1),np.eye(3)))
    ij=(3*t[:,:,None]+np.arange(3)).reshape(-1,12)
    row,col=np.broadcast_arrays(ij[:,:,None],ij[:,None,:])
    K=coo_matrix(((local.reshape(-1,144)*vol[:,None]).ravel(),
                  (row.ravel(),col.ravel())),shape=(3*len(X),)*2).tocsc()
    K.setdiag(K.diagonal()+.01*(np.arange(3*len(X))<3*m))
    return K,vol,inv

def generate(i):
    name,m,nu,s,crop,out,width,amp=REGIMES[i]
    r=np.random.default_rng(731933+919*i)
    X,t,f=geometry(r,m,name=='anisotropy')
    K,vol,inv=elasticity(X,t,m,nu)
    area=surface(X,f)[1]
    A=np.bincount(f.ravel(),np.repeat(area/3,3))
    axes=unit(r.normal(size=(2,3)))
    P=X-X[:m].mean(0)
    rigid=np.stack([np.broadcast_to(b,P.shape) for b in np.eye(3)]+
                   [np.cross(b,P) for b in np.eye(3)],axis=-1).reshape(-1,6)
    Q=np.linalg.qr(rigid[:3*m])[0]
    truth=[]
    for k in range(2):
        L=np.zeros((m,3))
        for j in range(4):
            delta=P[:m]-P[r.integers(m)]
            mask=np.exp(-.5*(delta**2).sum(1)/(width*r.uniform(.80,1.22))**2)
            L+=(mask*A)[:,None]*(axes[k]+.035*r.normal(size=3))*(-1)**j*r.uniform(.6,1.4)
        load=L.ravel()
        load-=Q@(Q.T@load)
        u=spsolve(K,np.pad(load,(0,3*(len(X)-m)))).reshape(-1,3)
        u*=amp/np.sqrt((u*u).sum()/len(X))
        bulk=unit(r.normal(size=3))*(3.8-1.8*k)
        spin=unit(r.normal(size=3))*(.037-.015*k)
        truth.append(u+bulk+np.cross(spin,P))
    U=np.array(truth)
    h=r.permutation([-1.,-.87,-.39,.41,.89,1.])
    sig=s*r.permutation([.76,.88,.98,1.03,1.13,1.22] if i<10 else [.41,.55,.78,1.02,1.36,1.88])
    buf=StringIO()
    print(len(X),m,len(t),len(f),6,1,nu,.01,file=buf)
    np.savetxt(buf,np.vstack([axes,X]),'%.17g')
    for mat in (t,f): np.savetxt(buf,mat,'%d')
    views=unit(r.normal(size=(3,3)))
    views=np.vstack([views,-views])
    r.shuffle(views)
    # A fixed blind patch persists across the load cycle.
    depth=P[f].mean(1)@unit(r.normal(size=3))
    exposed=depth>np.quantile(depth,.18 if name=='occlusion' else .10)
    for k,(phase,sd) in enumerate(zip(h,sig)):
        Y=X+U[0]+phase*U[1]
        count=r.integers(360,561)
        nc=int(out*count)
        vis=P[f].mean(1)@views[k]
        prob=area*exposed*(vis>np.quantile(vis,crop))*r.uniform(.45,1.55,len(f))
        tri=f[r.choice(len(f),count-nc,p=prob/prob.sum())]
        points=(Y[tri]*r.dirichlet([1,1,1],len(tri))[:,:,None]).sum(1)
        points+=sd*r.normal(size=points.shape)
        anchors=points[:4]+unit(r.normal(size=(4,3)))*r.uniform(14,32,(4,1))
        junk=anchors[r.integers(4,size=nc)]+r.normal(size=(nc,3))*3
        junk[:nc//3]=r.uniform(Y.min(0)-10,Y.max(0)+10,(nc//3,3))
        cloud=r.permutation(np.vstack([points,junk]))
        assert np.abs(cloud).max()<300 and .15<=sd<=2
        print(phase,sd,count,file=buf)
        np.savetxt(buf,cloud,'%.17g')
    fid=t[r.choice(len(t),256,p=vol/vol.sum())]
    w=r.dirichlet(np.ones(4),256)
    return buf.getvalue().encode(),(X,m,t,f,K,vol,inv,area,U,h,sig,fid,w)
