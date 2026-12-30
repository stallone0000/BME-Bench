"""Private in-silico acquisition and independent elasticity implementation."""
import io
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

# surface resolution, aspect, Poisson ratio, coverage, count, noise, clutter,
# loading lengths, static/dynamic amplitude, view bias, initial misalignment
CASES = [
 (164, .98,.485,.42,400,.65,.09,38,32,4,3, .1,4),
 (200, .85,.490,.29,450,.52,.14,32,44,5,3, .6,6),
 (186,1.14,.470,.34,325,.85,.12,43,28,4,4,-.1,5),
 (224,1.05,.489,.26,510,.38,.20,26,36,5,3, .4,7),
 (180, .92,.460,.54,290,1.2,.06,36,38,4,3, .0,4),
 (216,1.12,.480,.32,400,.75,.16,44,31,4,4, .3,6),
 (192, .82,.485,.45,460,.47,.13,30,25,5,4,-.3,5),
 (232,1.18,.490,.23,545,.61,.11,42,46,6,3, .7,5),
 (208, .95,.465,.39,315,.89,.19,28,30,4,3, .2,7),
 (172,1.08,.478,.33,245,.70,.09,35,47,4,4, .5,4),
 (228, .88,.488,.49,490,.44,.18,40,29,5,3, .1,6),
 (204,1.02,.475,.27,385,.58,.15,31,40,4,4,-.2,7),
]

def norm(x):
    return np.linalg.norm(x,axis=-1)

def unit(x):
    return x/norm(x)[...,None]

def sphere(n, rng):
    i=np.arange(n)
    z=1-(2*i+1)/n
    t=i*np.pi*(3-np.sqrt(5))+rng.uniform(0,6)
    r=np.sqrt(1-z*z)
    return unit(np.c_[r*np.cos(t),r*np.sin(t),z]+rng.normal(0,.016,(n,3)))

def edges(x,t):
    return x[t[:,1:]]-x[t[:,0,None]]

def anatomy(ns,aspect,rng):
    # Tetrahedralize in normalized coordinates before tapered lobe distortion.
    s=sphere(ns,rng)
    u=np.concatenate([s,.735*sphere(ns//2,rng),.46*sphere(ns//5,rng),
                      .205*sphere(9,rng),np.zeros((1,3))])
    d=Delaunay(u)
    t=d.simplices.copy()
    f=d.convex_hull.copy()
    x,y,z=u.T
    notch=np.exp(-((x-.22)/.23)**2-((y+.67)/.42)**2)
    v=np.c_[99*x+7*y*z, 72*y*(1-.24*x)+10*notch,
            53*aspect*z*(1-.31*x+.07*y)+10*x*y-9*x*x+5*notch]
    v*=rng.uniform(.92,1.08,3)
    if np.max(np.linalg.cond(edges(v,t))) > 120 or np.any(np.linalg.det(edges(v,t))*np.linalg.det(edges(u,t))<=0):
        return anatomy(ns,aspect,rng)
    neg=np.linalg.det(edges(v,t))<0
    t[neg]=t[neg][:,[0,2,1,3]]
    normals=np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]])
    neg=(normals*v[f].mean(1)).sum(1)<0
    f[neg]=f[neg][:,[0,2,1]]
    return v,t,f,norm(normals)*.5

def stiffness(x,t,ns,nu,tau):
    e=edges(x,t)
    vol=np.linalg.det(e)/6
    g=np.linalg.inv(e).transpose(0,2,1)
    g=np.concatenate([-g.sum(1,keepdims=True),g],axis=1)
    mu=.5/(1+nu)
    lam=2*mu*nu/(1-2*nu)
    blocks=(lam*np.einsum('tia,tjb->tiajb',g,g)+
            mu*np.einsum('tib,tja->tiajb',g,g)+
            mu*np.einsum('tij,ab->tiajb',g@g.transpose(0,2,1),np.eye(3)))
    idx=(3*t[:,:,None]+np.arange(3)).reshape(-1,12)
    vals=blocks.reshape(-1,12,12)*vol[:,None,None]
    K=coo_matrix((vals.ravel(),(np.repeat(idx,12,axis=1).ravel(),
                  np.tile(idx,(1,12)).ravel())),shape=(3*len(x),)*2).tocsc()
    return K+diags(np.repeat(tau*(np.arange(len(x))<ns),3)),vol

def create(i):
    rng=np.random.default_rng(804661+9011*i)
    ns,aspect,nu,cov,count,noise,out,l0,l1,a0,a1,bias,shift=CASES[i]
    x,t,f,area=anatomy(ns,aspect,rng)
    n=len(x)
    tau=.01
    K,vol=stiffness(x,t,ns,nu,tau)
    lu=splu(K)
    # Contact patches with friction, balanced about all six free-body modes.
    s=x[:ns]
    w=np.bincount(f.ravel(),np.repeat(area/3,3))
    rigid=np.stack([np.tile(d,(ns,1)) for d in np.eye(3)]+
                   [np.cross(d,s) for d in np.eye(3)],axis=2).reshape(-1,6)
    axes=unit(rng.normal(size=(2,3))*.46+[[0,0,1],[.35,.6,.8]])
    modes=[]
    for j,(length,amp) in enumerate([(l0,a0),(l1,a1)]):
        load=np.zeros((ns,3))
        for h in range(5+i%4):
            center=s[rng.integers(ns)]
            r=length*rng.uniform(.81,1.18,3)
            patch=np.exp(-.5*(((s-center)/r)**2).sum(1))
            load+=patch[:,None]*(axes[j]+rng.normal(0,.095,3))*(-1)**h*rng.uniform(.6,1.5)
        W=w.repeat(3)
        fit=np.linalg.solve(rigid.T@(W[:,None]*rigid),rigid.T@(W*load.ravel()))
        b=np.zeros(3*n)
        b[:3*ns]=W*(load.ravel()-rigid@fit)
        u=lu.solve(b).reshape(n,3)
        u*=amp/np.sqrt(np.mean(norm(u)**2))
        modes.append(u)
    modes=np.array(modes)
    # Limit deformation where the thin edges of a lobe would collapse.
    inv=np.linalg.inv(edges(x,t))
    G=np.array([inv@edges(u,t) for u in modes])
    scale=max(np.max(norm((G[0]+h*G[1]).reshape(-1,9))) for h in [-1,1])
    modes*=min(1,.57/scale)
    for j,d in enumerate([shift,1.6]):
        rot=unit(rng.normal(size=3))*rng.uniform(.025,.09)/(1+j)
        modes[j]+=np.cross(rot,x)+unit(rng.normal(size=3))*d
    dump=io.StringIO()
    print(n,ns,len(t),len(f),6,1,nu,tau,file=dump)
    for data in (axes,x,t,f):
        np.savetxt(dump,data,fmt='%d' if data.dtype.kind=='i' else '%.17g')
    view=sphere(6,rng)
    view[:,2]+=bias
    centers=x[f].mean(1)
    phases=rng.permutation([-1.,-.83,-.48,.46,.86,1.])
    sigmas=[]
    for k,h in enumerate(phases):
        y=x+modes[0]+h*modes[1]
        vis=unit(centers)@unit(view[k])
        cells=np.argsort(-vis)
        keep=cells[:np.searchsorted(np.cumsum(area[cells]),area.sum()*cov)+1]
        p=area[keep]*(.18+rng.random(len(keep))**2)
        m=int(count*rng.uniform(.81,1.19))
        tri=rng.choice(keep,m,p=p/p.sum())
        q=np.einsum('ij,ijk->ik',rng.dirichlet([1,1,1],m),y[f[tri]])
        sigma=noise*rng.uniform(.67,1.35)
        sigmas.append(sigma)
        q+=rng.normal(0,sigma,q.shape)
        # Shifted returns and a spatially coherent foreign patch.
        cut=int(out*m)
        q[:cut]+=rng.normal(0,8,(cut,3))
        q[:cut//2]=q[-1]+rng.normal(0,4,(cut//2,3))+view[k]*rng.choice([-11,11])
        rng.shuffle(q)
        print(h,sigma,m,file=dump)
        np.savetxt(dump,q,fmt='%.17g')
    targets=rng.choice(len(t),256,p=vol/vol.sum())
    bary=rng.dirichlet([2]*4,len(targets))
    return dump.getvalue().encode(), (x,ns,t,f,area,K,vol,modes,targets,bary,phases,np.mean(sigmas))
