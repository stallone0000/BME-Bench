import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial.transform import Rotation

# surface, core, nu, contact width, response rms, bulk scale, crop, noise, contamination
regimes = {
    'oblique': (125,100,.463,40,.56,4.,.58,.158,.055),
    'occlusion': (140,112,.475,43,.52,2.5,.44,.155,.07),
    'stiff': (156,133,.49,38,.55,3.,.62,.16,.09),
    'cluster': (134,96,.45,41,.55,2.,.64,.16,.18),
    'focal': (150,125,.467,32,.57,3.,.65,.15,.06),
    'heteroscedastic': (128,114,.48,44,.51,3.,.64,.17,.075)
}
names = list(regimes)*2

def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)

def edges(x,t):
    return x[t[:,1:]]-x[t[:,:1]]

def normal(x,f):
    a,b=edges(x,f).transpose(1,0,2)
    return np.cross(a,b)

def mesh(r,s,i):
    j=np.arange(s)
    z=(2*j+1)/s-1
    a=j*np.pi*(3-5**.5)
    q=np.sqrt(1-z*z)
    skin=unit(np.c_[q*np.cos(a),q*np.sin(a),z]+r.normal(0,.026,(s,3)))
    pool=unit(r.normal(size=(5000,3)))*r.random((5000,1))**(1/3)
    d=np.minimum(1-np.linalg.norm(pool,axis=1),1)
    core=[]
    for _ in range(i):
        p=pool[d.argmax()]
        core.append(p)
        d=np.minimum(d,np.linalg.norm(pool-p,axis=1))
    pts=np.vstack([skin,core])
    tri=Delaunay(pts)
    t=tri.simplices.copy()
    f=tri.convex_hull.copy()
    assert set(f.ravel())==set(range(s))
    x,y,z=pts.T
    X=np.c_[105*x,73*y*(1-.18*x),52*z*(1-.28*x)+11*x*y+10*x*x]
    X*=r.uniform(.92,1.09,3)
    X=X@Rotation.random(random_state=r).as_matrix()
    neg=np.linalg.det(edges(pts,t))<0
    t[neg]=t[neg,::-1][:,[1,0,2,3]]
    assert np.linalg.det(edges(X,t)).min()>0
    rev=(normal(pts,f)*pts[f[:,0]]).sum(1)<0
    f[rev]=f[rev,::-1]
    return X,t,f

def stiffness(X,t,s,nu):
    D=edges(X,t)
    vol=np.linalg.det(D)/6
    g=np.linalg.inv(D).transpose(0,2,1)
    g=np.concatenate([-g.sum(axis=1,keepdims=True),g],axis=1)
    mu=.5/(1+nu)
    lam=2*mu*nu/(1-2*nu)
    A=lam*np.einsum('tia,tjb->tiajb',g,g)
    A+=mu*np.einsum('tib,tja->tiajb',g,g)
    A+=mu*np.einsum('tik,tjk,ab->tiajb',g,g,np.eye(3))
    idx=(3*t[:,:,None]+np.arange(3)).reshape(-1,12)
    rows,cols=np.broadcast_arrays(idx[:,:,None],idx[:,None,:])
    K=coo_matrix(((A.reshape(-1,12,12)*vol[:,None,None]).ravel(),
                  (rows.ravel(),cols.ravel())),shape=(3*len(X),)*2)
    return (K+diags(np.repeat(np.arange(len(X))<s,3)*.01)).tocsc(),vol

def generate(k):
    r=np.random.default_rng(471993+701*k+int(k in (1,11)))
    s,i,nu,w,amp,bulk,crop,noise,bad=regimes[names[k]]
    X,t,f=mesh(r,s,i)
    K,vol=stiffness(X,t,s,nu)
    solve=splu(K).solve
    axis=unit(r.normal(size=(2,3)))
    B=np.column_stack([np.tile(np.eye(3),(s,1)),
                       np.stack([np.cross(X[:s],v).ravel() for v in np.eye(3)],1)])
    Q=np.linalg.qr(B)[0]
    fields=[]
    for v in axis:
        force=np.zeros((s,3))
        for p in X[r.choice(s,9,replace=False)]:
            direction=v*r.choice([-1,1])+r.normal(0,.19,3)
            force+=r.uniform(.5,1.5)*direction*np.exp(-np.sum((X[:s]-p)**2,1,keepdims=True)/(2*(w*r.uniform(.9,1.13))**2))
        b=force.ravel()
        u=solve(np.pad(b-Q@(Q.T@b),(0,3*i))).reshape(-1,3)
        u*=amp/np.sqrt(np.mean((u*u).sum(1)))
        u+=bulk*unit(r.normal(size=3))+np.cross(X,.024*unit(r.normal(size=3)))
        fields.append(u)
    U=np.array(fields)
    h=r.permutation([-1,-.92,-.45,.47,.93,1])
    area=np.linalg.norm(normal(X,f),axis=1)
    centers=X[f].mean(1)
    views=Rotation.random(random_state=r).apply(np.vstack([np.eye(3),-np.eye(3)]))
    blind=centers@unit(r.normal(size=3))
    visible=blind<np.quantile(blind,.978)
    lines=[f'{len(X)} {s} {len(t)} {len(f)} 6 1 {nu} 0.01']
    def add(arr):
        lines.extend(' '.join(map(str,row)) for row in arr.tolist())
    for arr in (axis,X,t,f): add(arr)
    for j,level in enumerate(h):
        Y=X+U[0]+level*U[1]
        m=int(r.integers(710,801))
        sigma=max(.15,noise*r.uniform(.95,1.07))
        if names[k]=='heteroscedastic' and j==2: sigma=1.75
        score=centers@views[j]
        prob=area*visible*(score>np.quantile(score,1-crop))*r.uniform(.65,1.35,len(f))
        faces=r.choice(len(f),m,p=prob/prob.sum())
        cloud=np.einsum('mi,mij->mj',r.dirichlet(np.ones(3),m),Y[f[faces]])
        cloud+=r.normal(0,sigma,cloud.shape)
        count=int(m*bad)
        cloud[:count//2]=r.uniform(-115,115,(count//2,3))
        cloud[count//2:count]=cloud[-1]+unit(cloud[-1])*16+r.normal(0,2,(count-count//2,3))
        r.shuffle(cloud)
        assert abs(cloud).max()<300
        lines.append(f'{level} {sigma} {m}')
        add(cloud)
    fid=t[r.choice(len(t),256,p=vol/vol.sum())]
    weights=r.dirichlet(np.ones(4),256)
    return ('\n'.join(lines)+'\n').encode(),(X,s,t,f,K,vol,U,h,area,fid,weights)
