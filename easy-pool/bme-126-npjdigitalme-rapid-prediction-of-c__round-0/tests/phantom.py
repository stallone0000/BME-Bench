import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# radius, height, twist, dropout, jitter, sign probability, registration scale
REGIMES = {
    'short': (31,60,1,.08,.39,.5,4),
    'elongated': (25,88,.8,.06,.37,.45,5),
    'dilated': (39,78,1,.09,.4,.72,5),
    'reverse': (32,75,-1,.1,.41,.3,5),
    'late': (30,77,1.2,.11,.39,.9,6),
    'early': (31,70,.7,.09,.4,.1,5),
    'drift': (33,73,.9,.08,.37,.52,7),
    'loss': (32,80,1,.18,.36,.42,4),
    'jitter': (35,76,.8,.05,.5,.55,4),
    'slow_sector': (30,72,1,.07,.38,.64,5),
    'low_twist': (32,79,.14,.09,.4,.34,6),
    'dense': (34,81,1.3,.1,.4,.5,5)
}


def coefficients(c):
    i,j = c['edges'].T
    v = c['xyz'][i]-c['xyz'][j]
    def term(k):
        metric = np.eye(3)-.8*c['moment'][k]
        length = np.sqrt(np.einsum('ei,eij,ej->e',v,metric,v))
        return length[:,None]*c['fractions'][k]
    return (term(i)+term(j))/1.5


def arrivals(c,coef,d,sites):
    i,j = c['edges'].T
    n = len(c['xyz'])
    graph = csr_matrix((coef@(1/np.sqrt(d)),(i,j)),shape=(n,n))
    return 6+dijkstra(graph,directed=False,indices=sites)


def maps(c,coef,d,focus):
    t = arrivals(c,coef,d,np.r_[focus,c['leads']])
    t[1:] = np.minimum(t[0],t[1:]+c['delay'][:,None])
    return t


def heart(name,seed,project):
    r = np.random.default_rng(seed)
    radius,height,twist,drop,jitter,positive,scale = REGIMES[name]
    m = 30 if name=='dense' else int(r.integers(23,28))
    h = int(r.integers(15,19))
    n = 3*h*m
    layer,row,col = np.indices((3,h,m)).reshape(3,-1)[:,r.permutation(n)]
    a = (col+.25*row+r.uniform(-.16,.16,n))*2*np.pi/m
    b = (.8+row+r.uniform(-.15,.15,n))*1.65/h
    depth = layer*r.uniform(3.8,5.2)
    x,y = np.cos(a),np.sin(a)
    rho = (radius+depth)*np.sin(b)*(1+.07*np.sin(3*a+b))
    xyz = np.stack([x*rho+4*np.cos(b),y*rho*r.uniform(.78,.99),
                    -(height+depth)*np.cos(b)],1)
    # Local grid diagonals, including oblique transmural segments.
    idx = np.empty((3,h,m),int)
    idx[layer,row,col] = np.arange(n)
    parts = []
    for u,v,w in [(0,0,1),(0,1,0),(0,1,1),(0,1,-1),(1,0,0),
                  (1,0,1),(1,0,-1),(1,1,0),(1,-1,0),(1,1,-1),(1,-1,1)]:
        ok = (layer+u<3)&(row+v>=0)&(row+v<h)
        parts.append(np.stack([np.where(ok)[0],idx[layer[ok]+u,row[ok]+v,(col[ok]+w)%m]],1))
    edges = r.permutation(np.vstack(parts))
    flip = r.random(len(edges))<.5
    edges[flip] = edges[flip,::-1]
    cloud = xyz+r.normal(0,.75,xyz.shape)
    angle = twist*(1-layer)+r.normal(0,.14,n)
    fibers = np.stack([-y,x,np.zeros(n)],1)*np.cos(angle[:,None])
    fibers += np.stack([x*np.cos(b),y*np.cos(b),np.sin(b)],1)*np.sin(angle[:,None])
    fibers *= r.choice([-1,1],(n,1))
    sector = ((a+.35*np.cos(b)+r.uniform(0,6))%(2*np.pi)*3/np.pi).astype(int)
    frac = .97*np.eye(6)[sector]+.005
    pairs = np.stack([np.repeat(np.arange(n),6),cKDTree(cloud).query(xyz,k=6)[1].ravel()])
    moment,fractions = project(*map(torch.as_tensor,(xyz,cloud,fibers,frac,pairs)),2.6)
    inner = np.where(layer==0)[0]
    foci = r.choice(inner,int(r.integers(120,301)),replace=False)
    probes = r.choice(inner,2,replace=False)
    focus = int(r.choice(np.setdiff1d(foci,probes)))
    leads = r.choice(np.where(layer==2)[0],int(r.integers(12,65)),replace=False)
    delay = r.uniform(0,12,len(leads))
    delay[:2] = [0,12]
    contacts = r.choice(inner,int(r.integers(210,241)),replace=False)
    c = dict(xyz=xyz,edges=edges,moment=moment,fractions=fractions,
             foci=foci,probes=probes,leads=leads,delay=delay,contacts=contacts)
    d = r.uniform(.55,1.85,6)
    if name=='slow_sector':
        d[r.permutation(6)[:2]] = [.19,2.]
    coef = coefficients(c)
    clean = arrivals(c,coef,d,np.r_[focus,probes])[:,contacts].T
    p = xyz[contacts]
    kernel = np.exp(-np.sum((p[:,None]-p)**2,2)/200)
    shift = scale*(np.linalg.cholesky(.72*kernel+.28*np.eye(len(p)))@r.normal(size=len(p)))
    shape = clean.shape+(3,)
    offsets = r.uniform(4,27,shape)*np.where(r.random(shape)<positive,1,-1)
    present = r.random(clean.shape)>=drop
    offsets[:,:,0][present] = r.normal(0,jitter,present.sum())
    labels = np.where(present,(offsets<offsets[:,:,:1]).sum(2),-1)
    c['picks'] = np.sort(clean[:,:,None]+shift[:,None,None]+offsets,axis=2)
    return c,(focus,d,labels,coef,maps(c,coef,d,focus))
