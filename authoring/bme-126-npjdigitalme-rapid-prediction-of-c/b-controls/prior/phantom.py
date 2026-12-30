import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

# Acquisition and wall parameters for four challenge strata
REGIMES = {
    'scar': (30,72,1,.14,1.0,.47,5),
    'reversal': (34,78,-1,.16,1.05,.28,6),
    'tachy': (32,74,.65,.15,1.1,.66,5),
    'remodel': (37,80,1.2,.18,1.05,.53,7),
}
COUNT = 10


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


def heart(name,seed,project):
    r = np.random.default_rng(seed)
    radius,height,twist,drop,jitter,positive,scale = REGIMES[name]
    m = int(r.integers(21,25))
    h = int(r.integers(13,16))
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
    # Avoid indistinguishable near-apex sites and colocated stimuli.
    foci = r.choice(inner[row[inner]>=2],int(r.integers(110,191)),replace=False)
    probes = np.array([r.choice(inner[row[inner]<4]),r.choice(inner[row[inner]>h-5])])
    train = np.array([r.choice(inner[(sector[inner]==k)&(row[inner]>=4)])
                      for k in r.permutation(6)])
    focus = int(r.choice(np.setdiff1d(foci,probes)))
    leads = r.choice(np.where(layer==2)[0],int(r.integers(12,17)),replace=False)
    delay = r.uniform(0,12,len(leads))
    delay[:2] = [0,12]
    contacts = r.choice(inner,int(r.integers(210,241)),replace=False)
    c = dict(xyz=xyz,edges=edges,moment=moment,fractions=fractions,
             foci=foci,probes=probes,leads=leads,delay=delay,contacts=contacts)
    d = r.uniform(.55,1.85,6)
    if name=='scar':
        d[r.permutation(6)[:2]] = [.25,1.95]
    coef = coefficients(c)
    clean = arrivals(c,coef,d,np.r_[focus,probes])[:,contacts].T
    p = xyz[contacts]
    kernel = np.exp(-np.sum((p[:,None]-p)**2,2)/200)
    shift = scale*(np.linalg.cholesky(.72*kernel+.28*np.eye(len(p)))@r.normal(size=len(p)))
    shape = clean.shape+(3,)
    offsets = r.uniform(2.2,19,shape)*np.where(r.random(shape)<positive,1,-1)
    present = r.random(clean.shape)>=drop
    offsets[:,:,0][present] = r.normal(0,jitter,present.sum())
    labels = np.where(present,(offsets<offsets[:,:,:1]).sum(2),-1)
    c['picks'] = np.sort(clean[:,:,None]+shift[:,None,None]+offsets,axis=2)
    gain = r.uniform(.14,.64,6)
    apd = fractions @ r.uniform(210,260,6)
    gaps = np.array([380,285,335,260,370,290])+r.uniform(-10,10,6)
    cycle = np.array([345,280,350,300,270])+r.uniform(-12,12,5)
    if name == 'tachy':
        cycle -= 18
    # A higher-output pulse buys shorter latency at the same electrode.
    modes = np.array([[0,0,0,0,0],[1,1,0,0,0],[1,0,0,0,1],
                      [0,1,0,1,0],[0,0,1,0,1],[0,0,0,1,1]])
    c.update(train=train, apd=apd, gaps=gaps, cycle=cycle, modes=modes,
             cost=r.uniform(1.05,1.6,len(leads)), budget=np.array([5.,4.,.005]))
    sim = Simulator(c,coef,d,gain)
    response = sim.calibrate()
    y = response[:,contacts].T
    noise = r.normal(0,.85,y.shape)
    bad = r.random(y.shape)<.16
    noise[bad] = r.uniform(-24,24,bad.sum())
    route = np.stack([r.permutation(len(p))%8 for _ in train],axis=1)
    skew = r.normal(0,3.5,(6,8))
    skew -= skew.mean(axis=1,keepdims=True)
    c['route'] = route
    c['telemetry'] = y+shift[:,None]+noise+skew[np.arange(6),route]
    return c,(focus,d,labels,coef,gain,shift,skew,response,sim.plan(focus))


class Simulator:
    def __init__(self,c,coef,d,gain):
        self.c = c
        self.d = d
        self.coef = coef
        self.base = coef @ (d**-.5)
        self.suscept = c['fractions'] @ gain
        self.i,self.j = c['edges'].T
        n = len(c['xyz'])
        self.graph = csr_matrix((np.arange(len(coef)),(self.i,self.j)),shape=(n,n))
        self.order = self.graph.data.copy()

    def step(self,prev,memory,dt,site,lead=None,delay=None):
        # Recovery sampled immediately before each new trigger.
        c = self.c
        state = .45*memory+.55/(1+np.exp((dt-c['apd']-prev)/24))
        load = self.suscept*state
        w = self.base*(1+.5*(load[self.i]+load[self.j]))
        self.graph.data = w[self.order]
        ids = site if lead is None else [site,lead]
        dist = dijkstra(self.graph,directed=False,indices=ids)
        if lead is not None:
            dist = np.minimum(dist[0],dist[1]+delay)
        return state,6+dist

    def calibrate(self):
        c = self.c
        prev = arrivals(c,self.coef,self.d,c['probes'][-1])
        memory = np.zeros_like(prev)
        beats = []
        for site,dt in zip(c['train'],c['gaps']):
            memory,prev = self.step(prev,memory,dt,site)
            beats.append(prev)
        return np.stack(beats)

    def plan(self,focus):
        c = self.c
        rest = arrivals(c,self.coef,self.d,focus)
        size = len(c['leads']),len(c['modes'])
        scores = np.full(size,np.inf)
        fields = np.zeros(size+rest.shape)
        cap,start,rate = c['budget']
        for j,lead in enumerate(c['leads']):
            history = {(): (np.zeros_like(rest), rest)}
            for k,mode in enumerate(c['modes']):
                prev,state,energy = rest,np.zeros_like(rest),start
                prefix = ()
                peaks = []
                for b,(boost,dt) in enumerate(zip(mode,c['cycle'])):
                    energy = min(cap,energy+rate*dt)-c['cost'][j]*(1+1.5*boost)
                    if energy<0:
                        break
                    prefix += (boost,)
                    if prefix not in history:
                        delay = c['delay'][j]*(1-.8*boost)
                        history[prefix] = self.step(prev,state,dt,focus,lead,delay)
                    state,prev = history[prefix]
                    fields[j,k] += prev/len(mode)
                    peaks.append(prev.max())
                else:
                    scores[j,k] = .6*np.mean(peaks)+.4*max(peaks)
        return rest,fields,scores
