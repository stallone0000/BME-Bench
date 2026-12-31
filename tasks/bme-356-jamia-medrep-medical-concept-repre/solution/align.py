"""Cross-site inference on matched concept families."""
from functools import lru_cache
from itertools import combinations, permutations
import numpy as np
from scipy.special import softmax


def T(x):
    return x.swapaxes(-1,-2)


def summarize(self, features, adjacency, visits, tokens):
    x = features.astype(float).reshape(-1,10,24)
    f = len(x)
    # Preserve cross-domain utilization distributions and same-assay dynamics
    # separately so that a persistent diagnosis is not a spurious mapping cue.
    counts = np.zeros((f//4,4,4,10,10))
    transition = np.zeros((f//4,10,10))
    group = visits[:,0,0]//40
    v = visits%10
    np.add.at(transition,(group,v[:,0,2],v[:,1,2]),1)
    for d in range(4):
        for e in range(d):
            for s in range(2):
                np.add.at(counts[:,d,e],(group,v[:,s,d],v[:,s,e]),1)
            counts[:,e,d] = T(counts[:,d,e])
    # Account for the systematic contribution from the ontology.
    a = adjacency.astype(float)
    scale = (12+a.sum(1))**-.5
    delta = (a+np.eye(len(a))*12)*scale[:,None]*scale[None,:]-np.eye(len(a))
    z = x.reshape(len(a),-1)
    q = delta@z
    z = z-1.15*q+1.35*(delta@q)
    return z.reshape(x.shape), a, counts, transition+T(transition)


@lru_cache(None)
def lattice(n):
    # Subset states for summing injective assignments of all free rows.
    layers = []
    prev = {():0}
    for size in range(1,n+1):
        curr = list(combinations(range(n),size))
        parent = np.array([[prev[s[:i]+s[i+1:]] for i in range(size)] for s in curr])
        layers.append((parent,np.array(curr)))
        prev = {s:i for i,s in enumerate(curr)}
    return layers


def match(logits, feasible):
    rows,cols = np.where(feasible.any(2))[1],np.where(feasible.any(1))[1]
    batch = np.arange(len(feasible))[:,None,None]
    ix = (batch,rows.reshape(len(batch),-1,1),cols.reshape(len(batch),1,-1))
    cost = logits[ix]
    n = cost.shape[1]
    weight = np.exp((cost-cost.max(2,keepdims=True)).clip(-45,0))
    z = [np.ones((len(cost),1))]
    for i,(parent,column) in enumerate(lattice(n)):
        z.append((z[-1][:,parent]*weight[:,i,column]).sum(2))
    # Derivatives of log permanent with respect to scores give marginals.
    grad = 1/z.pop()
    post = np.zeros_like(weight)
    for i in reversed(range(n)):
        parent,column = lattice(n)[i]
        flow = grad[:,:,None]*weight[:,i,column]
        mass = flow*z[-1][:,parent]
        for j in range(n):
            post[:,i,j] = mass[:,column==j].sum(1)
        grad = flow.reshape(len(cost),-1)[:,parent.ravel().argsort()].reshape(len(cost),z.pop().shape[1],-1).sum(2)
    p = np.zeros_like(logits)
    p[ix] = post
    return p


@lru_cache(None)
def orders(n):
    return np.array(list(permutations(range(n))))


def lab_paths(pins, transition):
    # Posterior on complete assay orderings. Allow for abrupt retests.
    result = []
    for known,counts in zip(pins[2::4],transition):
        free = np.where(known<0)[0]
        path = np.empty((len(orders(len(free))),10),int)
        path[:,known[known>=0]] = np.where(known>=0)[0]
        path[:,np.setdiff1d(np.arange(10),known)] = free[orders(len(free))]
        base = (counts[path[:,1:],path[:,:-1]]*1.08).sum(1)
        result.append((path,base))
    return result


def assay(logits, paths):
    answers = []
    for score,(path,base) in zip(logits,paths):
        weights = softmax(base+score[path,np.arange(10)].sum(1))
        answers.append([np.bincount(v,weights,minlength=10) for v in path.T])
    return T(np.array(answers))


def context(c,d,p):
    # Affinity of conditional usage patterns after uncertain transport.
    r = p.reshape(-1,4,10,10)
    mapped = d @ r[:,None]
    def profile(v):
        q = np.sqrt(v+.65)
        q /= np.linalg.norm(q,axis=-1,keepdims=True)
        return q-q.mean(3,keepdims=True)
    return (profile(mapped)@T(profile(c))).sum(2).reshape(-1,10,10)


def edges(a,b,p):
    mapped = (b.reshape(len(b),len(p),10)[:, :,None,:]@p).reshape(b.shape)
    return (mapped.reshape(len(p),10,-1)@T(a.reshape(len(p),10,-1)))


def crosswalk(self, reference, external, pins):
    x,a,c,_ = reference
    y,b,d,serial = external
    paths = lab_paths(pins,serial)
    known = np.eye(10)[pins]*(pins>=0)[...,None]
    feasible = (pins<0)[...,None] & (known.sum(1)==0)[:,None,:]
    p = known+feasible/8
    mx,my = x.mean(1),y.mean(1)
    x = x-mx[:,None]
    y = y-my[:,None]
    base = my.T@mx*1.7+(T(y)@known@x).sum(0)
    for k in range(9):
        # Remove the target family from the alignment fit.
        fit = T(y)@(p-known)@x
        u,_,v = np.linalg.svd(base+min(k/4,.76)*(fit.sum(0)-fit))
        text = y@(u@v)@T(x)
        graph = edges(a,b,p)
        uses = context(c,d,p)
        logits = (text*.63+2.15*graph+5.5*uses)*min(1,.68+.1*k)
        proposal = match(logits,feasible)+known
        if k in (0,3,8):
            lab = assay(logits[2::4],paths)
        proposal[2::4] = lab
        p = .2*p+.8*proposal if k<8 else proposal
    p = np.where(feasible,.999*p+.001/8,known)
    return p/p.sum(2,keepdims=True)
