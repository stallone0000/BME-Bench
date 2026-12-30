import itertools
import functools

@functools.lru_cache(None)
def library(d,k):
    idx = np.array(list(itertools.combinations(range(d),k)))
    ptr = np.zeros((len(idx),2**k,d),np.float32)
    ptr[np.arange(len(idx))[:,None],:,idx] = np.array(list(itertools.product([-1,1],repeat=k))).T
    return ptr.reshape(-1,d)


PERM = np.array(list(itertools.permutations(range(3))))


def predict(case, z):
    x = np.concatenate((case['tf'].repeat(3,axis=1),np.tile(case['re'],(1,3,1))),2)
    n = len(x)
    x = x.reshape(n*9,-1)
    D = case['direction']
    hot = np.flatnonzero(np.any(D,axis=1))
    pre = x @ case['w'].T + case['b']
    fixed = pre.clip(0)
    fixed[:,hot] = 0
    base = fixed @ case['v'].T + case['c']
    change = (x[:,None,:]*D[hot]).reshape(-1,x.shape[1])
    out = []
    for lo in range(0,len(z),256):
        dz = (z[lo:lo+256] @ change.T).reshape(-1,n*9,len(hot))
        mid = (dz + pre[:,hot]).clip(0) @ case['v'][:,hot].T
        out.append(((mid + base).clip(0) @ case['u'].T).reshape(-1,n,3,3))
    return np.concatenate(out).transpose(1,2,3,0) + case['h'][0]


# One path records the index of the network deposited at each release,
# the last pulse, and the two conserved cohort distributions.
def atlas(case):
    d = case['w'].shape[1]
    t = d//2
    Z = library(d,int(case['k'])).astype(float)
    D = case['direction']
    Q = (D.T@D)*graph(case['motif']).numpy()*case['smooth']
    Q += np.diag((D**2*case['precision']).sum(0))
    lp = -.5*((Z@Q)*Z).sum(1)
    W = case['w'] + D*Z[:,None,:]
    norm = np.sqrt((W**2).sum(1))
    W /= (norm + norm.mean(1,keepdims=True)*1.e-6)[:,None,:]
    B = W[:,:,:t].transpose(0,2,1) @ W[:,:,t:]
    power = 3**np.arange(d)
    lut = np.empty(3**d, int)
    lut[((Z+1)@power).astype(int)] = np.arange(len(Z))
    return Z, np.exp(lp-lp.max()), B.reshape(len(Z),-1), power, lut


def branch(case, bank, paths):
    Z, prior, B, power, lut = bank
    e = case['epoch']
    if e == 0:
        m = len(Z)
        H = np.zeros((m,6))
        H[:,0] = 1.
        return (np.arange(m)[:,None], np.zeros(m,int), H, H.copy(),
                np.repeat(case['start']*.5,2)[:,None]*prior)
    history, mode, H, O, p = paths
    if e == 1:
        m = len(Z)
        left = np.argsort(-p.sum(0))[:max(1,9000//m)]
        parents = left.repeat(m)
        child = np.tile(np.arange(m),len(left))
        pulse = mode[parents]
        prob = prior[child]
    else:
        old = history[:,-2]
        scores = case['bias'][mode] + B[old] @ case['drive'].reshape(3,-1).T
        prob = np.exp(scores - scores.max(1,keepdims=True))
        prob = (prob / prob.sum(1,keepdims=True)).ravel()
        parents = np.arange(len(mode)).repeat(3)
        pulse = np.tile(np.arange(3),len(mode))
        code = np.einsum('mi,mij,j->m',Z[old[parents]],case['programs'][pulse].transpose(0,2,1),power)
        child = lut[code.astype(int)+power.sum()]
    return (np.column_stack((history[parents],child)),pulse,H[parents],O[parents],
            np.ascontiguousarray(p[:,parents])*prob)


def trim(paths, width):
    p = paths[-1]
    mass = p.sum(0)
    idx = np.flatnonzero(mass > mass.max()*1.e-12)
    if len(idx)>width:
        idx = np.argpartition(-mass,width)[:width]
    if not len(idx):
        raise ArithmeticError('empty filter')
    if len(idx) < len(mass):
        paths = tuple(x[idx] for x in paths[:-1]) + (np.ascontiguousarray(p[:,idx]),)
    paths[-1][:] /= paths[-1].sum()
    return paths


def packets(case, Z):
    pred = predict(case,Z)
    mu = case['tf'] @ case['load']
    inv = np.linalg.inv(np.linalg.cholesky(case['cov']))
    e = case['epoch']
    for g in range(len(mu)):
        T = None
        if e or g:
            M = case['move'][g-1] if g else case['bridge']
            T = M.T.repeat(2,axis=0).repeat(2,axis=1)*.5
            adj = np.diag(M)*(case['keep'][g]-.5)
            T.flat[::13] += adj.repeat(2)
            T[::2,1::2] -= np.diag(adj)
            T[1::2,::2] -= np.diag(adj)
        re = case['re'][g,PERM]
        dist = np.where(re!=0,(re-mu[g])/case['scatter'],0)
        reg = -.5*(dist**2).sum((1,2))
        retention = np.vstack((case['retain'][g],case['alternate'][:,g]))
        yield (e,T,reg,retention,pred[g].reshape(9,-1),inv[g],float(case['burst']),
               case['y'][g],case['shift'][g],case['tap_shift'][g],case['rho'][g],case['scale'][g])


PAIRING = PERM + 3*np.arange(3)

def advance(paths, packet, echo=None):
    e,T,reg,retain,F,inv,burst,y,shift,ts,rho,scale = packet
    history, mode, H, O, p = paths
    if T is not None:
        p = T @ p
    a,b = retain[mode].T[:, :, None]
    H = H*a
    H[:,e] += 1.-a[:,0]
    O = O*b+H*(1.-b)
    f = F[:,history]
    outlet = np.einsum('imj,mj->im', f,O[:,:e+1])[PAIRING]
    res = inv @ (outlet-y[:,None])
    drift = inv @ shift
    q = (res**2).sum(1)+drift@drift
    cross = drift @ res
    dim = 3
    if echo is not None:
        head = np.einsum('imj,mj->im', f,H[:,:e+1])[PAIRING]
        err = (inv @ (head-echo[:,None])/scale-rho*res)
        delta = inv @ ts/scale-rho*drift
        q += ((err**2).sum(1)+delta@delta)/(1.-rho**2)
        cross += (delta @ err)/(1.-rho**2)
        dim = 6
    sq = np.stack([q-2*cross,q+2*cross],axis=1).reshape(p.shape)
    # Rescale on supported states, including exact-zero transition rows.
    logreg = np.repeat(reg,2)[:,None]
    good = logreg-.5*sq if burst < 1 else None
    bad = logreg-sq/32 if burst > 0 else None
    best = bad if burst else good
    peak = best.max(where=p>0,initial=-np.inf)
    like = 0.
    if good is not None:
        like = (1-burst)*np.exp(np.minimum(good-peak,0.))
    if bad is not None:
        like += (burst/4**dim)*np.exp(np.minimum(bad-peak,0.))
    return trim((history,mode,H,O,p*like),1000)


def infer(case):
    st = case['state']
    if not st:
        st['bank'] = atlas(case)
    bank = st['bank']
    Z = bank[0]
    paths = st.get('paths')
    # Close the previous release with its two delayed upstream records.
    for packet,echo in zip(st.get('pending',()),case['echo']):
        paths = advance(paths,packet,echo)
    if paths is not None:
        paths = trim(paths,320)
    paths = branch(case,bank,paths)
    groups = list(packets(case,Z))
    for packet,echo in zip(groups,case['echo'][2:]):
        paths = advance(paths,packet,echo)
    st['paths'],st['pending'] = paths,groups[-2:]
    for packet in groups[-2:]:
        paths = advance(paths,packet)
    marginal = np.bincount(paths[0][:,-1],weights=paths[-1].sum(0),minlength=len(Z))
    return marginal @ Z
