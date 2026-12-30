def markers(p):
    good = np.where(p.marker[:,:,None,:] == p.bits.T[None,:,:,None],
                    1-p.error[:,:,None,:], p.error[:,:,None,:])
    mask = p.marker[:,:,None,:] >= 0
    normal = np.where(mask, good, 1.).prod(1)
    reversed_phase = np.where(mask, 1-good, 1.).prod(1)
    return (1-p.flip[:,None])*normal + p.flip[:,None]*reversed_phase


def configs(p):
    # Each base-four digit indexes one sibling's transmitted pair.
    n = p.bits.shape[1]
    codes = p.bits @ (4**np.arange(n-1,-1,-1))
    address = 2*codes[:,None] + codes[None,:]
    permutation = address[None] ^ (np.arange(4)[:,None,None]*((4**n-1)//3))
    a,b = p.orient.T
    weights = np.column_stack([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b])
    shift = np.column_stack([p.slip*.5, 1-p.slip, p.slip*.5])
    return permutation, weights, shift


def families(row, bias):
    """Joint repeat likelihood by tuple of inherited length indices and shared offset."""
    product = bias[None,:]
    for child in row:
        product = (product[:,None,:]*child[None,:,:]).reshape(-1,3)
    return product


def normalize(a):
    return a / a.sum()


def infer(panel, evidence):
    p = panel
    like, conditional = evidence
    T,N = p.valid.shape
    K = len(p.bits)
    perm, weight, shift = configs(p)
    snp = markers(p)
    obs = snp[:,:,0,None] * snp[:,None,:,1]
    repeats = np.empty_like(obs)
    for t in range(T):
        local = families(like[t],shift[t]).sum(-1)
        repeats[t] = (weight[t] @ local[perm.ravel()].reshape(4,-1)).reshape(K,K)
    obs *= repeats
    r = p.switch[:,:,None,None]
    trans = r**p.changes * (1-r)**(N-p.changes)
    forward = np.empty_like(obs)
    forward[0] = normalize(obs[0])
    for t in range(1,T):
        dad,mom = trans[t]
        forward[t] = normalize(obs[t] * (dad @ forward[t-1] @ mom))
    future = np.ones((K,K))
    origin = np.empty((T,N,2))
    interval = np.zeros_like(origin)
    event = np.empty((T,N,13))
    mismatch = (p.bits[:,None,:] != p.bits[None,:,:]).reshape(-1,N).astype(float)
    for t in reversed(range(T)):
        posterior = normalize(forward[t]*future)
        origin[t,:,0] = posterior.sum(1) @ p.bits
        origin[t,:,1] = posterior.sum(0) @ p.bits
        # Remove the locus factor before assigning posterior mass to phases and offsets.
        cavity = (posterior / repeats[t]).ravel()
        mass = np.zeros(K*K)
        for q in range(4):
            mass[perm[q].ravel()] += weight[t,q]*cavity
        pair = mass[:,None]*families(like[t],shift[t])
        for j in range(N):
            marg = pair.reshape(4**j,4,-1,3).sum(axis=(0,2))
            event[t,j] = marg.ravel() @ conditional[t,j].reshape(12,13)
        if t:
            dad,mom = trans[t]
            left = forward[t-1]
            right = obs[t]*future
            mid = right @ mom
            for side,adj in enumerate([dad*(left @ mid.T), mom*(left.T @ dad @ right)]):
                interval[t,:,side] = normalize(adj).ravel() @ mismatch
            future = normalize(dad @ mid)
    event[~p.valid] = np.eye(13)[0]
    return tuple(a.clip(0.,1.) for a in (origin,interval,event))
