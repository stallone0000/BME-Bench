# Binary digits in parental or tracking order.
PAIRS = (np.arange(4)[:,None] >> [1,0]) & 1


def phase_model(p):
    # The first two digits hold the last left endpoints on each side.
    # The other two digits hold the current assembly reversals.
    T = len(p.pos)
    write = np.zeros((T,2),int)
    ends,sides = np.where(p.bridge>=0)
    write[p.bridge[ends,sides],sides] = 1
    memory = np.repeat(PAIRS,4,axis=0)
    state = np.tile(PAIRS,(4,1))
    dest = np.where(write[:,None,None],state[None,None],memory[None,:,None])
    keep = (dest==memory[None,None]).all(-1)
    flip = p.flip[:,None,None]
    tr = keep*np.where(state[:,None]!=state,flip,1-flip).prod(-1)
    anchor = np.where(p.anchor[:,None]<0,1.,
                      np.where(p.anchor[:,None]==state,.955,.045))
    link = np.where(p.parity[:,None,None]<0,1.,
                    np.where(p.parity[:,None,None]==(memory[:,None]^state),.988,.012))
    return tr*anchor.prod(-1)[:,None,:]*link.prod(-1)


def factors(p,like):
    T,N = p.valid.shape
    K = len(p.bits)
    # Base-four addresses of listed pairs in a family, indexed by assembly flips.
    code = p.bits @ (4**np.arange(N-1,-1,-1))
    address = (2*code[:,None]+code).ravel()
    perm = np.arange(4)[:,None]*((4**N-1)//3) ^ address
    orient = np.where(PAIRS,p.orient[:,None],1-p.orient[:,None]).prod(-1)
    bias = np.column_stack([p.slip*.5,1-p.slip,p.slip*.5])
    assay = bias[:,None,None,:]
    for j in range(N):
        assay = (assay[:,:,:,None,:]*like[:,:,j,None]).reshape(T,4,-1,3)
    repeat = (assay.sum(-1)[:,:,perm]*orient[:,None,:,None]).sum(2)
    match = p.marker[:,:,None,:]==p.bits.T[None,:,:,None]
    snp = np.where(p.marker[:,:,None,:]<0,1.,
                   np.where(match,1-p.error[:,:,None,:],p.error[:,:,None,:])).prod(1)
    tag = p.link[:,p.tracked]
    g4 = np.where(PAIRS,1-tag[:,None],tag[:,None]).prod(-1)
    emission = repeat*g4[...,None]*(snp[:,:,0,None]*snp[:,None,:,1]).reshape(T,1,-1)
    # Mapping between local and canonical homolog states is an involution.
    complement = np.argmax(p.changes,axis=1)
    state = np.where(PAIRS[:,:,None],complement,np.arange(K))
    index = (K*state[:,0,:,None]+state[:,1,None,:]).reshape(4,-1)
    obs = emission[:,:,index].transpose(0,2,1,3).copy()
    return obs, index, repeat, orient, perm, assay


def normalize(a):
    return a/a.sum()


def infer(p,evidence):
    like,conditional = evidence
    T,N = p.valid.shape
    K = len(p.bits)
    obs,index,repeat,orient,perm,assay = factors(p,like)
    phase = phase_model(p)
    r = p.relay[:,None,None,:]
    relay = np.where(PAIRS[:,None]!=PAIRS,r,1-r).prod(-1)
    r = p.switch[:,:,None,None]
    trans = r**p.changes*(1-r)**(N-p.changes)
    mismatch = (p.bits[:,None]!=p.bits).reshape(-1,N).astype(float)

    # Keep phase memory, reversals, descendant states and two sibling sets distinct.
    fwd = np.empty((T,16,4,K*K))
    fwd[0] = normalize(phase[0,0,:,None,None]*np.tile(obs[0],(4,1,1)))
    for t in range(1,T):
        dad,mom = trans[t]
        a = dad @ fwd[t-1].reshape(64,K,K) @ mom
        b = relay[t] @ a.reshape(16,4,K*K)
        v = phase[t].T @ b.reshape(16,-1)
        fwd[t] = normalize(v.reshape(4,4,4,-1)*obs[t]).reshape(16,4,-1)
    future = np.ones_like(fwd[0])
    origin = np.empty((T,N,2))
    interval = np.zeros_like(origin)
    event = np.empty((T,N,13))
    for t in reversed(range(T)):
        post = normalize(fwd[t]*future)
        marginal = post.sum((0,1)).reshape(K,K)
        origin[t,:,0] = marginal.sum(1) @ p.bits
        origin[t,:,1] = marginal.sum(0) @ p.bits
        # Undo assembly switches before assigning local orientation, offset and calls.
        by_flip = post.reshape(4,4,4,-1).sum(0)
        local = sum(block[:,idx] for block,idx in zip(by_flip,index))
        cavity = local/repeat[t]
        mass = np.zeros_like(cavity)
        for w,idx in zip(orient[t],perm):
            mass[:,idx] += w*cavity
        listed = mass[...,None]*assay[t]
        for j in range(N):
            marg = listed.reshape(4,4**j,4,-1,3).sum((1,3))
            event[t,j] = marg.ravel() @ conditional[t,:,j].reshape(-1,13)

        if t:
            dad,mom = trans[t]
            b = (future.reshape(4,4,4,-1)*obs[t]).reshape(16,-1)
            a = phase[t] @ b
            right = (relay[t] @ a.reshape(16,4,-1)).reshape(64,K,K)
            left = fwd[t-1].reshape(64,K,K)
            mid = right @ mom
            paternal = dad*(left.transpose(0,2,1).reshape(-1,K).T @
                             mid.transpose(0,2,1).reshape(-1,K))
            maternal = mom*(left.reshape(-1,K).T @ (dad @ right).reshape(-1,K))
            for side,edge in enumerate((paternal,maternal)):
                interval[t,:,side] = normalize(edge).ravel() @ mismatch
            future = normalize(dad @ mid).reshape(16,4,-1)
    event[~p.valid] = np.eye(13)[0]
    return tuple(a.clip(0.,1.) for a in (origin,interval,event))
