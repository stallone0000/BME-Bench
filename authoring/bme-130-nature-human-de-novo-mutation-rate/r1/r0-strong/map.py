def norm(a):
    return a / a.sum(axis=-1,keepdims=True)


def smooth(p, bits, obs):
    """Joint paternal/maternal inference for each child, with interval marginals."""
    diff = bits[:,None,:] != bits[None,:,:]
    r = p.switch[:,None,None,:]
    transition = np.where(diff,r,1-r).prod(-1)
    left,right = np.ones_like(obs),np.ones_like(obs)
    interval = np.zeros((*p.valid.shape,2))
    for i in range(1,len(obs)):
        left[i] = norm((left[i-1]*obs[i-1]) @ transition[i])
    for i in range(len(obs)-1,0,-1):
        after = right[i]*obs[i]
        right[i-1] = norm(after @ transition[i].T)
        edge = (left[i-1]*obs[i-1])[:,:,None]*transition[i]*after[:,None,:]
        interval[i] = norm(edge.reshape(-1,16)) @ diff.reshape(-1,2)
    return norm(left*right),interval


def infer(panel, evidence):
    p = panel
    like, cond = evidence
    T,N = p.valid.shape
    bits = np.array([[0,0],[0,1],[1,0],[1,1]])
    # Marginalize the parental orientations, the locus offset and SNP reversal.
    order = np.arange(4)[:,None] ^ np.arange(4)
    orient = np.where(bits[None,:,:],p.orient[:,None,:],1-p.orient[:,None,:]).prod(-1)
    offset = np.column_stack([p.slip/2,1-p.slip,p.slip/2])
    mix = (orient[:,:,None]*offset[:,None,:]).reshape(T,12)
    tr = like[:,:,order,:].reshape(T,N,4,12)
    marginal = (tr*mix[:,None,None,:]).sum(-1)
    err = p.error + p.flip[:,None,:]*(1-2*p.error)
    hit = p.marker[:,:,None,:]==bits
    markers = np.where(p.marker[:,:,None,:]<0,1,
                       np.where(hit,1-err[:,:,None,:],err[:,:,None,:])).prod(-1)
    obs = markers*marginal
    cavity,interval = smooth(p,bits,obs)
    origins = norm(cavity*obs) @ bits
    # Use all siblings' flanking evidence when reconciling local repeat calls.
    # Jointly estimate orientation and systematic slip before calling events.
    local = cavity * markers
    family = (tr*local[:,:,:,None]).sum(2)
    post = norm(mix*family.prod(1))
    state = tr*local[:,:,:,None]*(post[:,None,None,:]/family[:,:,None,:])
    state = state.reshape(T,N,4,4,3)
    pair = sum(state[:,:,order[:,j],j,:] for j in range(4))
    event = (pair[...,None]*cond).sum(axis=(2,3))
    event[~p.valid] = np.eye(13)[0]
    return tuple(a.clip(0,1) for a in (origins,interval,event))
