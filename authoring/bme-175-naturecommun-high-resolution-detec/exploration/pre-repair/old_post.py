def marginal(prob, prior, exit_rate, persist):
    # Three successive dwell stages for each alteration. A second independent
    # chain tracks whether either homolog is under-amplified.
    length, n, k, d = prob.shape
    fwd = np.empty((length,n,3,k,d))
    f = np.zeros((n,3,k,d))
    f[:,0,1] = [0.90,.05,.05]
    trans = persist*np.eye(d)+(1-persist)*np.array([.90,.05,.05])
    step = .39
    rest = 1-prior.sum(2)
    for i in range(length):
        h = (f.reshape(-1,d) @ trans).reshape(n,3,k,d)
        z = h[:,0,1]
        f[:,0] = h[:,0]*(1-step) + z[:,None]*prior[i,:,:,None]
        f[:,0,1] = z*rest[i,:,None]+(h[:,2]*exit_rate[i,:,:,None]).sum(1)
        h[:,0,1] = 0
        f[:,1] = h[:,1]*(1-step)+h[:,0]*step
        f[:,2] = h[:,2]*(1-exit_rate[i,:,:,None])+h[:,1]*step
        f *= prob[i,:,None]
        f /= f.sum((1,2,3),keepdims=True)
        fwd[i] = f
    post = np.empty((length,n,k))
    back = np.ones_like(f)
    # Terminal boundary can only cut a mature event.
    back[:,:2] = 0
    back[:,0,1] = 1
    for i in reversed(range(length)):
        m = (back*fwd[i]).sum((1,3))
        post[i] = m/m.sum(1,keepdims=True)
        h = ((back*prob[i,:,None]).reshape(-1,d) @ trans.T).reshape(n,3,k,d)
        back[:,:2] = (1-step)*h[:,:2]+step*h[:,1:]
        back[:,2] = (1-exit_rate[i,:,:,None])*h[:,2]+exit_rate[i,:,:,None]*h[:,0,1:2]
        back[:,0,1] = rest[i,:,None]*h[:,0,1]+(h[:,0]*prior[i,:,:,None]).sum(1)
        back /= back.sum((1,2,3),keepdims=True)
    return post


def segment(prob, group, states):
    prob = np.ascontiguousarray(prob.transpose(1,0,2,3))
    m,n,k,_ = prob.shape
    rates = np.array([.22,0,.16,.34,.06,.08,.14])
    prior = np.broadcast_to(.044*rates,(m,n,k)).copy()
    exit_rate = np.full_like(prior,.38)
    post = marginal(prob,prior,exit_rate,.56)
    peer = np.empty_like(post)
    for g in np.unique(group):
        idx = group==g
        peer[:,idx] = post[:,idx].sum(axis=1,keepdims=True)-post[:,idx]
    peer[:,:,1] = 0.
    change = np.diff(peer,axis=0,prepend=0)
    support = np.clip((peer-.95)/2.6,0,1)
    prior = .029*np.broadcast_to(rates,post.shape).copy()
    prior += .60*support*np.clip(change/1.4,0,1)**2
    prior /= np.maximum(1,prior.sum(2,keepdims=True)/.85)
    exit_rate = .36 + .61*np.clip(-change/2,0,1)**2 - .22*support
    prob *= np.exp(.66*support[:,:,:,None])
    posterior = marginal(prob,prior,exit_rate,.56)
    return decide(posterior)


def decide(post):
    # Minimize site risk subject to event duration and separation.
    m,n,k = post.shape
    value = post-post[:,:,1:2]+.05
    value[:,:,1] = -100.
    finished = np.zeros((m+1,n))
    active = np.full((n,k),-np.inf)
    left = np.zeros((n,k),dtype=int)
    origin = np.zeros((m+1,n),dtype=int)
    label = np.zeros_like(origin)
    cols = np.arange(n)
    for i in range(3,m+1):
        start = finished[max(0,i-4),:,None]+value[i-3]+value[i-2]+value[i-1]
        active += value[i-1]
        left[start>active] = i-3
        active = np.maximum(active,start)
        which = active.argmax(1)
        best = active[cols,which]
        take = best>finished[i-1]
        label[i] = np.where(take,which,1)
        origin[i] = left[cols,which]
        finished[i] = np.maximum(best,finished[i-1])
    calls = np.ones((n,m),dtype=np.int64)
    for c in range(n):
        i = m
        while i>=3:
            if label[i,c]==1:
                i -= 1
            else:
                l = origin[i,c]
                calls[c,l:i] = label[i,c]
                i = l-1
    return calls
