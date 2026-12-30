def marginal(prob, prior, leave, persist):
    # Factor the transition over the copy state and persistent dropout.
    length, n, k, d = prob.shape
    fwd = np.empty_like(prob)
    f = np.zeros((n,k,d))
    f[:,1] = [0.91,.045,.045]
    trans = persist*np.eye(d)+(1-persist)*np.array([.91,.045,.045])
    for i in range(length):
        h = (f.reshape(-1,d) @ trans).reshape(n,k,d)
        z = h[:,1:2,:].copy()
        f = h*(1-leave) + z*prior[i,:,:,None]
        f[:,1] = h.sum(1)-f.sum(1)+f[:,1]
        f *= prob[i]
        f /= f.sum((1,2),keepdims=True)
        fwd[i] = f
    post = np.empty((length,n,k))
    back = np.ones_like(f)
    for i in reversed(range(length)):
        m = (back*fwd[i]).sum(2)
        post[i] = m/m.sum(1,keepdims=True)
        h = ((back*prob[i]).reshape(-1,d) @ trans.T).reshape(n,k,d)
        back = (1-leave)*h+leave*h[:,1:2]
        back[:,1] = h[:,1]+((h-h[:,1:2])*prior[i,:,:,None]).sum(1)
        back /= back.sum((1,2),keepdims=True)
    return post


def segment(prob, group, states):
    prob = np.ascontiguousarray(prob.transpose(1,0,2,3))
    m,n,k,_ = prob.shape
    # Label frequencies before observing the panel.
    rates = np.array([.22,0,.16,.34,.06,.08,.14])
    prior = np.broadcast_to(.039*rates,(m,n,k)).copy()
    prior[0] *= 2
    post = marginal(prob,prior,.13,.48)
    # Leave one cell out when measuring support from its lineage.
    peer = np.empty_like(post)
    for g in np.unique(group):
        idx = group==g
        peer[:,idx] = post[:,idx].sum(axis=1,keepdims=True)-post[:,idx]
    increase = np.maximum(0,np.diff(peer,axis=0,prepend=0))
    support = np.clip((peer-1.1)/2.5,0,1)
    support[:,:,1] = 0
    prior = .023*np.broadcast_to(rates,post.shape).copy()
    prior += .41*support*np.minimum(1,increase)
    prior /= np.maximum(1,prior.sum(2,keepdims=True)/.8)
    prob *= np.exp(1.25*support[:,:,:,None])
    posterior = marginal(prob,prior,.145,.48)
    return decide(posterior)


def decide(post):
    # Minimize site risk subject to event duration and separation.
    m,n,k = post.shape
    value = post-post[:,:,1:2]-.04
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
