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


def segment(prob, group, states):
    likelihood = prob @ np.array([.9,.05,.05])
    post = likelihood*np.array([.055,.75,.04,.085,.015,.02,.035])
    post /= post.sum(-1,keepdims=True)
    return decide(post.transpose(1,0,2))
