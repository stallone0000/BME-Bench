from scipy.ndimage import uniform_filter1d


def decode(ll, start_cost, stop_cost):
    # Explicit-duration Viterbi, neutral gap, six alternative states.
    m,n,k = ll.shape
    finished = np.zeros((m+1,n))
    active = np.full((n,k),-np.inf)
    left = np.zeros((n,k),dtype=int)
    origin = np.zeros((m+1,n),dtype=int)
    label = np.ones_like(origin)
    cols = np.arange(n)
    for i in range(3,m+1):
        start = (finished[max(0,i-4),:,None] - start_cost[i-3]
                 + ll[i-3]+ll[i-2]+ll[i-1])
        active += ll[i-1]
        left[start>active] = i-3
        active = np.maximum(active,start)
        which = active.argmax(1)
        best = active[cols,which] - stop_cost[i-1]
        take = best>finished[i-1]
        label[i,take] = which[take]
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
    # Marginalize the dropout mixture. Use conservative penalties on
    # deletions since a streak of dropout can resemble one.
    ll = np.log(np.maximum(prob @ np.array([.91,.045,.045]),1e-200))
    ll = np.clip(ll-ll[:,:,1:2],-22,18).transpose(1,0,2).copy()
    ll -= np.array([0.8,0,.09,.08,.09,.12,.12])
    ll[:,:,1] = -1000.
    base = -np.log(.035*np.array([.22,1,.16,.34,.06,.08,.14]))
    entry = np.broadcast_to(base+0.1,ll.shape)
    exit = np.full(ll.shape[:2],2.)
    first = decode(ll,entry,exit)
    # Robust cross-cell support over nearby bins of the same clone.
    soft = uniform_filter1d(np.eye(7)[first],3,axis=1,mode='nearest')
    peers = np.empty_like(soft)
    for g in np.unique(group):
        idx = group==g
        peers[idx] = soft[idx].sum(0)-soft[idx]
    support = np.clip((peers.transpose(1,0,2)-.9)/2.,0,1)
    support[:,:,1] = 0
    starts = np.maximum(0,np.diff(support,axis=0,prepend=0))
    ends = np.maximum(0,-np.diff(support,axis=0,append=0))
    peak = np.minimum(1,3*starts)
    valley = np.minimum(1,3*ends.max(2))
    return decode(ll + 1.35*support, entry-3.6*peak, exit-1.4*valley)
