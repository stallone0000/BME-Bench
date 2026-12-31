from scipy.optimize import linear_sum_assignment


def arborescence(cost, degree):
    """Capacity matching followed by minimum increment cycle splicing."""
    parents = np.repeat(np.arange(len(degree)), degree)
    c = cost[parents]
    r, j = linear_sum_assignment(c)
    out = np.r_[-1,parents[np.argsort(j)]]
    while True:
        linked = {0}
        for _ in out:
            linked.update(i for i in range(1,len(out)) if out[i] in linked)
        if len(linked)==len(out):
            return out
        cycle = []
        k = next(i for i in range(len(out)) if i not in linked)
        while k not in cycle:
            cycle.append(k)
            k = out[k]
        def delta(i,j):
            a,b=out[i],out[j]
            return cost[b,i-1]+cost[a,j-1]-cost[a,i-1]-cost[b,j-1]
        _,i,j = min((delta(i,j),i,j) for i in cycle[cycle.index(k):] for j in linked if j)
        out[i],out[j] = out[j],out[i]


def decode_clusters(scan, xy):
    degree = scan['degree']
    active = np.flatnonzero(degree)
    A = scan['proj']
    shift = scan['start'][0] - A@scan['root'][:3]
    expected = scan['hint'][1:]@A.transpose(0,2,1)
    expected = expected.transpose(1,0,2)+shift
    expected[active[1:]-1] = scan['start'][1:]
    logits = scan['top']
    labels = np.eye(3)[degree[1:]]
    # Candidate assignment from supported modes across cameras.
    dist2 = ((xy[:,None]-expected[None,:,:,None])**2).sum(-1)
    semantic = ((logits[:,None]-labels[None,:,None,None])**2).sum(-1)
    joint = dist2 + .55*semantic
    support = np.partition(joint,3,axis=-1)[...,:4].mean(-1)
    score = np.sort(support,axis=-1)
    cost = np.full((len(degree),len(degree)-1),1.e6)
    cost[active] = np.sum(np.log1p(score[...,:4]),-1)+.25*np.log1p(score[...,4])
    cost[np.arange(1,len(degree)),np.arange(len(degree)-1)] = 1.e6
    p = arborescence(cost,degree)
    rows = np.searchsorted(active,p[1:])
    j = np.arange(len(rows))
    dist = dist2[rows,j]
    topo = semantic[rows,j]
    obs = xy[rows]
    b = scan['bend'][rows].reshape(len(rows),5,32,-1)
    r = scan['logr'][rows]
    # Associate coherent profiles, retaining weak modes in projected overlaps.
    for it in range(3):
        score = dist+.43*topo
        if it:
            score += np.mean((b-b0[:,:,None,:])**2,-1)*3 + np.mean((r-r0[:,:,None,:])**2,-1)*30
        own = np.ones_like(score,bool)
        for q in active[degree[active]==2]:
            l,h = np.flatnonzero(p[1:]==q)
            ranks = (score[l]-score[h]).argsort(axis=1).argsort(axis=1)
            cut = np.clip((score[l]<score[h]).sum(-1),3,29)
            own[l] = ranks<cut[:,None]
            own[h] = ~own[l]
        ranks = np.where(own,score,np.inf).argsort(axis=2).argsort(axis=2)
        use = own & ((score<np.min(np.where(own,score,np.inf),-1,keepdims=True)+(4 if not it else 2.25))|(ranks<3))
        mass = use.sum(-1,keepdims=True)
        def mean(x):
            return np.einsum('evs,evsk->evk',use/mass,x)
        center = mean(obs)
        b0,r0 = mean(b),mean(r)
        dist = np.sum((obs-center[:,:,None])**2,-1)
    return p,use.astype(float)
