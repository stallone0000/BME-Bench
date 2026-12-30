from numba import njit


@njit
def smooth(prob, entry, hazard, onset, recovery):
    """Scaled forward filter and backward smoothing, one chromosome at a time.

    Index 0 is neutral. Each altered pair has a first bin, a second
    bin and a mature state. The independent amplification chain runs
    across all boundaries, including those at copy number changes.
    """
    n, m, k, _ = prob.shape
    alt = (0, 2, 3, 4, 5, 6)
    size = 1 + 3 * len(alt)
    labels = np.ones(size, np.int64)
    for h in range(len(alt)):
        labels[1+3*h:4+3*h] = alt[h]
    amp = np.array([[1-onset, onset/2, onset/2],
                    [recovery, 1-recovery, 0.],
                    [recovery, 0., 1-recovery]])
    trans = np.zeros((3, 3))
    post = np.zeros((n, m, k))
    starts = np.zeros_like(post)
    f = np.zeros((m+1, size, 3))
    predicted = np.empty_like(f)
    mid = np.empty((size, 3))
    smoothed = np.zeros((size, 3))
    ratio = np.empty_like(smoothed)
    message = np.empty_like(smoothed)
    for c in range(n):
        pi = onset / (onset + recovery)
        f[0, 0] = (1-pi, pi/2, pi/2)
        for i in range(m):
            prev = f[i]
            pred = predicted[i]
            # Apply amplification then dosage transition.
            for s in range(size):
                for d in range(3):
                    mid[s,d] = (prev[s,0]*amp[0,d] + prev[s,1]*amp[1,d]
                                + prev[s,2]*amp[2,d])
            rest = 1 - entry[c,i].sum()
            for d in range(3):
                pred[0,d] = rest * mid[0,d]
                for s in range(1, size, 3):
                    j = labels[s]
                    leave = hazard[c,i,j] * mid[s+2,d]
                    pred[0,d] += leave
                    pred[s,d] = entry[c,i,j] * mid[0,d]
                    pred[s+1,d] = mid[s,d]
                    pred[s+2,d] = mid[s+1,d] + (1-hazard[c,i,j])*mid[s+2,d]
            total = 0.
            for s in range(size):
                for d in range(3):
                    mass = pred[s,d] * prob[c,i,labels[s],d]
                    if i == m-1 and s % 3 != 0:
                        mass = 0.
                    f[i+1,s,d] = mass
                    total += mass
            f[i+1] /= total

        smoothed[:] = f[m]
        for i in range(m-1, -1, -1):
            for s in range(size):
                mass = smoothed[s].sum()
                post[c,i,labels[s]] += mass
                if s % 3 == 1:
                    starts[c,i,labels[s]] = mass
                for d in range(3):
                    prior = predicted[i,s,d]
                    ratio[s,d] = smoothed[s,d]/prior if prior > 0 else 0.
            if i == 0:
                break
            # Reverse the two transitions. For each pair of successive
            # amplification states accumulate its posterior transition count.
            rest = 1 - entry[c,i].sum()
            for d in range(3):
                message[0,d] = rest * ratio[0,d]
                for s in range(1, size, 3):
                    j = labels[s]
                    message[0,d] += entry[c,i,j] * ratio[s,d]
                    message[s,d] = ratio[s+1,d]
                    message[s+1,d] = ratio[s+2,d]
                    message[s+2,d] = (hazard[c,i,j] * ratio[0,d]
                                      + (1-hazard[c,i,j])*ratio[s+2,d])
            for s in range(size):
                for a in range(3):
                    mass = 0.
                    for b in range(3):
                        joint = f[i,s,a] * amp[a,b] * message[s,b]
                        trans[a,b] += joint
                        mass += joint
                    smoothed[s,a] = mass
    return post, starts, trans


def fit_panel(prob):
    """Fit the two Markov chains with weak pseudo-counts for small panels."""
    n, m, k, _ = prob.shape
    weights = np.ones(k)
    weights[1] = 0
    weights /= weights.sum()
    entry = np.empty((n, m, k))
    entry[:] = weights / 200
    hazard = np.full_like(entry, 1/20)
    onset, recovery = 1/100, 1/5
    for _ in range(3):
        post, starts, trans = smooth(prob, entry, hazard, onset, recovery)
        onset = (trans[0,1:].sum()+1) / (trans[0].sum()+100)
        recovery = (trans[1:,0].sum()+1) / (trans[1:].sum()+5)
        counts = starts.sum((0, 1))
        bg = post[:, :, 1].sum()
        # Every internal entry follows a neutral bin. Mature occupancy
        # excludes the first two compulsory bins of each tract.
        entry[:] = (counts + 6*weights) / (n + bg - post[:, -1, 1].sum() + 1200)
        mature = n*m - bg - 2*counts.sum()
        hazard.fill((counts.sum()+1) / (max(mature, counts.sum())+20))
    return post, starts, entry, hazard, onset, recovery


def segment(prob, group, states):
    prob = np.ascontiguousarray(np.maximum(prob, 1e-40))
    post, starts, entry, hazard, onset, recovery = fit_panel(prob)
    # A rare private start can have moderate support in several relatives
    # without reaching the single-cell decision threshold in any of them.
    # For lineage proposals only, test a higher prevalence of short tracts.
    # Blend these proposals with fitted occupancies before leaving one out.
    proposal = entry * np.minimum(12., .2 / entry.sum(2, keepdims=True))
    short, short_starts, _ = smooth(prob, proposal, np.sqrt(hazard), onset, recovery)
    post = .5 * (post + short)
    starts = .5 * (starts + short_starts)
    # Exact marginal of an exit just before bin i from occupancy balance.
    ends = np.zeros_like(post)
    ends[:, 1:] = post[:, :-1] - post[:, 1:] + starts[:, 1:]
    for g in np.unique(group):
        cells = np.flatnonzero(group == g)
        if len(cells) < 3:
            continue

        def peers(marginal):
            rows = marginal[cells]
            return np.maximum(0, rows.sum(axis=0) - rows)

        occupancy = peers(post)
        occupancy[:, :, 1] = 0
        support = np.clip((occupancy - .9) / 1.6, 0, 1)
        # Boost synchronous boundaries only when multiple other cells
        # support this dosage. Keep a private-event route at every bin.
        bonus = support * np.minimum(1, peers(starts)/1.6)**2
        rates = entry[cells] + .75*bonus
        entry[cells] = rates / np.maximum(1, rates.sum(2, keepdims=True)/.9)
        previous = np.zeros_like(support)
        previous[:, 1:] = support[:, :-1]
        stop = previous * np.minimum(1, peers(ends)/1.6)**2
        base = hazard[cells] * (1 - .8*support)
        hazard[cells] = base + (1 - base)*.95*stop
        # Limit the peer contribution to one carrier-odds factor per
        # supported tract. Long weak tracks must not accumulate unbounded
        # evidence for an alteration in a non-carrier.
        for row, cell in enumerate(cells):
            for j in range(len(states)):
                track = support[row, :, j]
                edges = np.flatnonzero(np.diff(track > 0, prepend=False, append=False))
                for start, end in edges.reshape(-1, 2):
                    scale = np.log(8.) / (end - start)
                    prob[cell, start:end, j] *= np.exp(scale * track[start:end, None])
    posterior, _, _ = smooth(prob, entry, hazard, onset, recovery)
    return decide(posterior.transpose(1, 0, 2))


def decide(post):
    # Minimize site risk subject to event duration and separation.
    m,n,k = post.shape
    value = post-post[:,:,1:2]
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
