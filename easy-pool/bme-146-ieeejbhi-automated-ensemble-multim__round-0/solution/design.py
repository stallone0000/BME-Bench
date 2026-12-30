def balance(X, ids, current):
    """Balance residual energy across the four audit channels."""
    Z = X[ids]
    blocks = np.split(Z,[6,11,17],axis=1)
    gram = np.stack([v@v.T for v in blocks])
    weights = np.ones(4)
    best = np.inf
    for step in range(18):
        M = np.einsum('i,ijk->jk',weights,gram)
        fit = np.linalg.solve(M+np.eye(len(ids))*1e-13, np.ones(len(ids)))
        fit /= fit.sum()
        if fit.min()<0:
            initial = current[ids]
            neg = fit<0
            fit = initial+(fit-initial)*(.999*np.min(initial[neg]/(initial[neg]-fit[neg])))
        error = np.array([np.linalg.norm(fit@v) for v in blocks])
        score = .35*np.linalg.norm(error)/2+.65*error.max()
        if score<best:
            best = score
            plan = np.zeros(len(X))
            plan[ids] = fit
        weights *= np.maximum(error,1e-10)**.65
        weights = .04+weights/weights.mean()
    return best,plan




def search(X, k, rng, starts, steps, breadth):
    n = len(X)
    A = np.c_[X, np.ones(n)]
    norms = np.einsum('ij,ij->i', A, A)
    best = np.inf
    pool = []
    peak = np.inf
    visited = set()
    for rep in range(starts):
        # Greedy residual expansion with randomised beam seeding
        ids = []
        for size in range(k):
            if not size:
                score = 1 / norms
            else:
                B = A[ids]
                inv = np.linalg.inv(B@B.T)
                P = A@(B.T@inv)
                denom = (norms - np.einsum('ij,ij->i',P, A@B.T)).clip(1e-16)
                w = inv.sum(1)
                corr = 1-P.sum(1)
                gain = corr/denom
                score = corr*gain
                score[(corr<=0)|((P*gain[:,None])>w).any(1)] = -1
                score[ids] = -1
            if rep and size < k-2:
                m = min(10, np.count_nonzero(score>0))
                if not m: break
                j = rng.choice(np.argpartition(-score,m-1)[:m])
            else:
                j = np.argmax(score)
            if score[j]<=0: break
            ids.append(j)
        if len(ids)!=k:
            continue
        ids = np.array(ids)
        if pool and rep >= 3 and rep%3:
            ids = pool[rng.integers(min(5,len(pool)))][1].copy()
        record = np.inf
        for it in range(steps+1):
            B = A[ids]
            inv = np.linalg.inv(B@B.T)
            w = inv.sum(1)
            loss = 1-w.sum()
            visited.add(tuple(sorted(ids)))
            if loss < record:
                record = loss
                saved = ids.copy()
            if loss < best and np.min(w)>0:
                best = loss
                initial = np.zeros(n)
                initial[ids] = w/w.sum()
                score,plan = balance(X,ids,initial)
                if score<peak:
                    peak,answer = score,plan
            if it==steps: break
            # All one-exchanges from the same projection. Remove coordinate
            # i by imposing a zero coefficient via a rank-one update.
            cross = A@B.T
            P = cross@inv
            delta = norms-np.einsum('ij,ij->i',P,cross)
            v = 1/np.diag(inv)
            denom = delta[:,None]+P**2*v
            corr = (1-P.sum(1))[:,None]+P*(w*v)
            gain = corr/np.maximum(denom,1e-16)
            costs = (w*w*v)-gain*corr
            costs[ids] = np.inf
            costs[gain<=0] = np.inf
            short = min(breadth,len(ids)*n-1)
            loc = np.argpartition(costs.ravel(),short)[:short]
            j,i = np.divmod(loc,k)
            value = costs[j,i]
            a = gain[j,i]
            cand = w-a[:,None]*P[j]
            cand -= ((w[i]-a*P[j,i])*v[i])[:,None]*inv[i]
            cand[np.arange(len(i)),i] = a
            value[(cand<=0).any(1)] = np.inf
            order = np.argsort(value)
            for z in order:
                if not np.isfinite(value[z]): break
                trial = ids.copy()
                trial[i[z]] = j[z]
                if tuple(sorted(trial)) not in visited:
                    ids = trial
                    break
            else:
                break
            if not np.isfinite(value[z]): break
        pool.append((record,saved))
        pool.sort(key=lambda pair:pair[0])
        if rep>=5 and peak < .000245:
            break
    return answer


def reduce_panel(probability, attribution, mass, k):
    X = features(probability, attribution, mass)
    if len(X)<=k or np.linalg.matrix_rank(X)<k:
        out = np.zeros(len(X))
        out[:k] = 1/k
        return out
    return search(X,k,np.random.default_rng(999),28,65,112)
