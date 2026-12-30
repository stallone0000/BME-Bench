

def search(X, k, rng, starts, steps, breadth):
    n = len(X)
    A = np.c_[X, np.ones(n)]
    norms = np.einsum('ij,ij->i', A, A)
    best = np.inf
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
        for it in range(steps+1):
            B = A[ids]
            inv = np.linalg.inv(B@B.T)
            w = inv.sum(1)
            loss = 1-w.sum()
            if loss < best:
                best = loss
                answer = np.zeros(n)
                answer[ids] = w/w.sum()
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
            z = np.argmin(value)
            if value[z] >= -1e-14:
                break
            ids[i[z]] = j[z]
    return balance(X, np.flatnonzero(answer), answer)[1]


def reduce_panel(probability, attribution, mass, k):
    X = features(probability, attribution, mass)
    if len(X)<=k or np.linalg.matrix_rank(X)<k:
        return np.r_[np.ones(k)/k,np.zeros(len(X)-k)]
    return search(X,k,np.random.default_rng(999),32,60,512)
