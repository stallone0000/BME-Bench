"""Exact posterior, optimized local quadrature plus iterative assignment."""
from scipy.optimize import linear_sum_assignment


def compress(doc):
    sites, pmf = posterior(doc)
    quantiles = np.searchsorted(pmf.cumsum(), (np.arange(K)+.5)/K)
    rng = np.random.default_rng(471)
    best = np.inf
    for restart in range(5):
        rows = [local_design(s) for s in sites]
        if restart:
            for r in rows:
                rng.shuffle(r)
        totals = align(sites,rows,quantiles)
        # Solve assignment subproblems and polish using exact transposition costs.
        codes = np.array([s.code[r] for r,s in zip(rows,sites)])
        links = []
        for i,s in enumerate(sites[:-1]):
            delta = -s.pair
            np.add.at(delta,(codes[i],codes[i+1]),1)
            links.append(delta)
        for it in range(10):
            changed = False
            for i in rng.permutation(len(rows)):
                adj = []
                if i:
                    adj.append((links[i-1].T,codes[i-1]))
                if i<len(links):
                    adj.append((links[i],codes[i+1]))
                c, r = codes[i], rows[i]
                vals = sites[i].value[r]
                def delta(perm):
                    dt = vals[perm]-vals
                    loss = .85*(abs(totals+dt-quantiles)-abs(totals-quantiles)).sum()
                    for m,b in adj:
                        shift = np.zeros_like(m)
                        np.add.at(shift,(c[perm],b),1)
                        np.add.at(shift,(c,b),-1)
                        loss += ((2*m+shift)*shift).sum()
                    return loss
                def apply(perm):
                    for m,b in adj:
                        np.add.at(m,(c,b),-1)
                        np.add.at(m,(c[perm],b),1)
                    totals[:] += vals[perm]-vals
                    c[:],r[:],vals[:] = c[perm],r[perm],vals[perm]
                costs = .85*abs((totals-quantiles-vals)[:,None]+vals[None,:])
                for m,b in adj:
                    costs += 2*m[c[None,:],b[:,None]]
                perm = linear_sum_assignment(costs)[1]
                if delta(perm)<-1.e-9:
                    apply(perm)
                    changed = True
                for _ in range(K):
                    old = (totals-quantiles)[:,None]
                    costs = .85*(abs(old-vals[:,None]+vals[None,:])-abs(old))
                    for m,b in adj:
                        mat = m[c[None,:],b[:,None]]
                        costs += 2*(mat-mat.diagonal()[:,None]+(b[:,None]!=b[None,:]))
                    costs += costs.T.copy()
                    j,k = divmod(costs.argmin(),K)
                    if costs[j,k]>-1.e-9:
                        break
                    perm = np.arange(K)
                    perm[j],perm[k] = k,j
                    apply(perm)
                    changed = True
            if not changed:
                break
        loss = sum((m*m).sum() for m in links)+.85*abs(totals-quantiles).sum()
        if loss < best:
            best = loss
            result = [[s.rows[r[j]] for s,r in zip(sites,rows)] for j in range(K)]
    return result
