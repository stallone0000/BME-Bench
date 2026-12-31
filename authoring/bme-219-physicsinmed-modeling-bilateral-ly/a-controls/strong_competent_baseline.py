def optimize(c, m):
    # Full convex robust envelope initialization, then active-volume
    # reoptimization across the same K/K+1 field shortlist as the oracle.
    valid = fields(c, m)
    k = max(1, sizes[valid].min())
    risk = m.mean(0) / c["tau"]
    delivery = Delivery(c, k)
    delivery.initial = np.r_[.025 * k * delivery.bath, np.ones(36)]
    best = np.inf
    for f in candidates(valid, risk):
        for w, exposure in delivery.plans(f):
            loss = np.r_[exposure, risk[f]] / limits
            score = loss[:3].mean() + 14 * (loss[3] + .39 * loss[4])
            if score < best:
                best, result = score, (int(f), w)
    return result
