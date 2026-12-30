
def protected(c,w):
    o = (c['organ']@w).max(0)
    return o.argsort(axis=1).argsort(axis=1)<8


def evaluate(c,w):
    o = (c['organ']@w).max(0)
    return np.r_[np.sort(o,axis=1)[:,:8].mean(1), c['bath']@w]


def optimize(c,m):
    valid = fields(c,m)
    risk = m.mean(0)
    best = np.inf
    # Shortlist feasible contours using robust incident cost and credible risk.
    a = c['target'].reshape(3,8,3,-1).min((0,2))
    cost = (.025*c['bath']+c['organ'].max(0).sum((0,1)))/a.clip(.001)
    price = cost.min(1)
    proxy = bits[valid]@price/price.mean()+2.0*risk[valid]/c['tau']
    for k in proxy.argsort()[:3]:
        f = valid[k]
        # Full convex robust envelope followed by active set DVH optimization.
        keep = np.ones((3,12),bool)
        for i in range(9):
            w = refine(c,f,keep)
            if w is None:
                break
            v = evaluate(c,w)
            score = v[:3].sum()*8+1.6*v[:3].max()*8+.025*v[3]+.30*risk[f]/c['tau']
            if score < best:
                best, result = score,(int(f),w)
            new = protected(c,w)
            if np.array_equal(new,keep):
                break
            keep = new
    return result
