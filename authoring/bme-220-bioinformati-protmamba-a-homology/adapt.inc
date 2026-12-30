

def balance(stream, read, end):
    # Temper the inverse event frequencies so sparse observations do not
    # overwhelm a long scan. Each handoff averages three components.
    n = len(stream)
    weights = np.column_stack((read * 24. * (.11*n/max(1,read.sum()))**.60,
                               end * 31. * (n/(180*end.sum()))**.45))
    price = np.array([1.00,.82,.73])
    targets = .80 * np.array([.0354, .0356, .0376, .0122, .00756])

    def evaluate(q):
        d = (q * .5 - stream[...,0])[...,None] * stream[...,4:7]
        for t in range(1,n):
            d[t] += d[t-1] * stream[t,:,1:4]
        y = (d[read] * stream[read,:,7:]).sum(2)
        return np.column_stack(((d*d).mean(0), (y*y).sum(0)/max(1,len(y)),
                                (d[end]**2).mean((0,2)))) / targets

    best = quantize(stream, weights, price)
    costs = evaluate(best)
    avg = costs.mean(0)
    if avg.max() <= 1.0:
        return best

    # Reprice all five axes together, then exchange only whole lanes.
    # A splice within a lane would invalidate its future error trajectory.
    factor = np.clip(avg, .7, 1.35)**[2.5,2.5,2.5,3.,1.8]
    factor[3] = max(.88, factor[3])
    alt = quantize(stream, weights*factor[3:], price*factor[:3])
    other = evaluate(alt)

    def loss(z):
        return np.maximum(0,z-1).dot(np.maximum(0,z-1)) + .07*z.dot([1.,1.,1.,.5,.24])

    for _ in range(LANES):
        delta = (other-costs)/LANES
        i = min(range(LANES), key=lambda j: loss(avg+delta[j]))
        if loss(avg+delta[i]) >= loss(avg):
            break
        best[:,i] = alt[:,i]
        costs[i] = other[i]
        avg = costs.mean(0)
    return best
