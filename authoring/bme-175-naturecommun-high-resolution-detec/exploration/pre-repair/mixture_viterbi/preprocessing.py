from scipy.special import gammaln


def evidence(table, qc, states):
    # Remove multiplicative library and locus effects on the log scale.
    exp = table['EXP']
    y = np.log(table['RDR'] + .5 / exp)
    y -= np.median(y, axis=0)
    y -= np.median(y, axis=1, keepdims=True)
    y -= np.median(y, axis=0)
    # Estimate the small shift due to the unbalanced mixture of events.
    # Only near-balanced bins with good SNP support anchor neutral depth.
    q = qc['error'][:,None]
    k = qc['precision'][:,None]
    a, b = table['MAJOR'], table['MINOR']
    anchors = (table['BAF'] > .37) & (table['TOTAL'] >= 8)
    loc = np.nanmedian(np.where(anchors, y, np.nan), axis=1, keepdims=True)
    y -= .55 * np.nan_to_num(loc)
    v = qc['sigma'][:,None]**2 + .00095
    out = np.empty(y.shape+(len(states),3))
    cache = {}

    def log_beta_part(u, w):
        # Terms depending only on observed counts cancel across states.
        return gammaln(a+u)-gammaln(u)+gammaln(b+w)-gammaln(w)

    for j,(x,z) in enumerate(states):
        for d in range(3):
            major = x * (.075 if z and d==1 else 1.)
            minor = z * (.075 if d==2 else 1.)
            r = (major+minor)/2
            f = min(major,minor)/(2*r)
            if f not in cache:
                p = q+(1-2*q)*f
                u,w = p*k,(1-p)*k
                lik = log_beta_part(u,w)
                if f!=.5:
                    lik = np.logaddexp(lik,log_beta_part(w,u))-np.log(2.)
                cache[f] = lik
            variance = v + 1/(exp*r)
            out[:,:,j,d] = cache[f] - .5*((y-np.log(r))**2/variance + np.log(variance))
    return out
