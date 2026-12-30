from scipy.ndimage import uniform_filter1d
from scipy.special import gammaln


def neutral_depth(table, variance):
    """Robust two-way fit to likely diploid, unsuppressed observations."""
    exp = table['EXP']
    y = np.log(table['RDR'] + .5 / exp)
    library = np.median(y, axis=1, keepdims=True)
    locus = np.median(y - library, axis=0)
    # Strong allelic imbalance or a coherent local depth shift makes a
    # poor anchor. Missing allele data by itself gives no such evidence.
    n = table['TOTAL']
    balanced = (n < 6) | (table['BAF'] > .2)
    for _ in range(4):
        mu = exp * np.exp(library + locus)
        residual = y - library - locus
        noise = variance + 1 / mu
        z = residual / np.sqrt(noise)
        local = uniform_filter1d(z, 5, axis=1, mode='reflect')
        anchor = balanced & (np.abs(z) < 2.7) & (np.abs(local) < 1.2)
        weight = anchor / noise
        row_sum = weight.sum(1, keepdims=True)
        col_sum = weight.sum(0)
        delta = (weight * residual).sum(1, keepdims=True) / np.maximum(row_sum, 1)
        library += delta
        locus += (weight * (residual - delta)).sum(0) / np.maximum(col_sum, 1)
    # Propagate uncertainty in both fitted offsets to the log depth model.
    return exp * np.exp(library + locus), variance + 1/(1+row_sum) + 1/(1+col_sum)


def depth_loglik(count, mu, variance):
    """Laplace integral for Poisson counts with Gaussian log-scatter."""
    # The latent log-multiplier t maximizes y*t - mu*exp(t) - t^2/(2*v).
    # Start above the mode on either side of zero and apply Newton steps.
    t = np.maximum(0, np.log((count + 1) / mu))
    for _ in range(5):
        rate = mu * np.exp(t)
        t += ((count - rate)*variance - t) / (1 + rate*variance)
    rate = mu * np.exp(t)
    return (count * (np.log(mu) + t) - rate - .5*t*t/variance
            - .5*np.log1p(variance*rate))


def evidence(table, qc, states):
    mu, variance = neutral_depth(table, qc['sigma'][:, None]**2)
    q = qc['error'][:, None]
    k = qc['precision'][:, None]
    a, b = table['MAJOR'], table['MINOR']
    out = np.empty(mu.shape + (len(states), 3))
    alleles, depths = {}, {}

    def log_beta_part(u, w):
        # Terms depending only on observed counts cancel across states.
        return gammaln(a+u)-gammaln(u)+gammaln(b+w)-gammaln(w)

    for j, (x, z) in enumerate(states):
        for d in range(3):
            major = x * (.075 if z and d == 1 else 1.)
            minor = z * (.075 if d == 2 else 1.)
            r = (major+minor)/2
            f = min(major, minor)/(2*r)
            if f not in alleles:
                p = np.maximum(q+(1-2*q)*f, 1e-12)
                u, w = p*k, (1-p)*k
                lik = log_beta_part(u, w)
                if f != .5:
                    lik = np.logaddexp(lik, log_beta_part(w, u))-np.log(2.)
                alleles[f] = lik
            if r not in depths:
                depths[r] = depth_loglik(table['OBS'], mu*r, variance)
            out[:, :, j, d] = alleles[f] + depths[r]
    return out
