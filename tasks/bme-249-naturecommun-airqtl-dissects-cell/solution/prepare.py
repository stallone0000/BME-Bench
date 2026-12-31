import numpy as np
from scipy.optimize import linear_sum_assignment


def _summarize(y, n, q):
    # Compute one transcriptome-wide burst mask before fitting any blocks.
    # Accumulate in float64 without expanding the full cell matrix.
    block = 256
    energy = np.einsum('ij,ij->j', y, y, dtype=float) / len(y)
    starts = np.r_[0, n.cumsum()[:-1]]
    good = energy < np.median(energy) + 15
    good |= energy == np.repeat(np.minimum.reduceat(energy, starts), n)
    n = np.add.reduceat(good.astype(int), starts)
    q = q[good]
    starts = np.r_[0, n.cumsum()[:-1]]
    cells = np.repeat(np.arange(len(n)), n)

    def means(a):
        return np.add.reduceat(a, starts, axis=1) / n

    basis = np.stack([q, q*q, np.tanh(q), np.sin(q)])
    group_basis = means(basis)
    proj = np.linalg.pinv(basis - group_basis[:, cells])

    def fit(data):
        coef = data @ proj
        resid = data - coef @ basis
        loc = np.stack([np.median(resid[:, s:s+k], axis=1)
                        for s, k in zip(starts, n)], axis=1)
        # Alternate bounded location and slope updates within each library.
        for i in range(4):
            if i:
                resid = data - coef @ basis
            resid -= loc[:, cells]
            if i == 0:
                scale = np.sqrt(np.mean(np.minimum(resid**2, 2), axis=1))[:, None]
            clip = (2.2 if i else 1.6) * np.maximum(scale, 1e-6)
            step = np.clip(resid, -clip, clip)
            delta = step @ proj
            coef += delta
            loc += means(step) - delta @ group_basis
        return loc, means(np.minimum(resid**2, 6*scale**2))

    locations = np.empty((len(y), len(n)))
    scatter = np.empty_like(locations)
    for start in range(0, len(y), block):
        rows = slice(start, start + block)
        locations[rows], scatter[rows] = fit(y[rows, good].astype(float))
    # Pool per-gene scatter only after fitting, including any short last block.
    variance = scatter.mean(0) * n / np.maximum(n - 1, 1)
    return locations, np.where(n == 1, .8, variance)


def _residual(z):
    z = z-z.mean(1,keepdims=True)
    val,v = np.linalg.eigh(z.T@z)
    r = min(16, np.sum(val>3*np.median(val)))
    if r:
        z = z-(z@v[:,-r:])@v[:,-r:].T
    return z


def _match(corr):
    return linear_sum_assignment(-corr)[1]


def _align(z0,z1,dosage):
    # Match libraries first using residual donor-specific expression.
    a,b = _residual(z0),_residual(z1)
    pair = _match(a.T@b)
    b = b[:,pair]
    g = dosage-dosage.mean(2,keepdims=True)
    # Choose the manifest with the stronger aggregate cis signal.
    def strength(x):
        return np.sum((g@x[...,None])**2)/max(np.sum(x*x),1e-9)
    if strength(a) + strength(b) < strength(a[:,pair.argsort()])+strength(b[:,pair.argsort()]):
        first = pair.argsort()
    else:
        first = np.arange(len(pair))
    # Align paired donors to the independent genotype manifest. Remove
    # broad population structure before comparing local cis fingerprints.
    d = len(pair)
    flat = g.reshape(-1,d)
    val,v = np.linalg.eigh(flat.T@flat)
    pc = v[:,val>2*max(np.median(val),1e-8)]
    g -= (g@pc)@pc.T
    g /= np.sqrt(np.mean(g*g,axis=2,keepdims=True)+.10)
    flat = g.reshape(-1,d)
    for _ in range(4):
        score = np.zeros((d,d))
        for z in (a-b, a+b):
            x = z[:,first]
            x = x/np.maximum(np.sqrt(np.mean(x*x,axis=1,keepdims=True)),.05)
            # Each row of the assignment matrix excludes the donor being
            # predicted, also for off-diagonal candidate assignments.
            slope = g@x[...,None]
            pred = (g.transpose(0,2,1)@slope)[...,0]
            self_term = (g*(x**2)[:,None,:]).reshape(-1,d).T@flat
            score += x.T@pred-self_term
        update = _match(score).argsort()
        if np.all(update==np.arange(d)):
            break
        first = first[update]
    return first,pair[first]


def prepare(y,dosage,counts,quality):
    m,p,d = dosage.shape
    split = counts[:d].sum()
    a,sa = _summarize(y[:,:split],counts[:d],quality[:split])
    b,sb = _summarize(y[:,split:],counts[d:],quality[split:])
    i,j = _align(a,b,dosage)
    z = np.c_[a[:,i],b[:,j]]
    # Model corrected library depth and heterogeneity in the total covariance.
    scatter = np.r_[sa[i],sb[j]]
    depth = np.r_[counts[i],counts[d+j]]
    variance = np.maximum(scatter, .03)/depth
    k = np.kron(np.full((2,2),.11)+.015*np.eye(2),np.eye(d))
    cov = k+np.diag(variance)
    chol = np.linalg.cholesky(cov)
    centered = z.reshape(m,2,d)
    centered = (centered-centered.mean(2,keepdims=True)).reshape(m,2*d)
    white = np.linalg.solve(chol,centered.T)
    white /= np.maximum(np.linalg.norm(white,axis=0),1e-8)
    val,vec = np.linalg.eigh(white@white.T)
    r = min(20,np.sum(val>3*np.median(val)))
    c = np.zeros((2*d,20))
    if r:
        c[:,:r] = chol@vec[:,-r:]
    # Choose a common scale for the engine's fixed input-count term.
    k = 10*cov-np.diag(1/counts)
    e,v = np.linalg.eigh(k)
    return z.clip(-100,100),c.clip(-100,100),(v*np.clip(e,.001,49))@v.T
