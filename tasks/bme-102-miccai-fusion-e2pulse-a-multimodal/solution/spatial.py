from itertools import combinations
from scipy.ndimage import uniform_filter1d


def separate(record, tag):
    a = record[tag+'_basis']
    y = record[tag+'_value']
    sd = record[tag+'_sd']
    valid = record[tag+'_valid']
    # All three fields are fitted together. Reduce leverage of a single
    # misregistered tile before estimating inverse variance.
    w0 = valid/sd**2
    w = w0
    eye = np.eye(3)*1e-7
    for scale in (10, 5, 3.5, 3., 3., 3., 3., 3., None):
        lhs = (a.T[None]*w[:, None])@a
        cov = np.linalg.inv(lhs+eye)
        beta = (cov@((w*y)@a)[:,:,None])[:,:,0]
        if scale is None:
            break
        u = (y-beta@a.T)/sd
        w = w0/(1+(u/scale)**2)**1.5
    # Look for alternate consensus sets where several overlapping
    # bursts have swamped a high leverage color or polarity group.
    bad = (np.sum((abs(u)>2.75)*valid,axis=1)>=2) & (valid.sum(axis=1)>=6)
    if bad.any():
        triples = np.array(list(combinations(range(len(a)),3)))
        triples = triples[abs(np.linalg.det(a[triples]))>.05]
        fits = np.einsum("kij,bkj->bki",np.linalg.inv(a[triples]),y[bad][:,triples])
        dev = (fits@a.T-y[bad,None])/sd[bad,None]
        cost = (np.minimum(dev*dev,10)*valid[bad,None]).sum(-1)
        best = np.argmin(cost,axis=1)
        u[bad] = -dev[np.arange(len(best)),best]
    # Burst contamination persists across bins. Use neighboring evidence
    # to identify untrustworthy tiles even at the zero crossings.
    activity = uniform_filter1d(np.minimum(u*u,25)*valid,9,axis=0)
    stable = w0/(1+(activity/5)**3)
    for _ in range(6):
        w = stable/(1+(u/3.5)**2)**1.5
        cov = np.linalg.inv((a.T[None]*w[:,None])@a+eye)
        beta = (cov@((w*y)@a)[:,:,None])[:,:,0]
        u = (y-beta@a.T)/sd
    # Reject views with inadequate redundancy or inconsistent consensus.
    good = ((abs(u)<3)*valid).sum(axis=1)
    info = 1/cov[:,0,0]
    info[good<6] = 0
    info *= np.minimum(1., (w*sd**2).sum(1)/8)**2
    return beta[:,0], info


def extract(record):
    return separate(record,'e'), separate(record,'r')
