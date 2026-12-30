import numpy as np
from math import comb
from scipy.special import softmax
from scipy.sparse import csr_matrix


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    expressed = np.stack((het*0,het,het*0+1))
    raw = .009+.982*((1-rho)*expressed+rho*ambient)
    hwe = np.stack(((1-freq)**2,2*freq*(1-freq),freq**2))
    # Allow residual allelic contamination in the projected sufficient statistics.
    raw += .08*rate*(ambient-raw)
    post = softmax(np.log(hwe)[:,None]+count*np.log(raw[:,None])
                   +(total-count)*np.log1p(-raw[:,None]),axis=0)
    dosage = post[1]/2+post[2]
    p = .009+.982*((.96-rho)*expressed+(rho+.04)*ambient)
    # Compute all per-locus predictive probabilities before scoring cells.
    # Ordered pair columns keep the two possible mixing directions separate.
    i,j = np.triu_indices(k,1)
    u,v = np.r_[i,j],np.r_[j,i]
    n = len(i)
    q = [np.sum(post*p[:,None]**h,axis=0) for h in range(5)]
    moments = [1.]
    for h in range(1,5):
        mix = sum(comb(h,b)*minor**b*(1-minor)**(h-b)*q[b][u]*q[h-b][v]
                  for b in range(h+1))
        moments.append(np.vstack((q[h],mix)).T.copy())
    cells,loci = np.nonzero(alt+ref)
    key = 5*alt[cells,loci]+ref[cells,loci]
    scores = np.zeros((len(alt),k+2*n))
    for code in np.unique(key):
        a,r = divmod(int(code),5)
        prob = sum((-1)**b*comb(r,b)*moments[a+b] for b in range(r+1))
        prob *= 1-burst
        if a*r==0:
            prob += burst*(moments[1] if a else 1-moments[1])
        mask = key==code
        obs = csr_matrix((np.ones(mask.sum()),(cells[mask],loci[mask])),shape=alt.shape)
        scores += obs.dot(np.log(prob.clip(1e-15)))
    s = scores[:,:k]+np.log((1-prior)/k)
    d = np.logaddexp(scores[:,k:k+n],scores[:,k+n:])+np.log(prior/(2*n))
    return dosage,softmax(np.column_stack((s,d)),axis=1)
