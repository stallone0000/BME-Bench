import numpy as np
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
"""Sensor separation and registration in calibrated units."""
import numpy as np
from scipy import sparse as sp
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks
from scipy.sparse.linalg import splu


def diff(n, k):
    c = np.diff(np.eye(k+1),n=k,axis=0).ravel()
    return sp.diags(c,range(k+1),shape=(n-k,n),format='csr')


def rows(m,w):
    return m.multiply(w[:,None]).tocsr()


def reconstruct(data):
    (event, evw), (color, cw) = data
    n = len(event)
    t = np.arange(0,n,2)
    grid = np.linspace(0,n-2,5)
    basis = np.stack([np.interp(t,grid,row) for row in np.eye(5)],axis=1)
    # Discrete optical response including endpoint extension.
    h = gaussian_filter1d(np.eye(21)[10],2.6)
    taps = np.clip(np.arange(n)[:,None]+np.arange(-10,11),0,n-1)
    H = sp.csr_matrix((np.tile(h,n),taps.ravel(),np.arange(n+1)*21),shape=(n,n))
    D,Q,J = (diff(n,k) for k in (1,2,3))
    reg = (Q.T@Q/.10**2 + J.T@J/.021**2 + .12*sp.eye(n)).tocsc()
    d = np.zeros(5)
    ewt = evw[1:]
    rwt = cw
    # Profile the pulse out of the clock update. Allow broad residuals
    # until timing is close enough to distinguish phase from corruption.
    ref = np.zeros(n)
    weight = sp.diags(ref)
    for it in range(14):
        u = np.clip(t + basis@d,0,n-1.000001)
        left = u.astype(int)
        f = u-left
        R = rows(H[left],1-f) + rows(H[left+1],f)
        A = rows(D,ewt).T
        B = rows(R,rwt).T
        lu = splu((reg+weight+A@D+B@R).tocsc(),permc_spec='NATURAL')
        x = lu.solve(ref+A@event[1:]+B@color)
        er = event[1:]-D@x
        rr = color-R@x
        grad = ((H[left+1]-H[left])@x)[:,None]*basis
        grad[(u==0)|(u>=n-1.000001)] = 0
        cross = B@grad
        normal = grad.T@(rwt[:,None]*grad) - cross.T@lu.solve(cross)
        step = np.linalg.solve(normal+np.eye(5)*.3,grad.T@(rwt*rr)-.09*d)
        if it == 13:
            break
        d = np.clip(d+np.clip(step,-3,3),-5,5)
        if it>=2:
            ewt = evw[1:]/(1+(er**2*evw[1:]/16)**2)
            rwt = cw/(1+(rr**2*cw/16)**2)
    x = (x-x.mean())/x.std()
    return np.diff(x,prepend=x[0]), gaussian_filter1d(x,2.6,mode='nearest'), d
