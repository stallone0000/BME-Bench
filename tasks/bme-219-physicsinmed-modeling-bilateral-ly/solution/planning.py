"""Robust joint field selection and inverse planning."""
import numpy as np
from scipy.optimize import linprog

bits = np.arange(256)[:,None] >> np.arange(7,-1,-1) & 1


def fields(c,m):
    pos = c['scans'].max(0)
    ok = (bits>=pos).all(1) & (np.quantile(m,.975,axis=0)<c["tau"])
    return np.flatnonzero(ok)


def refine(c,f,keep):
    # Optimize robust envelopes for the chosen functional volumes.
    n = len(c['bath'])
    a = c['target'].reshape(-1,n)
    organ = c['organ'].reshape(3,36,n)
    sel = np.flatnonzero(keep.ravel())
    fixed = np.vstack([-a,a,c['cord'].reshape(-1,n),organ[:,~keep.ravel()].reshape(-1,n)])
    rhs = np.r_[-np.tile(bits[f].repeat(3),3),np.full(len(a),1.32),
                np.full(12,.65),np.full(3*(36-len(sel)),.95)]
    mat = np.block([[fixed,np.zeros((len(fixed),len(sel)))],
                    [organ[:,sel].reshape(-1,n),-np.tile(np.eye(len(sel)),(3,1))]])
    # Penalize the largest of the three functional-volume sums.
    mat = np.pad(mat, ((0,0),(0,1)))
    extra = np.zeros((3,mat.shape[1]))
    extra[sel//12,n+np.arange(len(sel))] = 1.
    extra[:,-1] = -1.
    res = linprog(np.r_[c['bath']*.025,np.ones(len(sel)),1.6],np.vstack([mat,extra]),
                  np.r_[rhs,np.zeros(len(sel)*3+3)],bounds=[(0,1.5)]*n+[(0,.95)]*len(sel)+[(0,None)],
                  method='highs-ds')
    if res.success:
        return res.x[:n]


def search(c,f,rng):
    # Multi-start exchange on a bank of sparse directional patterns.
    t = c['target']
    owner = t.mean(0).reshape(8,3,-1).mean(1).argmax(0)
    groups = [np.flatnonzero(owner==i) for i in np.flatnonzero(bits[f])]
    scale = 1/t.reshape(3,8,3,-1).min((0,2)).max(0)
    o = np.moveaxis(c['organ'].max(0)*scale,2,0)
    b = c['bath']*scale
    count = 160
    ix = np.stack([rng.choice(g,count) for g in groups])
    total = o[ix].sum(0)
    for epoch in range(4):
        for j in rng.permutation(len(ix)):
            left = total-o[ix[j]]
            g = groups[j]
            cand = left[:,None]+o[g]
            loss = np.sort(cand,axis=3)[:,:,:,:8].sum(3)
            score = loss.sum(2)+.025*b[g]+1.6*loss.max(2)
            ix[j] = g[score.argmin(1)]
            total = left+o[ix[j]]
    loss = np.sort(total,axis=2)[:,:,:8].sum(2)
    score = loss.sum(1)+.025*b[ix].sum(0)+1.6*loss.max(1)
    best = score.argmin()
    return total[best].argsort(axis=1).argsort(axis=1)<8


def optimize(c,m):
    valid = fields(c,m)
    risk = m.mean(0)
    rng = np.random.default_rng(128)
    f = valid[(bits[valid].sum(1)+risk[valid]).argmin()]
    keep = search(c,f,rng)
    w = refine(c,f,keep)
    return int(f),w
