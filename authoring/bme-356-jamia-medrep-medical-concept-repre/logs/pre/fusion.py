import numpy as np
from scipy.special import softmax


def summarize(self, features, adjacency, visits, tokens):
    # Stabilized conditional co-occurrence histograms and serial transitions.
    f = len(features)//10
    ids = visits.reshape(-1,8)
    counts = np.zeros((f*10,f*10))
    for u in range(8):
        for v in range(u):
            np.add.at(counts, (ids[:,u],ids[:,v]), 1)
    counts += counts.T
    np.fill_diagonal(counts,0)
    counts = np.sqrt(counts)
    return features.astype(float).reshape(f,10,-1), adjacency.astype(float), counts


def crosswalk(self, reference, external, pins):
    x,a,c = reference
    y,b,d = external
    f = len(x)
    def unit(m):
        return m / np.maximum(np.linalg.norm(m,axis=-1,keepdims=True),1e-9)
    def T(m):
        return m.swapaxes(-1,-2)
    def centered(z):
        return unit(z-z.mean(1,keepdims=True))
    xx, yy = centered(x),centered(y)
    fixed = np.eye(10)[pins] * (pins>=0)[...,None]
    allowed = (pins<0)[...,None] & (fixed.sum(1)==0)[:,None,:]
    base = unit(y.mean(1)).T @ unit(x.mean(1)) + (T(yy) @ fixed @ xx).sum(0)
    p = fixed + allowed/8
    def compare(left, right):
        # Map neighboring rows to the current reference ordering.
        mapped = (left.reshape(-1,f,10)[:, :,None,:] @ p).reshape(f*10,-1)
        cos = unit(mapped).reshape(f,10,-1) @ T(unit(right).reshape(f,10,-1))
        return cos
    for k in range(16):
        u,_,v = np.linalg.svd(base + min(.8,k/10)*(T(yy) @ (p-fixed) @ xx).sum(0))
        sim = yy @ (u@v) @ T(xx)
        context = compare(d,c)
        graph = compare(b,a)
        logits = (sim*7 + (context-context.mean(1,keepdims=True))*15 + 4*graph)*min(1.45,.72+.11*k)
        w = softmax(np.where(allowed,logits,-1000),axis=2) * allowed + fixed
        for _ in range(18):
            w /= w.sum(1,keepdims=True)
            w /= w.sum(2,keepdims=True)
        p = .28*p + .72*w
    return np.where(allowed,p*.99+.01/8,fixed)
