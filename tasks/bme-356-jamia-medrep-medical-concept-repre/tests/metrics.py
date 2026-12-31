import numpy as np

def score(data, truth, p, table):
    unpinned = data['pins'] < 0
    domain = np.arange(len(p))[:,None]%4
    hit = np.take_along_axis(p, truth[...,None], axis=2)[...,0]
    nll = -np.log(np.maximum(hit[unpinned & ((domain==0)|(domain==3))],1e-8)).mean()
    brier = (1-2*hit + (p*p).sum(2))[unpinned & (domain==1)].mean()
    distance = abs(truth[...,None]-np.arange(10))
    lab = (distance*p).sum(2)[unpinned & (domain==2)].mean()
    severe = (p*(distance>=2)).sum(2)[unpinned & ((domain==1)|(domain==2))].mean()
    # Propagate through the reference token table over complete admissions.
    ids = data['ext_visits']
    family, local = ids//10, ids%10
    z = table.astype(float).reshape(len(p),10,-1)
    def embed(t):
        return np.stack([t[family[:,day],local[:,day]] for day in range(2)],1).mean((1,2))
    predicted = embed(p@z)
    target = embed(z[np.arange(len(p))[:,None],truth])
    mse = ((target-predicted)**2).mean()
    return np.array([nll,brier,lab,severe,mse])
