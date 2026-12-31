
def register(case):
    p, l = case["parent"], case["level"]
    group = np.where(l < 3, -1, np.where(l == 3, np.arange(len(l)), p))
    d = np.arange(-3, 4)
    idx = np.arange(32) + d[:, None] + 4
    r = case["radius"]
    # Remove inter-scan magnification using the paired mean.
    a = r[:, 0, None, 4:36]
    b = r[:, 1, idx]
    wall = (a/a.mean(2,keepdims=True) - b/b.mean(2,keepdims=True))
    # Cauchy robust costs, plus informative match of the contrast profiles.
    y = (case["hu"]-45)/case["blood"][:,:,None]
    diff = y[:,0,None,4:36] - y[:,1,idx]
    sig = np.linalg.norm(case["noise"]/case["blood"], axis=1)
    cost = 2*np.log1p((wall/.13)**2).sum(2)
    cost += np.nansum(np.log1p((diff/(2*sig[:,None,None]))**2), axis=2)
    out = np.zeros(len(p),dtype=int)
    for g in np.unique(group):
        loss = cost[group==g].sum(0)
        loss[3] -= 1.3
        out[group == g] = d[loss.argmin()]
    return out
