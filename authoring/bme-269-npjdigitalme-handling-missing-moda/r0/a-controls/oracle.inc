    out = np.full_like(x, np.nan)
    keep = np.isfinite(x).any(axis=1)
    if keep.any():
        out[keep] = correct(central, local, x[keep])
    return out


def modes(a):
    eig, vec = np.linalg.eigh(a.T @ a / len(a))
    use = eig > max(.04, 6*np.median(eig))
    return vec[:,use]*np.sqrt(eig[use])


def correct(c, l, x):
    # Learn tissue modes separately from the residual acquisition process.
    mu = c.mean(0)
    tissue = modes(c-mu)
    residual = l-c
    offset = np.median(residual,axis=0)
    r = residual-offset
    z = np.clip(r,-1.7,1.7)
    for i in range(16):
        u = modes(z)
        fit = z@np.linalg.pinv(u.T)@u.T
        scale = max(.18, 1.3*.77**i)
        z = fit + np.clip(r-fit,-scale,scale)
    # Recenter across paired reads after suppressing focal failures.
    offset += z.mean(0)
    artifact = modes(z-z.mean(0))*1.45
    basis = np.column_stack((tissue,artifact))
    a = np.nan_to_num(x-mu-offset)
    present = np.isfinite(x)
    w = present.astype(float)
    eye = np.eye(basis.shape[1])
    # Sparse corruption competes with large, genuine biological responses.
    # Seek a compact set of exclusions with large predictive innovations.
    def solve(w):
        normal = basis.T @ (w[:,:,None]*basis) + .009*eye
        rhs = (a*w)@basis
        coeff = np.linalg.solve(normal,rhs[...,None])[...,0]
        return coeff, a-coeff@basis.T, normal

    def cost(c,e):
        return np.sum(np.minimum(e**2,.191)*present,axis=1)+.009*np.sum(c*c,axis=1)

    rows = np.arange(len(w))
    for i in range(5):
        coeff, error, normal = solve(w)
        leverage = ((basis@np.linalg.inv(normal))*basis).sum(2)
        d = w*error**2/np.maximum(1-leverage,.003)
        worst = d.argmax(1)
        active = d[rows,worst]>.19
        w[active,worst[active]] = 0
        if not active.any():
            break
    base, residual, _ = solve(w)
    support = w
    # Second candidate from continuous robust fitting.
    w = present.astype(float)
    for scale in (.80,.42,.26,.18,.17,.20,.31,.45):
        coeff, error, _ = solve(w)
        ratio = (error/scale)**2
        w = present/(1+ratio**(2 if scale==.45 else 1))
    choose = cost(base,residual) < cost(coeff,error)
    w = np.where(choose[:,None], support, w)
    for i in range(3):
        coeff, error, _ = solve(w)
        w = present * (abs(error)<.44)
    estimate = mu+coeff[:,:tissue.shape[1]]@tissue.T
    estimate += .27*w*error
    return np.where(present,np.clip(estimate,-12,12),np.nan)
