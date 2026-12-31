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
    for scale in (.80,.40,.24,.18,.17,.17,.18,.24,.34,.48,.53):
        normal = basis.T @ (w[:,:,None]*basis) + .010*eye
        rhs = (a*w)@basis
        coeff = np.linalg.solve(normal,rhs[...,None])[...,0]
        error = a-coeff@basis.T
        ratio = (error/scale)**2
        w = present/(1+ratio**(2 if scale>=.34 and scale<=.53 else 1))
    estimate = mu+coeff[:,:tissue.shape[1]]@tissue.T
    estimate += .27*w*error
    return np.where(present,np.clip(estimate,-12,12),np.nan)
