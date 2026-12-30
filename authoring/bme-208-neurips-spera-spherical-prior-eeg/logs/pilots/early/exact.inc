def identify(r, H):
    """Marginalize the hidden contact and start within each acquisition gate."""
    from scipy.special import softmax, logsumexp
    prob, sd, rho = r['fault']
    y, D = r['y'], r['leads']
    B, M, L = y.shape
    cut = M//2
    W = L-int(r['gap'][0])
    starts = L-W+1
    used = np.nonzero(np.any(D != 0, axis=1))[1].reshape(B, -1)
    locations = np.column_stack([used, np.full(B, D.shape[2])])
    A = np.pad(D.transpose(0, 2, 1), ((0, 0), (0, 1), (0, 0)))
    A = A[np.arange(B)[:, None], locations]
    # Time-major covariance, including the two unobserved quadratures
    # through the lag kernel. Treat the burst as a view of a full bank.
    lag = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    cov = r['decay'][:, None, None]**lag * np.cos(
        np.pi/100 * r['freq'][:, None, None]*lag)
    blocks = np.einsum('bik,bjk,ktl->btilj', H, H, cov, optimize=True)
    base = np.ascontiguousarray(blocks.reshape(B, L*M, L*M))
    diag = np.arange(L*M)
    base[:, diag, diag] += np.tile(r['sigma']**2, L)
    event = sd**2*rho**lag
    idx = np.arange(L*M).reshape(L, M)
    first, last = idx[:, :cut].ravel(), idx[:, cut:].ravel()
    order = np.r_[first, last]
    n = len(first)
    base = base[:, order[:, None], order]
    ref = y[:, :cut].transpose(0, 2, 1).reshape(B, n, 1)
    burst = y[:, cut:, :W].transpose(0, 2, 1).reshape(B, -1)
    take = np.arange(burst.shape[1])[None, :] + np.arange(starts)[:, None]*(M-cut)
    joint = np.empty((B, locations.shape[1], starts))
    for j in range(locations.shape[1]):
        a = A[:, j, order % M]
        S = base + (a[:, :, None]*a[:, None, :])*event[order[:, None]//M, order//M]
        # Factor the long observed bank once for all possible shifts.
        R = np.linalg.cholesky(S[:, :n, :n])
        rhs = np.concatenate((ref, S[:, :n, n:]), axis=-1)
        v = triangular(R, rhs)
        x, cross = v[:, :, 0], v[:, :, 1:]
        cost = (x*x).sum(-1) + logdet(R)
        conditional = S[:, n:, n:] - cross.transpose(0, 2, 1) @ cross
        residual = burst[:, None] - (x[:, None] @ cross)[:, 0, take]
        lower = np.linalg.cholesky(conditional[:, take[:, :, None], take[:, None, :]])
        w = triangular(lower, residual[..., None])[..., 0]
        joint[:, j] = -.5*(cost[:, None]+(w*w).sum(-1)+logdet(lower))
    joint[:, :-1] += np.log(prob/((1-prob)*used.shape[1]))
    mass = softmax(joint.reshape(B, -1), axis=1).reshape(joint.shape)
    faults = np.zeros((B, D.shape[2]+1))
    faults[np.arange(B)[:, None], locations] = mass.sum(2)
    offset = logsumexp(joint, axis=1).argmax(1)
    best = joint[np.arange(B), :, offset].argmax(1)
    return offset, A[np.arange(B), best], mass.sum(1), faults


def triangular(L, b):
    import torch
    return torch.linalg.solve_triangular(torch.from_numpy(L), torch.from_numpy(b), upper=False).numpy()


def logdet(L):
    return 2*np.log(np.diagonal(L, axis1=-2, axis2=-1)).sum(-1)


