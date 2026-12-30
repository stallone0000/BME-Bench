def identify(r, H):
    # Spatial Gaussian ML with exact colored fault spectrum. All contacts
    # including the shared reference compete against the clean model.
    prob, sd, rho = r['fault']
    y = r['y']
    B, M, L = y.shape
    lag = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    strength, vec = np.linalg.eigh(sd**2*rho**lag)
    base = H @ H.transpose(0, 2, 1) + np.eye(M)*r['sigma'][:, :, None]**2
    D = r['leads']
    proj = D.transpose(0, 2, 1) @ np.linalg.inv(base)
    information = (proj * D.transpose(0, 2, 1)).sum(-1)
    score = proj @ (y @ vec)
    scale = 1+strength*information[..., None]
    evidence = .5*(strength*score**2/scale - np.log(scale)).sum(-1)
    used = np.any(D != 0, axis=1)
    evidence += np.log(prob/((1-prob)*used.sum(1)))[:, None]
    evidence[~used] = -np.inf
    best = evidence.argmax(1)
    rows = np.arange(B)
    return D[rows, :, best]*(evidence[rows, best] > 0)[:, None]

