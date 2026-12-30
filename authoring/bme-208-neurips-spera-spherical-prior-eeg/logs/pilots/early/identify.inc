def identify(r, H, spatial_only=False):
    # Likelihood over both the burst start and the contact. Evaluate in
    # coordinates where the short temporal covariances are nearly diagonal.
    prob, sd, rho = r['fault']
    y = r['y']
    B, M, L = y.shape
    cut = M//2
    gap = int(r['gap'][0])
    W = L-gap
    lag = np.abs(np.subtract.outer(np.arange(W), np.arange(W)))
    if spatial_only:
        strength, vec = np.linalg.eigh(sd**2*rho**lag)
        U = vec.T
        power = np.ones((W, H.shape[-1]))
    else:
        U = dct(np.eye(W), norm='ortho', axis=0)
        cov = r['decay'][:, None, None]**lag * np.cos(
            np.pi/100 * r['freq'][:, None, None]*lag)
        power = np.diagonal(U @ cov @ U.T, axis1=1, axis2=2).T
        strength = np.diag(U @ (sd**2*rho**lag) @ U.T)
    base = (H[:, None]*power[None, :, None, :]) @ H.transpose(0, 2, 1)[:, None]
    base += np.eye(M)*r['sigma'][:, None, :, None]**2
    D = r['leads']
    prec = np.linalg.inv(base)
    # The reference-only interval changes between hypotheses. Compare the
    # conditional cost of the burst given the simultaneous reference data.
    ref = np.linalg.inv(base[:, :, :cut, :cut])
    data = np.empty((B, gap+1, M, W))
    data[:, :, :cut] = np.lib.stride_tricks.sliding_window_view(
        y[:, :cut], W, axis=-1).transpose(0, 2, 1, 3)
    data[:, :, cut:] = y[:, None, cut:, :W]
    v = (data @ U.T).transpose(0, 3, 2, 1)
    w = prec @ v
    energy = (v*w).sum((1, 2))
    r0 = v[:, :, :cut]
    energy -= (r0*(ref @ r0)).sum((1, 2))
    proj = D.transpose(0, 2, 1)[:, None]
    information = ((proj @ prec) * proj).sum(-1)
    score = proj @ w
    scale = 1+strength[None, :, None]*information
    odds = .5*(strength[None, :, None, None]*score**2/scale[..., None] -
               np.log(scale)[..., None]).sum(1)
    used = np.any(D != 0, axis=1)
    odds += np.log(prob/((1-prob)*used.sum(1)))[:, None, None]
    odds[~used] = -np.inf
    joint = np.concatenate([odds, np.zeros((B, 1, gap+1))], axis=1)
    joint -= .5*energy[:, None]
    from scipy.special import logsumexp
    offset = logsumexp(joint, axis=1).argmax(1)
    rows = np.arange(B)
    best = joint[rows, :, offset].argmax(1)
    contact = np.pad(D, ((0, 0), (0, 0), (0, 1)))[rows, :, best]
    return offset, contact


