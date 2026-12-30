def identify(r, H):
    # Compute short-window marginals in a decorrelating basis. Every
    # projected variance includes finite-window leakage.
    from scipy.special import softmax, logsumexp
    prob, sd, rho = r['fault']
    y, D = r['y'], r['leads']
    B, M, L = y.shape
    cut = M//2
    W = L-int(r['gap'][0])
    starts = L-W+1

    def model(length, rows):
        lag = np.abs(np.subtract.outer(np.arange(length), np.arange(length)))
        U = dct(np.eye(length), norm='ortho', axis=0)
        cov = r['decay'][:, None, None]**lag * np.cos(
            np.pi/100 * r['freq'][:, None, None]*lag)
        power = np.diagonal(U @ cov @ U.T, axis1=1, axis2=2).T
        strength = np.diag(U @ (sd**2*rho**lag) @ U.T)
        h = H[:, :rows]
        base = (h[:, None]*power[None, :, None, :]) @ h.transpose(0, 2, 1)[:, None]
        base += np.eye(rows)*r['sigma'][:, None, :rows, None]**2
        return U, strength, base

    def evidence(data, strength, base):
        # Include all used electrodes and a final clean hypothesis. Rank-one
        # covariance updates give each alternative's change in log evidence.
        rows = data.shape[2]
        selected = np.nonzero(np.any(D != 0, axis=1))[1].reshape(B, -1)
        proj = D.transpose(0, 2, 1)[np.arange(B)[:, None], selected, :rows][:, None]
        prec = np.linalg.inv(base)
        weighted = prec @ data
        info = ((proj @ prec) * proj).sum(-1)
        score = proj @ weighted
        scale = 1+strength[None, :, None]*info
        gain = .5*(strength[None, :, None, None]*score**2/scale[..., None] -
                   np.log(scale)[..., None]).sum(1)
        return np.pad(gain, ((0, 0), (0, 1), (0, 0)))-.5*(data*weighted).sum((1, 2))[:, None, :]

    # Condition on the complete first bank. Replace the marginal on
    # the overlap by its joint likelihood with the second bank.
    data = np.empty((B, starts, M, W))
    data[:, :, :cut] = np.lib.stride_tricks.sliding_window_view(
        y[:, :cut], W, axis=-1).transpose(0, 2, 1, 3)
    data[:, :, cut:] = y[:, None, cut:, :W]
    U, strength, base = model(W, M)
    v = (data @ U.T).transpose(0, 3, 2, 1)
    joint = evidence(v, strength, base)
    joint -= evidence(v[:, :, :cut], strength, base[:, :, :cut, :cut])
    U, strength, base = model(L, cut)
    joint += evidence((U @ y[:, :cut].transpose(0, 2, 1))[..., None], strength, base)
    joint[:, :-1] += np.log(prob/((1-prob)*(joint.shape[1]-1)))
    selected = np.nonzero(np.any(D != 0, axis=1))[1].reshape(B, -1)
    rows = np.arange(B)
    offset = logsumexp(joint, axis=1).argmax(1)
    best = joint[rows, :, offset].argmax(1)
    locations = np.column_stack([selected, np.full(B, D.shape[2])])
    contact = np.pad(D, ((0, 0), (0, 0), (0, 1)))[rows, :, locations[rows, best]]
    mass = softmax(joint.reshape(B, -1), axis=1).reshape(joint.shape)
    faults = np.zeros((B, D.shape[2]+1))
    faults[rows[:, None], locations] = mass.sum(2)
    return offset, contact, mass.sum(1), faults


