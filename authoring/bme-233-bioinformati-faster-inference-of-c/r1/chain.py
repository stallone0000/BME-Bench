def exchange(ns, donor, fraction):
    """Probability polynomial for the number of derived copies after replacement."""
    shape = tuple(n + 1 for n in ns)
    d = np.prod(shape) - 2
    matrix = np.zeros((d, d))
    for j in range(d):
        counts = list(np.unravel_index(j + 1, shape))
        target = 1 - donor
        immigrant = fraction * counts[donor] / ns[donor]
        distribution = np.ones(1)
        for copy in range(ns[target]):
            prob = immigrant + (1 - fraction) * (copy < counts[target])
            distribution = np.r_[distribution * (1 - prob), 0.] + np.r_[0., distribution * prob]
        for k, mass in enumerate(distribution):
            counts[target] = k
            row = np.ravel_multi_index(tuple(counts), shape) - 1
            if 0 <= row < d:
                matrix[row, j] = mass
    return matrix


def advance(t, f, cumulative, branch, pulse):
    next_t = np.empty_like(t)
    next_b = f.copy()
    for c in range(5):
        next_t[c] = t[c] @ pulse @ cumulative[0]
        next_b[c] += t[c] @ pulse @ branch[0]
        if c:
            next_t[c] += t[0] @ pulse @ cumulative[c]
            next_b[c] += t[0] @ pulse @ branch[c]
    return next_t, next_b


def rollout(ns, T, F, H, D, E):
    truth, source = T, F
    cached, approx = H, F
    peaks = []
    records = []
    for n, p in enumerate((0, .18, .32, .08, .24, .40), start=1):
        if n > 1:
            event = exchange(ns, n % 2, p)
            truth, source = advance(T, F, truth, source, event)
            cached, approx = advance(H, F, cached, approx, event)
        transfer_err, info = compute_scores(truth, source, cached, D, E)
        branch_err = (2 * np.sqrt(D.shape[1]) * np.max(np.abs(D * (source - approx)), axis=1)
                      / np.linalg.norm(D * source, axis=1))
        scores = np.maximum(np.sqrt(n) * transfer_err, branch_err)
        peaks.append(scores)
        records.append(dict(horizon=n, branch=branch_err.tolist(), scores=scores.tolist(), **info))
    return np.max(peaks, axis=0), records


