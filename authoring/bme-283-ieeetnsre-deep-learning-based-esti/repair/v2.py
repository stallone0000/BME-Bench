def synchronize(x, stamps, lab, forces):
    """Align participant-specific motion cues, then reconcile the two clocks."""
    from scipy.ndimage import median_filter, gaussian_filter1d
    from scipy.interpolate import BSpline

    n = len(x)
    t = np.arange(n)
    if n < 250:
        return t[:, None] + np.clip(np.nanmedian(stamps-t[:, None], axis=0), -24, 24)

    def features(v):
        # Compare in a common gait band. Reject transient artifacts before filtering.
        m = median_filter(v, size=(9, 1), mode='nearest')
        scale = np.median(abs(v-m), axis=0) * 8 + .15*v.std(0)
        z = gaussian_filter1d(m + np.clip(v-m, -scale, scale), 3, axis=0)
        return (z-z.mean(0))/z.std(0).clip(1e-6)

    def regress(a, b):
        return np.linalg.solve(a.T@a + 12*np.eye(a.shape[1]), a.T@b)

    def lagged(z):
        ii = np.arange(len(z))
        return np.column_stack([z[(ii+k).clip(0, len(z)-1)] for k in (-5, 0, 5)])

    field = x.copy()
    for col in field.reshape(n, -1).T:
        ok = np.isfinite(col)
        col[:] = np.interp(t, t[ok], col[ok])
    back = features(lab[:, 0])
    trunk = features(field[:, 0])
    share = forces[:, 0]/forces.sum(1) - .5
    decoder = regress(lagged(back), share)
    target = np.c_[back, 3*share]
    master = np.c_[trunk, 3*(lagged(trunk)@decoder)]
    centers = np.arange(90, n-89, 40)
    lags = np.arange(-21, 22)
    # Fit a smooth offset curve, penalizing curvature but allowing a clock skew.
    grid = np.linspace(0, n-1, 1 + n//75)
    knots = np.pad(grid, 3, mode='edge')
    design = BSpline.design_matrix(t, knots, 3).toarray()
    curvature = np.diff(design, 2, axis=0)
    penalty = 1.2e5*(curvature.T@curvature) + 1e-7*np.eye(design.shape[1])

    def offsets(j):
        foot = lagged(features(lab[:, j+1]))
        motion = lagged(features(field[:, j+1]))@regress(foot, target)
        # Sliding lag costs via prefix sums. Clip channel contributions in
        # dropout windows so that a single corrupted channel cannot set phase.
        costs = []
        for lag in lags:
            err = motion[22:-22] - master[22+lag:n-22+lag]
            acc = np.r_[0., np.cumsum(np.minimum(err*err, 4).sum(1))]
            costs.append(acc[centers-22+66]-acc[centers-22-66])
        costs = np.array(costs)
        i = costs.argmin(0).clip(1, len(lags)-2)
        l, m, r = costs[i+np.arange(-1, 2)[:, None], np.arange(len(i))]
        bio = lags[i] + (.5*(l-r)/(l+r-2*m).clip(1e-6)).clip(-1, 1)
        b = np.flatnonzero(np.isfinite(stamps[:, j]))
        y = stamps[b, j]-b
        # Correct any constant phase bias between the two walking conditions.
        residual = y-np.interp(b, centers, bio)
        bias = np.median(residual)
        spread = 1.48*np.median(abs(residual-bias))
        bio += bias*np.clip(spread-1, .15, .85)
        a = design[np.r_[centers, b]]
        obs = np.r_[bio, y]
        init = np.interp(np.r_[centers, b], centers, bio)
        width = np.clip(spread, 1.3, 3.5)
        for step in range(7):
            e = obs-init
            wm = .35/(1+(e[:len(bio)]/2)**2)
            wb = 1/(1+(e[len(bio):]/width)**4)
            at = a.T*np.r_[wm, wb]
            coef = np.linalg.solve(at@a+penalty, at@obs)
            init = a@coef
        z = design@coef
        bounded = np.r_[0., np.cumsum(np.diff(z).clip(-.24, .24))]
        return t + (bounded + np.mean(z-bounded)).clip(-24, 24)

    return np.column_stack([offsets(j) for j in range(2)])


def reconstruct(aligned, prior, lab, forces, lab_prior):
    """Estimate net vertical reaction and support fraction on separate bandwidths."""
    from scipy.ndimage import median_filter, gaussian_filter1d
    from scipy.signal import butter, sosfiltfilt

    def low(x, hz):
        return sosfiltfilt(butter(4, hz, fs=100, output='sos'), x, axis=0)

    def clean(x):
        f = x.reshape(len(x), -1)
        m = median_filter(f, size=(9, 1), mode='nearest')
        lim = 7*np.median(abs(f-m), axis=0) + .50*f.std(0)
        return m + np.clip(f-m, -lim, lim)

    def predict(a, b, y, lags, reg):
        def windows(v):
            t = np.arange(len(v))
            return np.column_stack([v[(t+k).clip(0, len(t)-1)] for k in lags])
        a, b = windows(a), windows(b)
        mu, sd = a.mean(0), a.std(0).clip(1e-5)
        a = (a-mu)/sd
        w = np.linalg.solve(a.T@a + reg*np.eye(a.shape[1]), a.T@(y-y.mean()))
        return y.mean() + (b-mu)/sd@w

    ref = forces.sum(1)
    fraction = forces[:, 0]/ref
    a, b = clean(lab), clean(aligned)
    # Net external force depends on both pelvic and distal segment inertia.
    cols = [0, 1, 2, 8, 14]
    total = predict(low(a[:, cols], 10), low(b[:, cols], 10), ref,
                    range(-4, 5, 2), 4)
    support = predict(low(np.c_[a, lab_prior], 8), low(np.c_[b, prior], 8),
                      fraction, range(-6, 7, 2), 10)
    share = np.clip((support-.012)/.976, 0, 1)
    total = total.clip(.46, 1.64)
    return total[:, None]*np.column_stack([share, 1-share]) - prior
