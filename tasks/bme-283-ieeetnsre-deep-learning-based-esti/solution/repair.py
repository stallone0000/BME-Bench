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
    penalty = 2.5e5*(curvature.T@curvature) + 1e-7*np.eye(design.shape[1])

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
        bias = 0.
        for _ in range(6):
            weights = 1/(1+((residual-bias)/1.7)**4)
            bias = (weights@residual)/(weights.sum()+2)
        bio += bias
        # Estimate jitter from short-term differences. Long episodes of
        # coherent bias must not increase the tolerance for outliers.
        jitter = np.median(abs(np.diff(y)))/.95
        a = design[np.r_[centers, b]]
        obs = np.r_[bio, y]
        init = np.interp(np.r_[centers, b], centers, bio)
        width = np.clip(1.7*jitter, 1.25, 3.0)
        for _ in range(7):
            e = obs-init
            wm = .55/(1+(e[:len(bio)]/2)**2)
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
    # Evaluate broadband noise relative to the calibration motion. When
    # noise dominates, rely more on lateral motion and the sequence prior.
    g = a[:, 3:6]
    noise = np.median((g-low(g, 15)).std(0)/g.std(0).clip(1e-6))
    noisy = np.clip((noise-.05)/.1, 0, 1)
    if noisy > 0:
        lateral = [1, 3, 5]
        pelvis = predict(low(a[:, lateral], 7), low(b[:, lateral], 7),
                         fraction, range(-12, 13, 2), 2)
        neural = prior[:, 0]/prior.sum(1).clip(.5)
        support += noisy*(.77*pelvis + .23*neural - support)

    def events(v):
        z = gaussian_filter1d(v, 2)
        k = np.flatnonzero(np.diff(z > .5))
        return k + (.5-z[k])/(z[k+1]-z[k]), np.sign(z[k+1]-z[k])

    def transfer(v, ref_v):
        # Estimate transition profiles independently in each direction.
        # Fit timing and dilation per event with robust local regression.
        p, direction = events(ref_v)
        c, sign = events(v)
        if min(len(p), len(c)) < 4:
            return v.clip(0, 1)
        radius = max(3, int(.40*np.median(np.diff(p))))
        u = np.arange(-radius, radius+1)
        obs = np.interp(p[:, None]+u, np.arange(len(ref_v)), ref_v)
        fitted = v.clip(0, 1)
        t = np.arange(len(v))
        if noisy > 0:
            # Fit a finite impulse response from support fraction to lateral
            # acceleration, roll and yaw. Forward residuals retain sharp
            # transfers when an inverse regression would smear them.
            half = max(5, radius//2)
            window = 2*half+1
            X = np.lib.stride_tricks.sliding_window_view(ref_v, window)
            target = a[half:-half, lateral]
            f = X-X.mean(0)
            response = np.linalg.solve(f.T@f + .08*np.eye(window), f.T@(target-target.mean(0)))
            bias = target.mean(0)-X.mean(0)@response
            std = (target-X@response).std(0).clip(.001)
            H = np.zeros((len(u)+2*half, len(u), len(lateral)))
            for row in range(len(u)):
                H[row:row+window, row] = response/std
            H = H.reshape(len(H), -1)
            ext = np.arange(-half, len(u)+half)
        # Midpoints partition overlapping windows, with earlier event on ties.
        nearest = np.searchsorted(.5*(c[1:]+c[:-1]), t)
        for s in [-1, 1]:
            curve = np.mean(obs[direction == s], axis=0)
            derivative = np.gradient(curve)
            mid = c[sign == s, None]
            positions = np.rint(mid).astype(int)+u
            valid = (positions >= 0) & (positions < len(v))
            idx = positions.clip(0, len(v)-1)
            owned = (c[nearest[idx]] == mid) & valid
            dx = positions-mid
            rate = np.ones_like(mid)
            offset = np.zeros_like(mid)
            if noisy > 0:
                measured = ((b[idx][:, :, lateral]-bias)/std).reshape(len(mid), -1)
                mask = np.repeat(valid, len(lateral), axis=1)
                external = dx[:, :1]+ext
            for _ in range(7):
                loc = dx*rate+offset
                e = v[idx]-np.interp(loc, u, curve)
                h = np.interp(loc, u, derivative, left=0, right=0)
                w = valid/(1+(e/.1)**2)
                j = np.stack([h, dx*h], axis=1)
                jt = j*w[:, None]
                gram = jt@j.transpose(0, 2, 1)
                rhs = jt@e[..., None]
                if noisy > 0:
                    pt = external*rate+offset
                    predicted = np.interp(pt, u, curve)@H
                    res = measured-predicted
                    gradient = np.interp(pt, u, derivative, left=0, right=0)
                    jac = np.stack([gradient@H, (external*gradient)@H], axis=1)
                    wt = mask/(1+(res/3)**2)
                    jw = jac*wt[:, None, :]
                    gram += noisy*.025*(jw@jac.transpose(0, 2, 1))
                    rhs += noisy*.025*(jw@res[..., None])
                step = np.linalg.solve(gram+np.diag([.001, .01]), rhs)
                offset += step[:, 0]
                rate = (rate+step[:, 1]).clip(.4, 2.5)
            y = np.interp(dx*rate+offset, u, curve)
            fitted[idx[owned]] = y[owned]
        stable = (abs(t-c[nearest]) > radius) & (t>=c[0]) & (t<=c[-1])
        fitted[stable] = np.rint(fitted[stable])
        return fitted

    share = transfer(support, fraction)
    share += .15*(1-noisy)*(np.clip(support, 0, 1)-share)
    if noisy > 0:
        # Elastic mounts contaminate the vertical acceleration. Register
        # lab and field strides at both weight transfers, keeping laterality.
        def phase(v):
            c, s = events(v)
            if len(c)<4:
                return None
            period = np.median(np.diff(c))
            p = np.interp(np.arange(len(v)), np.r_[c[0]-period, c, c[-1]+period],
                          np.arange(-1, len(c)+1))
            return (p + (s[0]<0)) % 2

        lp, fp = phase(fraction), phase(share)
        if lp is not None and fp is not None:
            bins = np.arange(0, 2, .01)
            # Kernel regression of load on full stride phase.
            k = np.rint(lp*len(bins)/2).astype(int) % len(bins)
            def smooth(y):
                hist = np.bincount(k, weights=y, minlength=len(bins))
                return gaussian_filter1d(hist, 2., mode='wrap')
            curve = smooth(ref-1)/smooth(np.ones_like(ref)).clip(.01)
            shape = np.interp(fp, bins, curve, period=2)
            # Re-estimate amplitude and phase continuously from three-site
            # inertial measurements. Shrink residuals by their local variance.
            basis = np.c_[shape, np.gradient(shape)]
            def avg(x):
                return gaussian_filter1d(x, 18, axis=0)
            gram = avg(basis[:, :, None]*basis[:, None, :])
            rhs = avg((total-1)[:, None]*basis)
            coeff = np.linalg.solve(gram+np.diag([.00003, .00012]), rhs[..., None])
            fit = 1+(basis*coeff[..., 0]).sum(1)
            diff = total-fit
            # Preserve slow changes in baseline load. Trust the registered
            # response only where residual energy is mainly high frequency.
            slow = gaussian_filter1d(diff, 15)
            fast = diff-slow
            power = avg(fast**2)
            weight = power/(power+avg(slow**2)+.0001)
            total -= noisy*weight*fast
    total = total.clip(.46, 1.64)
    return total[:, None]*np.column_stack([share, 1-share]) - prior
