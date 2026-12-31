def gain_fit(raw, signal, valid, x, noise):
    """Profile a rectangular motion event against the affine receiver field."""
    from scipy.ndimage import median_filter, uniform_filter1d

    v = len(x)
    X = x[:, None, None]
    rows = np.arange(v+1)[:, None, None]
    z = raw - signal

    # A local reference rejects isolated impulses without treating a large
    # coherent offset as thermal noise. Impute gaps only for this pilot.
    def local(a):
        return uniform_filter1d(a, 7, axis=0, mode="reflect")

    ratio = z / np.maximum(signal, 1e-8)
    pilot = np.where(valid, ratio, local(valid*ratio)/local(valid.astype(float)).clip(1e-8))
    pilot = median_filter(pilot, size=(7, 1, 1))
    weights = valid * np.minimum(1., 4*noise / np.maximum(abs(z-signal*pilot), 1e-12))**2
    box = np.zeros_like(raw)

    def prefix(a):
        return np.concatenate((np.zeros_like(a[:1]), np.cumsum(a, axis=0)))

    for iteration in range(4):
        sw = weights * signal**2
        sy = weights * signal * z
        a = sw.sum(0) + 1e-10
        b = (sw*X).sum(0)
        c = (sw*X*X).sum(0) + 1e-10
        det = a*c - b*b

        def affine(u, h):
            return (c*u-b*h)/det, (a*h-b*u)/det

        g0, g1 = affine(sy.sum(0), (sy*X).sum(0))
        if iteration == 0:
            # Eliminate both affine coefficients from the normal equations.
            # Prefix sums give the exact weighted improvement for each
            # interval on a coarse mesh, including intervals at either end.
            mesh = np.unique(np.r_[np.arange(0, v, max(1, v//64)), v])
            mass, moment, contrast = [prefix(s)[mesh] for s in
                                     (sw, sw*X, sy-sw*(g0+X*g1))]
            best = np.zeros_like(a)
            left = right = np.zeros_like(a, dtype=int)
            for width in range(1, len(mesh)-1):
                j, k, r = (p[width:]-p[:-width] for p in (mass, moment, contrast))
                h0, h1 = affine(j, k)
                support = j-j*h0-k*h1
                improvement = r*r / support.clip(1e-10)
                index = improvement.argmax(0)
                value = np.take_along_axis(improvement, index[None], 0)[0]
                better = value > best
                left = np.where(better, mesh[index], left)
                right = np.where(better, mesh[index+width], right)
                best = np.maximum(best, value)
            box = (rows[:-1] >= left) & (rows[:-1] < right)

        j = (sw*box).sum(0)
        k = (sw*box*X).sum(0)
        h0, h1 = affine(j, k)
        support = (j-j*h0-k*h1).clip(1e-10)
        contrast = (sy*box).sum(0)-j*g0-k*g1
        amp = np.where(abs(contrast) > 4.8*noise*np.sqrt(support), contrast/support, 0.)
        intercept, slope = g0-h0*amp, g1-h1*amp
        intercept -= intercept.mean(0)
        slope -= slope.mean(0)
        base = intercept + X*slope
        residual = z-signal*base
        shift = signal*amp
        if iteration < 2:
            # Refine each edge at voxel resolution. The likelihood ratio
            # uses signal units on both sides and bounded influence for spikes.
            def loss(error):
                return np.minimum(error**2, (5*noise)**2)

            cost = prefix(valid*(loss(residual)-loss(residual-shift)))
            mid = (left+right)//2
            lo = np.where(rows <= mid, cost, np.inf)
            hi = np.where(rows > mid, cost, -np.inf)
            # Center ties in unobserved gaps.
            left = (lo.argmin(0)+v-lo[::-1].argmin(0))//2
            right = (hi.argmax(0)+v-hi[::-1].argmax(0))//2
            box = (rows[:-1] >= left) & (rows[:-1] < right)
        err = residual - shift*box
        weights = valid * np.minimum(1., 2.5*noise/np.maximum(abs(err), 1e-12))**2
    return (1+base+amp*box).clip(.45, 1.55)


