    @staticmethod
    def align(p, w, d):
        import numpy as np
        from scipy.signal import find_peaks

        n = len(d)
        # Zero-pad far enough for exact linear convolution. The circular
        # embedding bounds the norm of the cropped causal operator.
        h = p['h']
        size = 1 << (n + h.shape[1] - 2).bit_length()
        gain = np.abs(np.fft.rfft(h, size)).max(axis=1, keepdims=True)
        gain = np.where(gain > 0, gain, 1.)
        h, w = h / gain, w / gain
        a, b, c = np.maximum(d, 0), 1-abs(d), np.maximum(-d, 0)
        for coeff in (a, b, c):
            coeff[[0, -1]] = 0.

        def forward(x):
            u = np.array([np.convolve(row, filt)[:n] for row, filt in zip(x, h)])
            return a*np.roll(u, 1, 1) + b*u + c*np.roll(u, -1, 1)

        def adjoint(y):
            r = np.roll(a*y, -1, 1) + b*y + np.roll(c*y, 1, 1)
            return np.array([np.convolve(row[::-1], filt)[:n][::-1]
                             for row, filt in zip(r, h)])

        # Predicted noise of the demixed bands in normalized FIR units.
        # Include the interference columns when estimating amplification.
        field = np.column_stack((p['G'], p['B'])) / p['sigma'][:, None]
        noise = np.linalg.norm(np.linalg.pinv(field)[:4], axis=1) / gain[:, 0]
        typical = np.clip(np.median(noise), .003, .03)
        curvature = .004*(typical/.008)**2
        ridge, sparsity = .00012, .00014
        # The warp has row sums <= 1. Its largest column sum bounds
        # its squared spectral norm. ||D2|| <= 4, with no circular joins.
        warp_bound = (np.roll(a, -1) + b + np.roll(c, 1)).max()
        step = 1 / (warp_bound + 16*curvature + ridge)
        x = y = np.zeros_like(w)
        for it in range(180):
            bend = curvature * np.diff(y, 2, axis=1)
            grad = adjoint(forward(y)-w) + ridge*y + sparsity
            grad[:, :-2] += bend
            grad[:, 1:-1] -= 2*bend
            grad[:, 2:] += bend
            prev, x = x, (y-step*grad).clip(0, 1.3)
            y = x + (x-prev)*(it/(it+3))

        # Refine shared centers and separate rise and decay times. Fit
        # amplitudes per band, with only a soft prior on articulation.
        from scipy.sparse import coo_matrix, diags
        from scipy.sparse.linalg import spsolve
        from scipy.ndimage import maximum_filter1d

        centers = find_peaks(np.linalg.norm(x, axis=0), height=.32,
                             prominence=.055, distance=4)[0]
        k = len(centers)
        if not k:
            return x
        offsets = np.arange(-10, 25)
        grid = centers[:, None] + offsets
        valid = (grid >= 0) & (grid < n)
        idx = grid.clip(0, n-1)
        taps = offsets[:, None] - offsets[None, :]
        filters = []
        for lag in (-1, 0, 1):
            q = taps + lag
            filters.append(h[:, q.clip(0, h.shape[1]-1)] * ((q >= 0) & (q < h.shape[1])))

        amps = x[:, centers].T.copy()
        shift = np.zeros(k)
        rise, fall = np.full(k, 1.55), np.full(k, 2.2)
        patterns = p['vowels']
        rays = patterns / np.maximum(np.linalg.norm(patterns, axis=1, keepdims=True), 1e-12)

        def pulses():
            u = offsets - shift[:, None]
            width = np.where(u < 0, rise[:, None], fall[:, None])
            profile = np.exp(-.5*(u/width)**2) * valid
            return u, width, profile

        def scatter(values):
            return np.array([np.bincount(idx.ravel(), weights=row.ravel(), minlength=n)
                             for row in values.transpose(1, 0, 2)])

        # Each row of a local response has four active derivatives.
        rows = idx[:, None, :] + n*np.arange(4)[None, :, None]
        cols = np.column_stack((np.arange(4), np.tile([4, 5, 6], (4, 1))))
        cols = 7*np.arange(k)[:, None, None, None] + cols[None, :, None, :]
        coords = tuple(v.ravel() for v in np.broadcast_arrays(rows[..., None], cols))
        for it in range(7):
            u, width, profile = pulses()
            dc = profile*u/width**2
            dw = dc*u/width
            basis = np.stack((profile, dc, dw*(u < 0), dw*(u >= 0)), axis=1)
            flat = basis.reshape(4*k, -1).T.copy()
            deriv = sum((filt @ flat).reshape(4, len(offsets), k, 4).transpose(2, 0, 1, 3)
                        * coeff[idx][:, None, :, None]
                        for filt, coeff in zip(filters, (a, b, c)))
            pred = scatter(deriv[..., 0]*amps[:, :, None])
            deriv[..., 1:] *= amps[:, :, None, None]
            jac = coo_matrix((deriv.ravel(), coords), shape=(4*n, 7*k)).tocsr()
            jac.eliminate_zeros()
            grad = (jac.T @ (w-pred).ravel()).reshape(k, 7)
            damping = np.full_like(grad, .012 if it < 2 else .001)
            damping[:, 5:] += .003
            grad[:, 5] += .003*(1.55-rise)
            grad[:, 6] += .003*(2.2-fall)
            if it >= 2:
                ray = rays[np.argmax(amps @ rays.T, axis=1)]
                target = ray*(amps*ray).sum(1, keepdims=True)
                diff = target-amps
                precision = .00025/(.0008 + (.08*target)**2 + diff**2)
                grad[:, :4] += precision*diff
                damping[:, :4] += precision
            normal = jac.T @ jac + diags(damping.ravel())
            delta = spsolve(normal, grad.ravel(), permc_spec="NATURAL").reshape(k, 7)
            amps = (amps+delta[:, :4]).clip(0, 1.3)
            shift = (shift+delta[:, 4].clip(-.65, .65)).clip(-2., 2.)
            rise = (rise+delta[:, 5].clip(-.5, .5)).clip(.8, 2.5)
            fall = (fall+delta[:, 6].clip(-.5, .5)).clip(1.1, 3.4)

        estimate = scatter(amps[:, :, None]*pulses()[2][:, None, :]).clip(0, 1.3)
        # Fall back locally for overlapping or atypical peaks. Inspect
        # delayed residuals without joining the ends of the recording.
        err = np.linalg.norm(forward(estimate)-w, axis=0)
        worst = maximum_filter1d(err, 11, origin=-4, mode='constant')
        mix = ((worst/typical-5)/10).clip(.06, 1.)
        return (mix*x + (1-mix)*estimate).clip(0, 1.3)
