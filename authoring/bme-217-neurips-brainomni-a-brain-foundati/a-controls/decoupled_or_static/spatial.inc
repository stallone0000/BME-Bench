    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct
        from scipy.sparse.linalg import LinearOperator, cg

        # Keep the observation operator independent of packet reception. An
        # erased sample can still contribute to a later, delivered measurement.
        rows = p['valid'].any(axis=1)
        x, L, kind, valid, lag, tap, sigma = (
            p[key][rows] for key in ('x', 'L', 'kind', 'valid', 'lag', 'tap', 'sigma'))
        n, T = x.shape
        group = np.eye(3)[kind].T
        tap = tap[:, None]
        times = np.maximum(0, np.arange(T) - lag[:, None])
        index = (times + T*np.arange(n)[:, None]).ravel()
        bands = np.flatnonzero(p['psd'].any(axis=0))
        root = np.sqrt(p['psd'][:, bands]).T.copy()
        shape = (root.size, root.size)

        def currents(u):
            coeff = np.zeros_like(p['psd'])
            coeff[:, bands] = (root * u.reshape(root.shape)).T
            return idct(coeff, norm='ortho')

        def observe(u):
            y = L @ currents(u)
            return (1-tap)*y + tap*y.ravel()[index].reshape(x.shape)

        def adjoint(r):
            # Accumulate every clamped delay at t=0.
            back = np.bincount(index, (tap*r).ravel(), minlength=x.size)
            y = L.T @ ((1-tap)*r + back.reshape(x.shape))
            return (root*dct(y, norm='ortho')[:, bands].T).ravel()

        # Initial block scales from reference-removed high-pass innovations.
        # Second differences have noise gain sqrt(6) and suppress slow fields.
        centered = x.copy()
        for mask in group.astype(bool):
            if mask.any():
                data = np.ma.array(x[mask], mask=~valid[mask])
                centered[mask] -= np.ma.median(data, axis=0).filled(0)
        diff = np.diff(centered.reshape(n, -1, 16), n=2, axis=-1)
        noise = sigma[:, None]**2
        delivered = valid[:, ::16]
        precision = 1 / np.maximum(noise, np.mean(diff**2, axis=-1)/6)
        omega = np.pi * bands / T
        response = 1 - 2*tap*(1-tap)*(1-np.cos(lag[:, None]*omega))
        outer = (L[:, :, None]*L[:, None, :]).reshape(n, -1)
        u = np.zeros(root.size)

        # A discrete mixture integrates the extra contact variance. Use a
        # continuous scale warm-up before deciding which blocks are clean.
        tau = np.r_[0., np.linspace(.5, 2., 16)]
        inv = 1 / (noise[:, :, None] + tau**2)
        prior = np.r_[.7, np.full(16, .3/16)]
        for step, iterations in enumerate((32, 40, 55, 70, 100, 140)):
            weights = np.repeat(delivered * precision, 16, axis=1)
            denom = group @ weights
            denom[denom == 0] = 1

            def project(y):
                return y - ((group @ (weights*y))/denom)[kind]

            def normal(v):
                return v + adjoint(weights*project(observe(v)))

            # Stationary approximation only for preconditioning. The solve
            # retains the mask, the exact time boundary and all references.
            spectrum = response * weights.mean(axis=1, keepdims=True)
            gram = (spectrum.T @ outer).reshape(-1, L.shape[1], L.shape[1])
            gram *= root[:, :, None]*root[:, None, :]
            blocks = np.linalg.inv(gram + np.eye(L.shape[1]))

            def precondition(v):
                return np.einsum('kij,kj->ki', blocks, v.reshape(root.shape)).ravel()

            A = LinearOperator(shape, matvec=normal, dtype=float)
            M = LinearOperator(shape, matvec=precondition, dtype=float)
            u, _ = cg(A, adjoint(weights*project(x)), x0=u, M=M,
                      maxiter=iterations, rtol=1e-7 if step == 5 else 1e-5)
            if step == 5:
                break
            residual = project(x-observe(u)).reshape(n, -1, 16)
            ss = np.sum(residual**2, axis=-1)
            if step < 2:
                precision = 1 / np.maximum(noise, ss/16)
            else:
                # Gaussian log likelihood for all 16 observations together.
                logp = np.log(prior) + 8*np.log(inv) - .5*ss[:, :, None]*inv
                post = np.exp(logp-logp.max(axis=-1, keepdims=True))
                post /= post.sum(axis=-1, keepdims=True)
                precision = (post*inv).sum(axis=-1)
        return np.clip(currents(u), -10., 10.)
