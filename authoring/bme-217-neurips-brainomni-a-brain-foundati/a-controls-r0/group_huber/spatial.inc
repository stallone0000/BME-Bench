    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct
        from scipy.sparse.linalg import cg, LinearOperator

        x, L, kind = p['x'], p['L'], p['kind']
        n, length = x.shape
        group = np.eye(3)[kind].T
        tap = p['tap'][:, None]
        ix = np.arange(n)[:, None] * length + np.maximum(
            0, np.arange(length) - p['lag'][:, None])
        psd = p['psd']
        active = psd > 0
        power = psd[active]

        def signal(v):
            a = np.zeros_like(psd)
            a[active] = v
            return idct(a, norm='ortho')

        def observe(v):
            y = L @ signal(v)
            return (1-tap)*y + tap*y.ravel()[ix]

        def adjoint(r):
            echo = np.bincount(ix.ravel(), (r*tap).ravel(), minlength=x.size)
            return dct(L.T @ ((1-tap)*r + echo.reshape(x.shape)), norm='ortho')[active]

        # Project away the three unrestricted reference waveforms in the
        # current noise metric. Retain the transpose of the clamped first tap.
        s = p['sigma'][:, None]
        weights = p['valid'] / s**2
        v = np.zeros_like(power)
        for step in range(6):
            denom = np.maximum(group @ weights, 1e-15)

            def remove(y):
                return y - ((group @ (weights*y))/denom)[kind]

            def normal(z):
                return adjoint(weights*remove(observe(z))) + z/power

            # Stationary diagonal approximation in cosine coordinates.
            freq = np.pi*np.arange(length)/length
            transfer = 1 - 2*tap*(1-tap)*(1-np.cos(p['lag'][:,None]*freq))
            diag = 1/power + ((L.T**2) @ (weights.mean(1)[:,None]*transfer))[active]
            A = LinearOperator((len(v), len(v)), matvec=normal, dtype=float)
            M = LinearOperator(A.shape, matvec=lambda u: u/diag, dtype=float)
            v, _ = cg(A, adjoint(weights*remove(x)), x0=v, M=M, maxiter=65, rtol=1e-6)
            residual = remove(x-observe(v))
            rms = np.sqrt(np.mean(residual.reshape(n,-1,16)**2, axis=-1))
            factor = np.minimum(1., 1.25*s/np.maximum(rms, 1e-9)).repeat(16, 1)
            weights = p["valid"] * factor / s**2
        return signal(v)
