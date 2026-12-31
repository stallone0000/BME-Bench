    @staticmethod
    def separate(p):
        import numpy as np
        from scipy.linalg import solveh_banded

        # Work in electrode noise units. Keep nuisance coefficients free at
        # every frame, including during bursts and partial contact loss.
        g, h, b, y = (p[key] / p['sigma'][:, None] for key in ('G', 'H', 'B', 'eeg'))
        y = y.T[..., None]
        mask = p['valid'].T
        n = len(mask)

        def regress(a, weights, cutoffs):
            for cutoff in cutoffs:
                at = a.transpose(0, 2, 1) * weights[:, None, :]
                gram = at @ a
                diag = np.diagonal(gram, axis1=1, axis2=2)
                # Relative Tikhonov damping also accommodates missing columns.
                gram += np.eye(a.shape[-1]) * np.where(diag > 0, diag * 1e-7, 1)[:, None]
                z = np.linalg.solve(gram, at @ y)
                residual = y - a @ z
                weights = mask / (1 + (residual[..., 0] / cutoff)**4)
            return z, weights, residual, gram, at

        def smooth(power, rhs):
            # Natural end conditions from the actual second differences.
            # Normalizing both sides preserves the fit under gain changes.
            if np.count_nonzero(power) < 2:
                return np.full(n, rhs.sum() / power.sum() if power.any() else 0.)
            scale = power.mean()
            lam = 26.**4
            ab = np.zeros((3, n))
            ab[0] = power / scale
            for lag, factor in enumerate((1, 4, 1)):
                ab[0, lag:lag+n-2] += factor * lam
            ab[1, :n-2] = -2 * lam
            ab[1, 1:n-1] -= 2 * lam
            ab[2, :n-2] = lam
            return solveh_banded(ab, rhs / scale, lower=True).clip(-1, 1)

        # The expanded regression gives initial estimates of w and d*w.
        design = np.column_stack((g, h, b))[None]
        z, weights, *_ = regress(design, mask, (7, 5, 4, 4, 4))
        u, v = z[:, :4, 0], z[:, 4:8, 0]
        strength = (u*u).sum(1)
        keep = (strength < 16 * strength.mean()) & (mask.sum(1) > 11)
        d = smooth(strength * keep, (u*v).sum(1) * keep)

        for iteration in range(4):
            lead = g + d[:, None, None]*h
            design = np.concatenate((lead, np.broadcast_to(b, (n, *b.shape))), axis=2)
            z, weights, residual, gram, at = regress(design, weights, (5, 4, 4))
            w = z[:, :4, 0].T
            if iteration == 3:
                break
            # Project away the fitted subspace before measuring drift
            # information. Low-information pauses contribute little curvature.
            j = (h @ w).T[..., None]
            j -= design @ np.linalg.solve(gram, at @ j)
            j = j[..., 0]
            power = (weights * j**2).sum(1)
            score = (weights * j * residual[..., 0]).sum(1)
            reliable = (power < 25 * power.mean()) & (mask.sum(1) > 7)
            reliable[[0, -1]] = False
            d = smooth(power * reliable, (power*d + score) * reliable)

        w[:, [0, -1]] = 0
        return np.clip(w, -4., 4.).astype(np.float64), d.astype(np.float64)
