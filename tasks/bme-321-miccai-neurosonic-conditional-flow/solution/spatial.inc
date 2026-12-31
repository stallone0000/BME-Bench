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

        def normal(a, weights):
            at = a.transpose(0, 2, 1) * weights[:, None, :]
            gram = at @ a
            diag = np.diagonal(gram, axis1=1, axis2=2)
            # Relative Tikhonov damping also accommodates missing columns.
            gram += np.eye(a.shape[-1]) * np.where(diag > 0, diag * 1e-7, 1)[:, None]
            return gram, at

        def trim(a):
            # A high-leverage contact can mask its own transient in an
            # ordinary residual. Remove the largest studentized outlier
            # and refit just the affected frames before testing again.
            good = mask.copy()
            rows = np.arange(n)
            for _ in range(8):
                ar = a[rows]
                gram, at = normal(ar, good[rows])
                inverse = np.linalg.solve(gram, at)
                leverage = (ar * inverse.transpose(0, 2, 1)).sum(2)
                r = y[rows] - ar @ (inverse @ y[rows])
                score = abs(r[..., 0])*good[rows] / np.sqrt(np.maximum(1-leverage, 1e-6))
                worst = score.argmax(1)
                reject = (score.max(1) > 4.8) & (good[rows].sum(1) > a.shape[2]+1)
                rows = rows[reject]
                if not len(rows):
                    break
                good[rows, worst[reject]] = False
            return good

        def regress(a, weights, cutoffs):
            for cutoff in cutoffs:
                gram, at = normal(a, weights)
                z = np.linalg.solve(gram, at @ y)
                residual = y - a @ z
                fitted = weights
                weights = mask / (1 + (residual[..., 0] / cutoff)**4)
            return z, weights, residual, gram, at, fitted

        def smooth(power, rhs, bandwidth=26.):
            # Natural end conditions from the actual second differences.
            # Normalizing both sides preserves the fit under gain changes.
            if np.count_nonzero(power) < 2:
                return np.full(n, rhs.sum() / power.sum() if power.any() else 0.).clip(-1, 1)
            scale = power.mean()
            ab = np.zeros((4, n))
            ab[0] = power / scale
            # For fast drift, penalize changes in curvature too. This
            # preserves turns near boundaries where support is one-sided.
            mix = .95*np.clip((45-bandwidth)/20, 0., 1.)
            for stencil, penalty in [([1,-2,1], (1-mix)*bandwidth**4),
                                     ([-1,3,-3,1], mix*(1.38*bandwidth)**6)]:
                count = n - len(stencil) + 1
                for i, u in enumerate(stencil):
                    for j, v in enumerate(stencil[i:]):
                        ab[j, i:i+count] += penalty*u*v
            return solveh_banded(ab, rhs / scale, lower=True).clip(-1, 1)

        # The expanded regression gives initial estimates of w and d*w.
        design = np.column_stack((g, h, b))[None]
        z, weights, *_ = regress(design, mask, (7, 5, 4, 4, 4))
        u, v = z[:, :4, 0], z[:, 4:8, 0]
        sensitivity = np.linalg.norm(h, axis=0)
        u, v = u*sensitivity, v*sensitivity
        strength = (u*u).sum(1)
        keep = (strength < 16 * strength.mean()) & (mask.sum(1) > 11)
        d = smooth(strength * keep, (u*v).sum(1) * keep)

        for iteration in range(4):
            lead = g + d[:, None, None]*h
            design = np.concatenate((lead, np.broadcast_to(b, (n, *b.shape))), axis=2)
            if iteration == 1:
                # Compare two initializations under the same bounded loss.
                # Concurrent pops can mislead either greedy deletion or IRLS.
                def candidate(start):
                    _, updated, err, *_ = regress(design, start, (5, 4, 4))
                    cost = (mask * np.minimum(err[..., 0]**2, 25.)).sum(1)
                    return updated, cost

                old, cost = candidate(weights)
                new, trial = candidate(trim(design))
                weights = np.where((trial < cost)[:, None], new, old)
            z, weights, residual, gram, at, fitted = regress(design, weights, (5, 4, 4))
            w = z[:, :4, 0].T
            if iteration == 3:
                break
            # Project away the fitted subspace before measuring drift
            # information. The spline bridges frames with weak responses.
            j = (h @ w).T[..., None]
            j -= design @ np.linalg.solve(gram, at @ j)
            j = j[..., 0]
            information = fitted * j
            power = (information * j).sum(1)
            score = (information * residual[..., 0]).sum(1)
            reliable = (power < 25 * power.mean()) & (mask.sum(1) > 7)
            reliable[[0, -1]] = False
            rhs = (power*d + score) * reliable
            power *= reliable
            d = smooth(power, rhs)
            # Estimate motion curvature at a coarser scale than the
            # pilot spline. Allow longer pooling for slowly changing fits.
            lag = min(120, n//4)
            change = d[2*lag:] - 2*d[lag:-lag] + d[:-2*lag]
            roughness = np.sqrt(np.mean(change**2))
            span = np.clip(5.8 / (.022 + roughness), 25, 68)
            d = smooth(power, rhs, span)

        w[:, [0, -1]] = 0
        return np.clip(w, -4., 4.).astype(np.float64), d.astype(np.float64)
