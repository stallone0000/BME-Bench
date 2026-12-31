    @staticmethod
    def separate(p):
        import numpy as np
        from scipy.sparse import diags
        from scipy.sparse.linalg import spsolve

        g, h, b, y = (p[key]/p['sigma'][:, None] for key in ('G', 'H', 'B', 'eeg'))
        y = y.T[..., None]
        mask = p['valid'].T
        n = len(mask)
        valid = mask.sum(1) >= 9
        valid[[0, -1]] = False

        def fit(d, weights):
            lead = g + d[:, None, None]*h
            a = np.concatenate([lead, np.broadcast_to(b, (n, *b.shape))], axis=2)
            at = a.transpose(0, 2, 1)*weights[:, None, :]
            gram = at @ a
            diag = np.diagonal(gram, axis1=1, axis2=2)
            gram += np.eye(7)*np.where(diag > 0, 1e-7*diag, 1.)[:, None, :]
            z = np.linalg.solve(gram, at @ y)
            return z[:, :4, 0], (y - a @ z)[..., 0]

        # Profile out all three nuisance amplitudes at each grid point.
        costs, information = [], []
        grid = np.linspace(-1., 1., 21)
        for value in grid:
            w, residual = fit(np.full(n, value), mask)
            costs.append((mask * residual**2).sum(1))
            information.append((mask * (w @ h.T)**2).sum(1))
        best = np.argmin(costs, axis=0)
        weight = valid*np.asarray(information)[best, np.arange(n)]
        d2 = diags([1., -2., 1.], [0, 1, 2], shape=(n-2, n))
        d = np.zeros(n)
        if np.count_nonzero(weight) >= 2:
            weight = weight / weight.mean()
            matrix = diags(weight) + 24.**4*(d2.T @ d2)
            d = spsolve(matrix.tocsc(), weight*grid[best]).clip(-1., 1.)

        weights = mask
        for cutoff in (7., 5., 4., 4.):
            w, residual = fit(d, weights)
            weights = mask / (1. + (residual/cutoff)**4)
        w[~valid] = 0.
        return w.T.clip(-4., 4.), d
