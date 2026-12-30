    def encode_views(self, spec, views):
        # Preserve a quadratic log likelihood on the source amplitudes per
        # acquisition hypothesis, integrating the shared artifact only once.
        B, U = spec['B'], spec['basis']
        d, r = B.shape[-1], spec['artifact'].shape[-1]
        out = np.zeros((len(views), 512))
        tri = np.tril_indices(d)
        width = len(tri[0]) + d + 1
        signal = np.einsum('ckd,kt->ctd', B, U)
        for j, mask in enumerate(spec['masks']):
            rows = np.flatnonzero(spec['pattern'] == j)
            if not len(rows):
                continue
            v, c, i = np.nonzero(mask)
            # Innovations between retained observations of each electrode.
            gap = i - np.roll(i, 1)
            first = (v != np.roll(v, 1)) | (c != np.roll(c, 1))
            first[0] = True
            rho = spec['rho'][v, c]
            a = np.where(first, 0., rho ** np.maximum(1, gap))
            scale = 1 / (spec['sigma'][v, c] * np.sqrt(1 - a*a))

            def white(y):
                return (y - a[:, None]*np.roll(y, 1, axis=0))*scale[:, None]

            data = white(views[rows][:, v, c, i].T)
            nuisance = white(spec['artifact'][v, c, i])
            for h, mix in enumerate(spec['mix']):
                design = mix @ signal.reshape(len(B), -1)
                design = design.reshape(len(mix), len(B), 200, d)
                k = i - spec['delay'][h, v]
                X = design[v, c, np.clip(k, 0, 199)]
                X *= ((k >= 0) & (k < 200))[:, None] * spec['gain'][v, None]
                X = white(X)
                F = nuisance @ spec['color'][h]
                L = np.linalg.cholesky(np.eye(r) + F.T @ F)
                T = np.linalg.solve(L, F.T @ X)
                u = np.linalg.solve(L, F.T @ data)
                prec = X.T @ X - T.T @ T
                vec = X.T @ data - T.T @ u
                mass = .5*(u*u).sum(0) - np.log(L.diagonal()).sum()
                offset = h*width
                out[rows, offset:offset+width] = np.column_stack((
                    np.broadcast_to(prec[tri], (len(rows), len(tri[0]))),
                    vec.T, mass))
        return out
