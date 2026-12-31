    def pack(self, p, z):
        import numpy as np

        L = p['L']
        gram = L.T @ L
        energy = gram.diagonal()
        S, T = z.shape
        rate = int(p['budget'])
        alpha = .18
        # Each optional byte halves the signed grid spacing.
        width = np.array([1.6, .8, .4])
        stages = np.arange(4)
        rows, packets = np.indices((S, T//8))

        def allocate(cost):
            # Multiple-choice knapsack. All packets draw from one pool,
            # including during repricing. An unused byte costs nothing.
            dp = np.zeros(rate+1)
            trace = np.empty((cost.size//3, rate+1), np.uint8)
            trial = np.empty((3, rate+1))
            for row, (a, b, c) in zip(trace, cost.reshape(-1, 3)):
                trial[0] = dp + a
                trial[1, 0] = np.inf
                trial[2, :2] = np.inf
                trial[1, 1:] = dp[:-1] + b
                trial[2, 2:] = dp[:-2] + c
                row[:] = trial.argmin(axis=0)
                dp = trial.min(axis=0)
            left = rate
            picks = np.empty(len(trace), dtype=int)
            for i in range(len(trace)-1, -1, -1):
                picks[i] = trace[i, left]
                left -= picks[i]
            return picks.reshape(rows.shape)

        def quantize(x, spacing):
            limit = 3.2 - .5*spacing
            return np.clip((np.floor(x/spacing)+.5)*spacing, -limit, limit)

        # Start at the installed Euclidean residual encoder's prefixes.
        codes = self.encode(torch.from_numpy(z).reshape(S, -1, 8)).numpy()
        prefixes = np.where(stages < np.arange(2, 5)[:, None],
                            codes[:, :, None], -1)
        options = self.decode(torch.from_numpy(prefixes)).numpy().reshape(S, -1, 3, 8)
        target = z.reshape(S, -1, 1, 8)
        error = options - target
        cost = (error**2).sum(-1) + alpha*(np.diff(error, axis=-1)**2).sum(-1)
        depth = allocate(energy[:, None, None]*cost)
        q = options[rows, packets, depth].reshape(S, T).astype(float)

        # Complete the square for one source using the full field Gram.
        cross = gram / np.maximum(energy[:, None], 1e-15) - np.eye(S)
        order = np.argsort(energy)
        upper = np.linalg.cholesky(gram[order][:, order] + 1e-12*np.eye(S)).T
        for sweep in range(3):
            # At fixed rate, solve spatial lattice problems conditioned on the
            # neighboring time samples. Cholesky rows give incremental squared
            # field costs. Keep several possible roundings for correlated sources.
            step = width[depth].repeat(8, axis=1)
            for parity in (0, 1):
                t = np.arange(parity, T, 2)
                left, right = t[t > 0], t[t < T-1]
                neighbor = np.zeros_like(z)
                neighbor[:, left] += q[:, left-1] - z[:, left-1]
                neighbor[:, right] += q[:, right+1] - z[:, right+1]
                count = (t > 0).astype(int) + (t < T-1)
                center = z[:, t] + neighbor[:, t]*(alpha/(1+alpha*count))
                paths = np.zeros((len(t), 1, S))
                costs = np.zeros((len(t), 1))
                batch = np.arange(len(t))[:, None]
                # Each path stores errors in ascending column-energy order.
                for j in reversed(range(S)):
                    i = order[j]
                    h = step[i, t, None]
                    bias = np.einsum('btj,j->bt', paths, upper[j])
                    ideal = center[i, :, None] - bias / upper[j, j]
                    lo = np.clip((np.floor(ideal/h-.5)+.5)*h, -3.2+h/2, 3.2-1.5*h)
                    delta = np.concatenate((lo, lo+h), axis=1) - center[i, :, None]
                    score = np.tile(costs, 2) + (np.tile(bias, 2)+upper[j, j]*delta)**2
                    k = min(32, score.shape[1])
                    keep = np.argpartition(score, k-1, axis=1)[:, :k]
                    paths = paths[batch, keep % paths.shape[1]]
                    paths[:, :, j] = delta[batch, keep]
                    costs = score[batch, keep]

                # Rescore the most promising paths on absolute field error.
                old = q[:, t] - z[:, t]
                offset = center - z[:, t]
                errors = paths + offset[order].T[:, None, :]
                errors = np.concatenate((errors, old[order].T[:, None, :]), axis=1)
                field = errors @ L[:, order].T
                previous = L @ (q-z)
                score = np.abs(field).sum(axis=-1)
                for shift in (-1, 1):
                    valid = (t+shift >= 0) & (t+shift < T)
                    ref = previous[:, t[valid]+shift]
                    score[valid] += .255*np.abs(field[valid]-ref.T[:, None, :]).sum(axis=-1)
                best = score.argmin(axis=1)
                q[order[:, None], t] = z[order[:, None], t]+errors[np.arange(len(t)),best].T
            if sweep == 2:
                break

            # Reprice all packets jointly, including boundary differences.
            center = (z - cross @ (q-z)).reshape(target.shape)
            candidates = quantize(center, width[:, None])
            current = q.reshape(S, -1, 8)
            candidates[rows, packets, depth] = current
            fixed = current - center[:, :, 0]
            residual = candidates - center
            slope = (np.diff(residual, axis=-1)**2).sum(-1)
            slope[:, 1:] += (residual[:, 1:, :, 0] - fixed[:, :-1, -1, None])**2
            slope[:, :-1] += (residual[:, :-1, :, -1] - fixed[:, 1:, 0, None])**2
            cost = (residual**2).sum(-1) + alpha*slope
            depth = allocate(energy[:, None, None]*cost)
            q = candidates[rows, packets, depth].reshape(S, T)

        # The optimized points lie at exact centers of the chosen prefixes.
        words = self.encode(torch.from_numpy(q).reshape(S, -1, 8)).numpy()
        return np.where(stages < depth[:, :, None]+2, words, -1)
