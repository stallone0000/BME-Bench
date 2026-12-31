    def pack(self, p, z):
        import numpy as np

        L = p['L']
        S, T = z.shape
        rate = int(p['budget'])
        if not L.any():
            return np.full((S,T//8,4), [0,0,-1,-1], dtype=np.int64)
        from scipy.fft import rfft, irfft
        i,j = p['pairs'].T
        event = (np.arange(T) - int(p['start']))//128 == 0
        bipolar = L[i] - L[j]
        bipolar /= np.maximum(np.linalg.norm(bipolar,axis=1,keepdims=True), 1e-12)
        fields = (L, np.vstack([L, np.sqrt(48.)*bipolar]))
        energy = np.empty((S,T//8))
        for flag, design in enumerate(fields):
            energy[:,event[::8]==flag] = np.sum(design**2,axis=0)[:,None]
        win = np.hamming(T+1)[:-1]
        target_mag = np.abs(rfft((L@z)*win))
        pinv = np.linalg.pinv(L)
        def prefix(level):
            return (np.floor(level/1.6)+.5)*1.6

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
        cost = (error**2).sum(-1)
        depth = allocate(energy[:, :, None]*cost)
        q = options[rows, packets, depth].reshape(S, T).astype(float)

        # At each iteration update phases from the received waveform.
        # Project the target magnitudes back into the spatial subspace.
        for sweep in range(3):
            f = rfft((L@q)*win)
            aligned = irfft(target_mag*f/np.maximum(np.abs(f),1e-12))
            correction = (pinv@aligned - z*win)*(.95*win/(1+.95*win**2))
            goal = z.copy()
            if sweep:
                goal[:, ~event] += correction[:, ~event]
            step = width[depth].repeat(8, axis=1)
            conditional = np.empty_like(z)
            for flag, design in enumerate(fields):
                t = np.where(event==flag)[0]
                gram = design.T@design
                # A full-resolution sample and its two-byte fallback share
                # their upper bit planes. Keep separate residuals in the
                # triangularized receiver coordinates for both paths.
                base_gram = 10*(bipolar.T@bipolar)+.15*np.eye(S)
                order = np.argsort(gram.diagonal()+base_gram.diagonal())
                base_R = np.linalg.cholesky(base_gram[order][:,order]).T
                upper = np.linalg.cholesky(gram[order][:,order]+1e-12*np.eye(S)).T
                center = goal[:,t]
                paths = np.zeros((len(t), 1, S))
                coarse = np.zeros_like(paths)
                costs = np.zeros((len(t), 1))
                batch = np.arange(len(t))[:, None]
                # Each path stores errors in ascending column-energy order.
                for j in reversed(range(S)):
                    i = order[j]
                    h = step[i, t, None]
                    bias = np.einsum('btj,j->bt', paths, upper[j])
                    ideal = center[i, :, None] - bias / upper[j, j]
                    lo = np.clip((np.floor(ideal/h-.5)+.5)*h, -3.2+h/2, 3.2-1.5*h)
                    values = np.concatenate((lo, lo+h),axis=1)
                    delta = values - center[i, :, None]
                    dc = prefix(values)-z[i,t,None]
                    cb = np.einsum('btj,j->bt', coarse, base_R[j])
                    score = np.tile(costs, 2) + (np.tile(bias, 2)+upper[j, j]*delta)**2
                    score += (np.tile(cb, 2)+base_R[j,j]*dc)**2
                    k = min(20, score.shape[1])
                    keep = np.argpartition(score, k-1, axis=1)[:, :k]
                    paths = paths[batch, keep % paths.shape[1]]
                    paths[:, :, j] = delta[batch, keep]
                    coarse = coarse[batch, keep % coarse.shape[1]]
                    coarse[:, :, j] = dc[batch, keep]
                    costs = score[batch, keep]

                # Rescore the most promising paths on absolute field error.
                old = q[:, t] - z[:, t]
                offset = center - z[:, t]
                errors = paths + offset[order].T[:, None, :]
                errors = np.concatenate((errors, old[order].T[:, None, :]), axis=1)
                field = errors @ L[:, order].T
                score = np.abs(field).sum(axis=-1)
                if flag:
                    local = errors @ bipolar[:,order].T
                    score += 20*np.sqrt(local**2+.06**2).sum(axis=-1)
                elif sweep:
                    residual = errors - offset[order].T[:,None,:]
                    score += 4.0*np.sum((residual@L[:,order].T)**2,axis=-1)
                source = z[order][:,t].T[:,None,:]
                base_error = prefix(errors+source)-source
                score += 9*np.abs(base_error@bipolar[:,order].T).sum(axis=-1)
                best = score.argmin(axis=1)
                q[order[:, None], t] = z[order[:, None], t]+errors[np.arange(len(t)),best].T
                cross = gram / np.maximum(gram.diagonal()[:,None],1e-15) - np.eye(S)
                conditional[:,t] = center - cross@(q[:,t]-center)
            if sweep == 2:
                break
            center = conditional.reshape(target.shape)
            candidates = quantize(center, width[:, None])
            current = q.reshape(S, -1, 8)
            candidates[rows, packets, depth] = current
            cost = ((candidates-center)**2).sum(-1)
            depth = allocate(energy[:, :, None]*cost)
            q = candidates[rows, packets, depth].reshape(S, T)

        # The optimized points lie at exact centers of the chosen prefixes.
        words = self.encode(torch.from_numpy(q).reshape(S, -1, 8)).numpy()
        return np.where(stages < depth[:, :, None]+2, words, -1)
