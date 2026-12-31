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

        # Minimize a field-domain rate-distortion objective with cyclic
        # scalar updates. Reallocate prefixes after each full sweep pair.
        for sweep in range(10):
            phase = rfft((L@q)*win)
            aligned = irfft(target_mag*phase/np.maximum(np.abs(phase),1e-12))
            goal = z.copy()
            goal[:,~event] += ((pinv@aligned-z*win)*(.95*win/(1+.95*win**2)))[:,~event]
            step = width[depth].repeat(8,axis=1)
            conditional = np.empty_like(z)
            for flag, design in enumerate(fields):
                t = np.flatnonzero(event==flag)
                gram = design.T@design
                order = np.argsort(-gram.diagonal())
                if sweep%2:
                    order = order[::-1]
                cross = gram / np.maximum(gram.diagonal()[:,None],1e-15) - np.eye(S)
                diff = q[:,t]-goal[:,t]
                for source in order:
                    target_i = goal[source,t] - cross[source]@diff
                    q[source,t] = quantize(target_i,step[source,t])
                    diff[source] = q[source,t]-goal[source,t]
                conditional[:,t] = goal[:,t] - cross@diff
            if sweep in (1,3,5,7):
                center = conditional.reshape(target.shape)
                candidates = quantize(center,width[:,None])
                current = q.reshape(S,-1,8)
                candidates[rows,packets,depth] = current
                cost = ((candidates-center)**2).sum(-1)
                depth = allocate(energy[:,:,None]*cost)
                q = candidates[rows,packets,depth].reshape(S,T)

        # The optimized points lie at exact centers of the chosen prefixes.
        words = self.encode(torch.from_numpy(q).reshape(S, -1, 8)).numpy()
        return np.where(stages < depth[:, :, None]+2, words, -1)
