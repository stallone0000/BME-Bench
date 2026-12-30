    def transition(self, spec):
        # State has two independently expiring clocks. Only expired chains
        # select a new label and dwell, conditioned on the OLD pair.
        from scipy.sparse import csr_matrix
        n, h, l = spec["duration"].shape[1:]
        count = n*h*l*l
        ii, jj, kk, mm = np.unravel_index(np.arange(count), (n,h,l,l))

        def component(side, a, b, left):
            update = spec["jump"][side, a, b, :, None]*spec["duration"][side, :, b, :]
            keep = np.zeros_like(update)
            keep[np.arange(count), a, left-1] = 1
            return np.where((left == 0)[:, None, None], update, keep)

        neural = component(0, ii, jj, kk)
        contact = component(1, jj, ii, mm)
        mat = neural[:, :, None, :, None]*contact[:, None, :, None, :]
        start = (spec["start"][:, :, None, None] *
                 spec["duration"][0, :, :, :, None] *
                 spec["duration"][1].transpose(1, 0, 2)[:, :, None, :])
        return start.ravel(), csr_matrix(mat.reshape(count,count)), ii*h+jj

    def smooth(self, spec, logp, mean):
        start, trans, group = self.transition(spec)
        rev = trans.T.tocsr()
        obs = np.exp(logp - logp.max(axis=1, keepdims=True))[:, group]
        fwd = np.empty_like(obs)
        f = start
        for i, o in enumerate(obs):
            f = f * o
            fwd[i] = f / f.sum()
            f = rev @ fwd[i]
        back = np.ones(len(group))
        prob = np.empty_like(logp)
        clocks = np.empty((len(obs),5,5))
        raw = np.empty((len(obs)-1, mean.shape[2], mean.shape[2]))
        for i in reversed(range(len(obs))):
            w = fwd[i] * back
            clocks[i] = (w/w.sum()).reshape(-1,5,5).sum(axis=0)
            prob[i] = np.bincount(group, weights=w/w.sum(), minlength=logp.shape[1])
            if i:
                g = obs[i] * back
                back = trans @ g
                future = trans @ (g[:, None]*mean[i, group])
                denom = fwd[i-1] @ back
                raw[i-1] = mean[i-1, group].T @ (fwd[i-1, :, None]*future) / denom
                back /= back.max()
        return prob, raw, clocks

    def condition(self, spec, code, x, t):
        B = spec["B"].reshape(x.size//len(code), -1)
        p, d = len(code), B.shape[1]
        n, h = spec["start"].shape
        alpha = self.alphas_cumprod[t]
        tri = np.tril_indices(d)
        k = len(tri[0])
        z = code[:, :h*(k+d+1)].reshape(p,h,-1)
        K = np.zeros((p,h,d,d))
        K[:, :, tri[0], tri[1]] = z[:, :, :k]
        K[:, :, tri[1], tri[0]] = z[:, :, :k]
        K += (alpha/(1-alpha))*(B.T @ B)
        u = x.reshape(p, -1) @ B * (np.sqrt(alpha)/(1-alpha))
        b = z[:, :, k:k+d] + u[:, None, :]
        prior = spec['prior']
        precision = np.linalg.inv(prior)
        cov = np.linalg.inv(precision[None,:,None] + K[:,None])
        means = (cov @ b[:,None,:,:,None])[...,0]
        logp = z[:,None,:,-1] + .5*(
            np.sum(means*b[:,None], -1) + np.linalg.slogdet(cov)[1]
            - np.linalg.slogdet(prior)[1][None,:,None])
        m = means.reshape(p,n*h,d)
        w, cross, clocks = self.smooth(spec, logp.reshape(p,-1), m)
        mu = np.einsum('pi,pij->pj', w, m)
        delta = m - mu[:,None]
        S = np.einsum('pi,pijk->pjk', w, cov.reshape(p,n*h,d,d))
        S += delta.transpose(0,2,1) @ (w[...,None]*delta)
        lag = cross - mu[:-1,:,None]*mu[1:,None,:]
        clean = (mu @ B.T).reshape(x.shape)
        eps = (x - np.sqrt(alpha)*clean)/np.sqrt(1-alpha)
        return eps, (S, lag, clocks)
