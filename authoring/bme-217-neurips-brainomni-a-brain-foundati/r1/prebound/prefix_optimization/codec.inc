    def pack(self, p, z):
        import numpy as np
        # Exact prefix allocation under a separable model of independent
        # residuals, using the installed Euclidean encoder. Include priority
        # lead energy and the spectral L2 upper bound from windowed energy.
        L = p['L']
        i,j = p['pairs'].T
        D = L[i]-L[j]
        D /= np.maximum(1e-12, np.linalg.norm(D,axis=1,keepdims=True))
        v = torch.from_numpy(z).reshape(16, -1, 8)
        codes = self.encode(v).numpy()
        prefixes = np.where(np.arange(4) < np.arange(2,5)[:,None],
                            codes[...,None,:], -1)
        q = self.decode(torch.from_numpy(prefixes)).numpy().reshape(16,-1,3,8)
        error = (q - v.numpy()[:,:,None])**2
        clock = np.arange(z.shape[1])-int(p['start'])
        event = (clock>=0) & (clock<128)
        win = np.hamming(z.shape[1]+1)[:-1]
        cost = np.sum(L**2,axis=0)[:,None]*(1+.95*win**2)
        cost += 48*np.sum(D**2,axis=0)[:,None]*event
        prices = (error*cost.reshape(16,-1,1,8)).sum(-1)
        left = int(p['budget'])
        best = np.zeros(left+1)
        choices = []
        for price in prices.reshape(-1,3):
            trial = np.full((3,left+1),np.inf)
            for k in range(3):
                trial[k,k:] = best[:left+1-k]+price[k]
            best = trial.min(0)
            choices.append(trial.argmin(0))
        picks = []
        for row in reversed(choices):
            k = int(row[left])
            picks.append(k)
            left -= k
        return prefixes.reshape(-1,3,4)[np.arange(len(picks)), picks[::-1]].reshape(16,-1,4)
