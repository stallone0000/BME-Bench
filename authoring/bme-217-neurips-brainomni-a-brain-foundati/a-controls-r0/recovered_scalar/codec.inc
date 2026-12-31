    def pack(self, p, z):
        import numpy as np
        v = torch.from_numpy(z).reshape(16, -1, 8)
        codes = self.encode(v).numpy()
        options = np.where(np.arange(4) < np.arange(2, 5)[:, None],
                           codes[..., None, :], -1)
        q = self.decode(torch.from_numpy(options)).numpy().reshape(16,-1,3,8)
        e = q - v.numpy()[:, :, None]
        d = (e**2).sum(-1) + .24*(np.diff(e,axis=-1)**2).sum(-1)
        d *= (p['L']**2).sum(0)[:, None, None]
        # Exact multiple-choice knapsack with an at-most budget.
        budget = int(p['budget'])
        dp = np.zeros(budget+1)
        choices = []
        for cost in d.reshape(-1,3):
            trial = np.full((3,budget+1), np.inf)
            for k in range(3):
                trial[k,k:] = dp[:budget+1-k]+cost[k]
            dp = trial.min(0)
            choices.append(trial.argmin(0))
        picks = []
        for row in reversed(choices):
            k = row[budget]
            picks.append(k)
            budget -= k
        return options.reshape(-1,3,4)[np.arange(len(picks)), picks[::-1]].reshape(16,-1,4)
