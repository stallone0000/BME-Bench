    def pack(self, p, z):
        import numpy as np
        v = torch.from_numpy(z).view(16,-1,8)
        codes = self.encode(v).numpy()
        levels = np.arange(3)
        options = np.where(np.arange(4) < (2+levels[:,None]),
                           codes[...,None,:], -1)
        values = self.decode(torch.from_numpy(options)).numpy().reshape(*options.shape[:-1],8)
        errors = values - v.numpy()[:,:,None]
        # Price optional layers globally. Include slope error in the local cost.
        def cost(e):
            return (e**2).sum(-1) + .24*(np.diff(e,axis=-1)**2).sum(-1)

        def assign(d):
            lo, hi = 0., max(1., d.max()-d.min()+1)
            for _ in range(30):
                price = (lo+hi)/2
                pick = (d+price*levels).argmin(-1)
                if pick.sum() > p['budget']:
                    lo = price
                else:
                    hi = price
            return (d+hi*levels).argmin(-1)

        pick = assign(cost(errors))
        return options[(*np.indices(pick.shape),pick)]
