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
        gram = p['L'].T @ p['L']
        row, col = np.indices(pick.shape)
        e = errors[row,col,pick].copy()
        # Spatially correlated distortion. Price an update with the other
        # sources fixed, then reassign the bytes remaining for this row.
        for _ in range(3):
            for i in range(16):
                cross = (gram[i] @ e.reshape(16,-1)).reshape(-1,8) / gram[i,i] - e[i]
                local = cost(errors[i] + .75*cross[:,None])
                left = np.r_[0.,e[i,:-1,-1]]
                right = np.r_[e[i,1:,0],0.]
                local += .24*((errors[i,:, :,0]-left[:,None])**2 +
                              (errors[i,:,:,-1]-right[:,None])**2)
                remaining = p['budget'] - pick.sum() + pick[i].sum()
                # Respect the remaining capacity at the new price.
                lo, hi = 0., max(1., np.ptp(local)+1)
                for k in range(20):
                    price = (lo+hi)/2
                    trial = (local+price*levels).argmin(-1)
                    if trial.sum() > remaining:
                        lo = price
                    else:
                        hi = price
                pick[i] = (local+hi*levels).argmin(-1)
                e[i] = errors[i,col[i],pick[i]]
        return options[row,col,pick]
