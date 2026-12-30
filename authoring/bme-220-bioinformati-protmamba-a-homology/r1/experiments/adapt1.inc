    if read.any():
        # A whole pair is indivisible at selection time. Compare alternative
        # prices on the same six complete trajectories, never splicing time.
        def measure(codes):
            u = np.stack([codes//2, codes*.5], axis=1)
            e = (u-stream[:,None,:,0])[...,None]*stream[:,None,:,4:7]
            for t in range(1,n):
                e[t] += stream[t,:,1:4]*e[t-1]
            r = np.sum(stream[:,:,7:]*e[:,1], axis=-1).reshape(n,6,2)
            z = r.sum(-1)/np.sqrt(2.)
            for t in range(1,n):
                z[t] += .985*z[t-1]
            m = (r[read]+.65*z[read,:,None])**2
            check = w[:,2]>0
            switch = (e[check,0]-e[check,1]).reshape(-1,6,6)**2
            energy = (e**2).reshape(n,2,6,6).sum(-1)
            hand = tail @ (energy.sum(1)+z*z) / (tail.sum()*13)
            return np.column_stack([m.mean((0,2)),hand,switch.mean((0,2)),
                                    (z*z).mean(0),energy.mean(0).T/6])
        targets = [.0278,.0318,.00237,.0302,.0546,.0428]
        first = measure(codes)/targets
        adjustment = np.clip(first.mean(0), .8, 1.25)**[2.,2.,.95,2.,3.,3.]
        other = quantize(stream, w*adjustment[:3], adjustment[3:])
        second = measure(other)/targets
        masks = (np.arange(64)[:,None] >> np.arange(6)) & 1
        ratios = first.mean(0) + masks @ (second-first) / 6
        loss = (np.maximum(0.,ratios-1)**2).sum(1) + .002*ratios.sum(1)
        keep = masks[loss.argmin()].repeat(2).astype(bool)
        codes[:,keep] = other[:,keep]
