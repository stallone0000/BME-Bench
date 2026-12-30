        import numpy as np
        from core import evolve
        obs = self._current_observation
        g = obs[0]
        b,m = self.predictor.order.T
        block = ((b>0) & (g<70 or obs[7]<60 or obs[10]>=1)) | (
                 (m>0) & (g>200 or (g>=70 and (obs[6]<60 or obs[9]>=1))))
        if g<60:
            block = (b!=0)|(m!=1)
        z = self.predictor.plasma
        def cost(z):
            return (((z-115)/36)**2 + (np.minimum(z-92,0)/10)**2 +
                    (np.maximum(z-165,0)/24)**2).sum(axis=1)
        # Allow delayed dosing to compete with immediate dosing at equal horizon.
        loss = cost(z) + 5.*(b>0) + 15.*(m>0) + 4*m
        loss[block] = np.inf
        chosen = loss.argmin()
        zero = np.flatnonzero((b+m)==0)[0]
        if b[chosen] and obs[11]<1 and not block[zero]:
            plan = np.zeros((12,48,2))
            plan[:,round(obs[11]*36),1] = obs[12]*60
            plan[np.arange(12),np.repeat([1,4,10],4),0] = np.tile(np.arange(1,5)*1.25,3)
            later = evolve(self.predictor.p,self.predictor.state,self.step_counter,plan)
            if cost(later[:,:,3]/1.86).min()+5.00001 < loss[chosen]:
                chosen = zero
        mask = torch.zeros_like(base)
        mask[b[chosen],m[chosen]] = 40.
        return mask
