class Controller:
    def __init__(self,records,targets):
        p = records[:,32:]
        self.floor = p[targets.max(1)==0].mean(0)
        a = (targets**2*2 + np.roll(targets,1,axis=0)**2)/3
        fields = np.maximum(0,np.linalg.lstsq(a,p-self.floor,rcond=None)[0])
        self.b = np.stack([np.roll(fields.reshape(4,2,16),j,2).reshape(4,32).T
                           for j in range(-2,3)])
        self.scale = self.b.max(axis=(1,2))[:,None]*.04
        self.cost = np.array([.12,.09,0.,.09,.12])
        self.prev = np.zeros(4)
        self.level = np.zeros(4)
        self.t = 0

    def step(self,record):
        p = record[32:]-self.floor
        # Robust nonnegative unmixing for every possible bracelet orientation
        b = self.b
        weights = np.ones((5,32))
        H = b.transpose(0,2,1)
        for _ in range(3):
            rhs = (H*weights[:,None])@p
            G = (H*weights[:,None])@b
            G += np.eye(4)*self.scale[:,:,None]**2
            coeff = np.maximum(0,np.linalg.solve(G,rhs[...,None])[...,0])
            # refine constrained fit using projected coordinate descent
            for j in range(4):
                coeff[:,j] = np.maximum(0,coeff[:,j]+(rhs[:,j]-(G[:,j]*coeff).sum(1))/G[:,j,j])
            fitted = (b@coeff[...,None])[...,0]
            e = p-fitted
            weights = np.minimum(1,(.55*fitted+self.scale)/np.maximum(abs(e),1e-14))
        norm = np.sum(p**2)+np.sum(self.floor**2)
        self.cost = .75*self.cost+(weights*e**2).sum(1)/norm
        f = coeff[self.cost.argmin()]
        self.t += 1
        self.level = .35*self.level+.65*f
        d = np.sqrt(np.maximum(0,self.level-.006))*(1.035+.00012*self.t)
        d = np.clip(np.where(d<.12,d*.2,d),0,1)
        low = np.maximum(0,self.prev-.2)
        u = np.clip(d,low,self.prev+.2)
        if u.sum()>2.6:
            u = low+(u-low)*((2.6-low.sum())/(u-low).sum())
        self.prev = u
        return u
