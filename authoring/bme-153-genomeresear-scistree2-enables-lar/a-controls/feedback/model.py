import numpy as np
class Monitor:
    """Joint filtering of lesion histories with finite capture reagents."""

    def __init__(self, G):
        self.G = G
        self.n = G.shape[1]

    def design(self, capacity, error, depth):
        # Replicate high-value splits when one marker cannot last a series.
        centered = self.G - self.G.mean(1, keepdims=True)
        C = centered @ centered.T / self.n
        noise = (.04 + error) * 11000 / depth
        panel = []
        for _ in range(capacity):
            utility = np.einsum('ij,ij->i', C, C)/(C.diagonal()+noise)
            utility[panel] = -1
            j = int(utility.argmax())
            row = C[j].copy()
            C -= np.outer(row,row)/(row[j]+noise[j])
            panel.append(j)
        self.P = self.G[panel]
        self.e, self.d = error[panel], depth[panel]
        self.base = self.P.mean(1)
        return panel

    def select(self, first, count, renewal, lag, purity, switch):
        if first:
            self.rng = np.random.default_rng(124)
            self.stock = np.full(len(self.P), 3)
            self.left = 12
            self.x = self.z = self.u = self.base[None,:]
            self.fa = self.fb = np.zeros(1, dtype=int)
            self.committed = np.full(self.n,1/self.n)
            self.lineage = self.committed[None,:]
            switch = 1.
        self.sa, self.sb = switch, 1. if first else .30
        self.r, self.effect = renewal, renewal*(1-lag)
        self.x0 = (1-renewal)*self.x
        self.z0 = lag*self.z + (1-lag)*self.x0
        self.u0 = .22*self.u
        self.scale = (.5-self.e)*purity
        w = (1-switch)*np.bincount(self.fa,minlength=self.n)/len(self.fa) + switch/self.n
        centered = self.P - (self.P@w)[:,None]
        C = (centered*w)@centered.T
        # Give primary slots to high-contrast markers. Reserve a fraction
        # of the informative inventory for later primary slots.
        used = []
        self.a = np.repeat([.56,.24],4)
        forced = self.stock == self.left
        for k,a in enumerate(self.a):
            noise = (.04+self.e)/(self.d*(self.scale*a*self.effect)**2)+.01
            gain = np.einsum('ij,ij->i', C, C)/(C.diagonal()+noise)
            gain *= self.stock**1.65
            if k >= 4 and self.left > 2:
                gain /= .008 + self.base*(1-self.base)
            must = forced.copy()
            must[used] = False
            if must.sum() == count-k:
                gain[~must] = -1
            priority = gain
            priority[self.stock==0] = -1
            priority[used] = -1
            j = int(priority.argmax())
            used.append(j)
            C -= np.outer(C[j], C[j])/(C[j,j]+noise[j])
        self.j = np.asarray(used)
        self.stock[self.j] -= 1
        self.left -= 1
        return self.panel[self.j]

    def update(self, alt, total):
        j = self.j
        # Laminar clades induce at most nine distinct patterns. Integrate
        # all founder pairs exactly conditional on each retained history.
        g = self.P[j].T
        code = (g @ (1 << np.arange(len(j)))).astype(int)
        _, rep, group, size = np.unique(code, return_index=True, return_inverse=True, return_counts=True)
        group = group.ravel()
        V = g[rep]
        K = len(V)
        prior = size / self.n
        A, B = group[self.fa], group[self.fb]
        rows = np.arange(len(A))
        def transition(last, switch):
            q = np.broadcast_to(prior*switch,(len(rows),K)).copy()
            q[rows,last] += 1-switch
            return q
        qa, qb = transition(A,self.sa), transition(B,self.sb)
        p = self.e[j] + self.scale[j]*(self.a*self.z0[:,j]+(1-self.a)*self.u0[:,j])
        da = self.scale[j]*self.a*self.effect
        db = self.scale[j]*(1-self.a)*.78
        frac = np.clip(alt/np.maximum(1,total),1e-10,1-1e-10)
        ref = total-alt
        sat = alt*np.log(frac)+ref*np.log1p(-frac)
        def emit(p):
            # Robust to the occasional miscalled marker in the frozen atlas.
            ll = alt*np.log(p)+ref*np.log1p(-p)-sat
            return np.logaddexp(.85*ll,-7.)
        l0 = emit(p)
        la, lb = emit(p+da)-l0, emit(p+db)-l0
        interaction = emit(p+da+db)-l0-la-lb
        both = (V[:,None,:]*V[None,:,:]).reshape(K*K,-1)
        ll = (interaction @ both.T).reshape(-1,K,K)
        ll += (la@V.T + l0.sum(1,keepdims=True))[:,:,None]
        ll += (lb@V.T)[:,None,:]
        mass = np.exp(ll-ll.max()) * qa[:,:,None] * qb[:,None,:]
        mass /= mass.sum()
        marginal = mass.sum(2)
        persistent = marginal[rows,A]*(1-self.sa)/qa[rows,A]
        report = np.bincount(self.fa,weights=persistent,minlength=self.n)
        marginal[rows,A] -= persistent
        report += (marginal.sum(0)/size)[group]

        # Stratify over history and pattern pairs, then draw the identities
        # from their exact conditional persistence and uniform components.
        N = 320
        points = (self.rng.random()+np.arange(N))/N
        pair = np.searchsorted(mass.ravel().cumsum(),points)
        parent, child = np.divmod(pair,K*K)
        a,b = np.divmod(child,K)
        order = np.argsort(group)
        start = np.cumsum(size)-size
        def extend(old, idx, switch, q):
            last = old[parent]
            keep = (group[last]==idx) & (self.rng.random(N)*q[parent,idx] < 1-switch)
            new = order[start[idx]+(self.rng.random(N)*size[idx]).astype(int)]
            return np.where(keep,last,new)
        # Trade off current founder fidelity with the residual from locked
        # reports. The posterior over prior burdens changes at each update.
        delta = mass.sum((1,2))@self.lineage - self.committed
        target = report + .55*delta
        val = np.sort(target)[::-1]
        offset = (val.cumsum()-1)/np.arange(1,self.n+1)
        report = np.maximum(0,target-offset[val>offset][-1])
        self.committed = (1-self.r)*self.committed+self.r*report
        self.fa = extend(self.fa,a,self.sa,qa)
        self.fb = extend(self.fb,b,self.sb,qb)
        self.lineage = (1-self.r)*self.lineage[parent]
        self.lineage[np.arange(N),self.fa] += self.r
        self.x = self.x0[parent]+self.r*self.P[:,self.fa].T
        self.z = self.z0[parent]+self.effect*self.P[:,self.fa].T
        self.u = self.u0[parent]+.78*self.P[:,self.fb].T
        report = report.clip(min=0)
        return report/report.sum()
