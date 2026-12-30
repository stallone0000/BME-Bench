class Monitor:
    """Balanced fixed rotation, fitted independently under a steady-state mixture."""
    def __init__(self,G):
        self.G = G

    def design(self,capacity,error,depth):
        self.error = error
        mu = self.G.mean(1)
        order = np.argsort(-mu*(1-mu)*depth/(.04+error))
        _, first = np.unique(self.G[order],axis=0,return_index=True)
        return np.array(list(dict.fromkeys([*order[sorted(first)], *order]))[:capacity])

    def select(self,first,count,renewal,lag,purity,switch):
        if first:
            self.t = 0
        self.idx = self.panel[self.t%4::4]
        self.t += 1
        self.purity = purity
        return self.idx

    def update(self,alt,total):
        V = self.G[self.idx]
        e = self.error[self.idx]
        a = np.repeat([.56,.24],4)
        gain = (.5-e)*self.purity
        def score(p):
            return alt*np.log(p)+(total-alt)*np.log1p(-p)
        A = score(e+gain*a)-score(e)
        B = score(e+gain*(1-a))-score(e)
        cross = score(e+gain)-score(e)-A-B
        L = (A@V)[:,None]+(B@V)[None,:]+(V.T*cross)@V
        w = np.exp(L-L.max()).sum(1)
        return w/w.sum()
