class Monitor:
    """Choose distinct common markers and classify each sample independently."""
    def __init__(self, G):
        self.G = G
    def design(self, capacity, error, depth):
        self.error = error
        mean = self.G.mean(1)
        utility = mean*(1-mean)*depth/(.03+error)
        order = np.argsort(-utility)
        _, first = np.unique(self.G[order],axis=0,return_index=True)
        return np.array(list(dict.fromkeys([*order[sorted(first)], *order]))[:capacity])
    def select(self, first, count, renewal, lag, purity, switch):
        self.idx = self.panel[:count]
        self.purity = purity
        return self.idx
    def update(self, alt, total):
        e = self.error[self.idx,None]
        p = e + self.purity/2*(1-2*e)*self.G[self.idx]
        ll = alt @ np.log(p) + (total-alt) @ np.log1p(-p)
        x = np.exp(ll-ll.max())
        return x/x.sum()
