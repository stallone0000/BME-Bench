class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        p = self.model(trajectory)[:,0]
        stock = 4+self.model.visits
        cap = 2.5*stock/stock.sum()
        order = np.argsort(abs(p-.5))
        allocation = np.empty_like(cap)
        allocation[order] = np.diff(np.minimum(1,np.cumsum(cap[order])),prepend=0.)
        return (.999*allocation + .001*stock/stock.sum())/bias
