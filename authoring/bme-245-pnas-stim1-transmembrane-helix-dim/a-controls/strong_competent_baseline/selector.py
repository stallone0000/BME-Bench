class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        p = self.model(trajectory)[:,0]
        reactive = mass.ravel()*p*(1-p)
        # Minimize a weighted sum of split deficit and squared Hellinger
        # loss. The multiplier on total mass sets the uncapped scale.
        score = reactive/(.104 + (p-.5)**2)**2
        stock = 4 + self.model.visits
        cap = 2.5*stock/stock.sum()
        active = np.ones(len(score),bool)
        remaining = 1.
        proposal = cap.copy()
        while True:
            scale = remaining/score[active].sum()
            full = active & (scale*score > cap)
            if not np.any(full):
                proposal[active] = scale*score[active]
                break
            remaining -= cap[full].sum()
            active[full] = False
        return proposal/bias
