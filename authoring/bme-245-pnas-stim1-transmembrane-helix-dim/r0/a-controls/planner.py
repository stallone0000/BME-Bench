class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        p = self.model(trajectory)[:,0]
        # Temper the selection kernel before correcting for residence
        # density and probability of observing a split.
        return mass.ravel()*p*(1-p)*bias**(-.22)
