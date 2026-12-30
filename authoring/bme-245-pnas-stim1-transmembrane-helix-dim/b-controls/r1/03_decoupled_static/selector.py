"""Control 03 selector: stock-capped reactive ensemble."""
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        p = self.model(trajectory)[:, 0]
        score = mass.ravel() * p * (1.0 - p)
        stock = 4.0 + self.model.visits
        cap = 2.5 * stock / stock.sum()
        active = np.ones(len(score), bool)
        rem = 1.0
        prop = cap.copy()
        while True:
            sc = rem / score[active].sum()
            full = active & (sc * score > cap)
            if not np.any(full):
                prop[active] = sc * score[active]
                break
            rem -= cap[full].sum()
            active[full] = False
        return prop / bias
