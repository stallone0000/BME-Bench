"""Control 04 selector: exact Pareto stock-capped allocation."""
class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        p = self.model(trajectory)[:, 0]
        reactive = mass.ravel() * p * (1.0 - p)
        score = reactive / (0.115 + (p - 0.5) ** 2) ** 2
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
