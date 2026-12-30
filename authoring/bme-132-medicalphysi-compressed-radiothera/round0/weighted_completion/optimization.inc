
    def plan(self, S, H, W):
        c = self.case
        weights = [1, 1, .009, .007, .006, .045]
        problem = self.create_problem(S, H, W, weights, .005 * c["rx"])
        problem.solve(solver="CLARABEL")
        return np.clip(self.vars["x"].value, 0, c["cap"])
