class Planner(RCModelSelector):
    def correction(self, trajectory, mass, bias):
        """Tilt the estimated reactive ensemble toward higher split yield."""
        commitment = self.model(trajectory)[:, 0]
        reactive = mass.ravel() * commitment * (1.0 - commitment)
        reactive /= reactive.sum()
        split_cost = (commitment - 0.5)**2
        excess_cost = split_cost - split_cost.min()
        root_reactive = np.sqrt(reactive)

        # Bound the departure from the estimated reactive ensemble in the
        # same metric as the coverage loss.
        lower, upper = 0.0, 12.0
        proposal = reactive
        for iteration in range(16):
            strength = upper if iteration == 0 else (lower + upper) / 2.0
            candidate = reactive * np.exp(-strength * excess_cost)
            candidate /= candidate.sum()
            coverage = 0.5 * np.sum((np.sqrt(candidate) - root_reactive)**2)
            if coverage <= 0.24**2:
                proposal = candidate
                lower = strength
                if lower == upper:
                    break
            else:
                upper = strength
        return proposal / bias
