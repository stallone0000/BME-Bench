import numpy as np
from scipy.optimize import linprog

from .environment import Environment


# Flat indices into the logits lattice, in slot order.
_CODE_STRIDES = 5 ** np.arange(3, -1, -1)
_LAYER_STARTS = (0, 1, 21, 321, 3321, 18321)
_REFERRAL = 5


class Exam(Environment):
    def __init__(self, data, logits):
        super().__init__(6)
        self.data = data
        self.logits = logits
        self._build_history_tree()

    def _build_history_tree(self):
        n = _LAYER_STARTS[-1]
        attempted = np.zeros(n, dtype=np.intp)
        self._plane = np.zeros(n, dtype=np.intp)
        self._clock = np.zeros(n, dtype=np.float64)
        self._readout = np.full(n, 5**4 - 1, dtype=np.intp)
        self._allowed = np.zeros((n, 6), dtype=bool)
        self._allowed[1:, _REFERRAL] = True
        self._branches = []

        for depth in range(4):
            start, first_child, stop = _LAYER_STARTS[depth:depth + 3]
            unused = (attempted[start:first_child, None] & (1 << np.arange(4))) == 0
            parents, slots = np.nonzero(unused)
            parents += start
            children = slice(first_child, stop)
            self._branches.append((parents, slots, children))

            plane = self._plane[parents]
            durations = self.data["seconds"][depth, plane, slots]
            clocks = self._clock[parents, None] + durations
            self._allowed[parents, slots + 1] = clocks.max(axis=1) <= self.data["limit"] + 1e-9

            attempted[children] = np.repeat(attempted[parents] | (1 << slots), 5)
            self._plane[children] = np.repeat(1 + slots // 2, 5)
            self._clock[children] = clocks.ravel()
            codes = self._readout[parents, None] + (np.arange(5) - 4) * _CODE_STRIDES[slots, None]
            self._readout[children] = codes.ravel()

    def joint(self):
        joint = np.empty((_LAYER_STARTS[-1], 3, 3, 3), dtype=np.float64)
        joint[0] = self.data["prior"]
        for depth, (parents, slots, children) in enumerate(self._branches):
            plane = self._plane[parents]
            emission = self.data["emit"][depth, plane, slots]
            transition = self.data["move"][depth, plane, slots]
            # Weight the old window by its emission, then move to the new window.
            observed = joint[parents, ..., None] * emission[:, None, ...]
            updated = np.einsum("bgywk,bkwv->bkgyv", observed, transition)
            joint[children] = updated.reshape(-1, 3, 3, 3)
        return joint

    def _terminal_losses(self, joint):
        mass = joint.sum(axis=-1)
        evidence = mass.sum(axis=-1)
        grades = self.logits.reshape(-1, 3).argmax(axis=-1)[self._readout]
        severe = grades == 2
        unsafe_mass = np.where(severe[:, None], mass[:, :, 0], mass[:, :, 2])
        with np.errstate(divide="ignore", invalid="ignore"):
            risk = unsafe_mass / evidence
        allowed = self._allowed.copy()
        allowed[:, 0] = (self._readout != 5**4 - 1) & np.all(
            risk <= np.where(severe[:, None], 0.20, 0.16), axis=1
        )

        # Each coefficient includes the likelihood of the imposed evidence.
        # Only the probabilities of the controller's decisions remain to be applied.
        budget = self.data["budget"]
        ordinal_error = np.abs(grades[:, None] - np.arange(3))
        time_cost = self._clock + 1.5 * np.maximum(0, self._clock - self.data["regular"])
        release = np.zeros((*evidence.shape, 4), dtype=np.float64)
        referral = np.zeros_like(release)
        release[:, :, 0] = (mass * ordinal_error[:, None, :]).sum(axis=-1) / budget[:, 0]
        release[:, :, 1] = (
            mass[:, :, 2] * (~severe[:, None]) / mass[0, :, 2] / budget[:, 1]
        )
        referral[:, :, 2] = evidence / budget[:, 2]
        release[:, :, 3] = referral[:, :, 3] = evidence * time_cost[:, None] / budget[:, 3]
        return allowed, release.reshape(-1, 12), referral.reshape(-1, 12)

    def _best_plan(self, weights, allowed, release, referral):
        # Backward induction for a weighted sum of the twelve normalized losses.
        # The children already include observation probabilities in their costs.
        costs = np.full(allowed.shape, np.inf)
        costs[:, 0] = np.einsum("ij,j->i", release, weights)
        costs[:, _REFERRAL] = np.einsum("ij,j->i", referral, weights)
        costs[~allowed] = np.inf

        for parents, slots, children in reversed(self._branches):
            child_cost = costs[children].min(axis=1).reshape(-1, 5).sum(axis=1)
            feasible = allowed[parents, slots + 1]
            costs[parents[feasible], slots[feasible] + 1] = child_cost[feasible]

        actions = costs.argmin(axis=1)
        reached = np.zeros(len(actions), dtype=bool)
        reached[0] = True
        for parents, slots, children in self._branches:
            reached[children] = np.repeat(reached[parents] & (actions[parents] == slots + 1), 5)

        loss = release[reached & (actions == 0)].sum(axis=0)
        loss += referral[reached & (actions == _REFERRAL)].sum(axis=0)
        rows = np.flatnonzero(reached)
        return loss, (rows, actions[rows])

    def policy(self, joint):
        allowed, release, referral = self._terminal_losses(joint)
        losses = []
        plans = []
        known_losses = set()

        def add_plan(loss, plan):
            losses.append(loss)
            plans.append(plan)
            known_losses.add(tuple(loss))

        add_plan(*self._best_plan(np.ones(12), allowed, release, referral))

        def solve(score_map, cap=None):
            # Mix deterministic plans. The dual prices identify any missing plan
            # that can improve the current mixture, without enumerating all plans.
            n_scores = score_map.shape[1]
            budget_rows = -score_map
            while True:
                n_plans = len(plans)
                constraints = np.column_stack((np.asarray(losses).T, budget_rows))
                result = linprog(
                    c=np.r_[np.zeros(n_plans), np.ones(n_scores)],
                    A_ub=constraints,
                    b_ub=np.zeros(12),
                    A_eq=np.r_[np.ones(n_plans), np.zeros(n_scores)][None, :],
                    b_eq=[1.0],
                    bounds=[(0, None)] * n_plans + [(0, cap)] * n_scores,
                    method="highs-ds",
                    options={
                        "dual_feasibility_tolerance": 1e-9,
                        "primal_feasibility_tolerance": 1e-9,
                    },
                )
                if not result.success:
                    return None
                prices = -result.ineqlin.marginals
                loss, plan = self._best_plan(prices, allowed, release, referral)
                reduced_cost = prices @ loss - result.eqlin.marginals[0]
                if reduced_cost >= -1e-9 or tuple(loss) in known_losses:
                    return result.x[:n_plans]
                add_plan(loss, plan)

        def worst_ratio(mixture):
            return (mixture @ np.asarray(losses)[:len(mixture)]).max()

        mixture = solve(np.ones((12, 1)))
        if mixture is None:
            raise RuntimeError("Could not optimize the worst population loss ratio")
        worst = worst_ratio(mixture)
        # Reduce the sum of the four population maxima at the optimal worst ratio.
        score_map = np.tile(np.eye(4), (3, 1))
        refined = solve(score_map, cap=worst)
        if refined is not None and worst_ratio(refined) <= np.nextafter(worst, np.inf):
            mixture = refined

        # A plan mixture has an equivalent history-conditional policy. Condition
        # only on which plans agree with all prior actions in the history.
        policy = np.zeros(allowed.shape, dtype=np.float64)
        for weight, (rows, actions) in zip(mixture, plans):
            if weight > 0:
                policy[rows, actions] += weight
        totals = policy.sum(axis=1)
        visited = totals > 0
        policy[visited] /= totals[visited, None]
        policy[~visited, _REFERRAL] = 1.0
        return policy
