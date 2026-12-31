"""Inverse planning for the dimensionless electrode-free dose phantom."""

import numpy as np
from highspy import Highs, HighsModelStatus
from scipy.sparse import csr_matrix


class DoseProgram:
    """Reuse a robust linear program as prescriptions and dose objectives change."""

    def __init__(self, case, slack=0.0):
        self.target = case["target"].reshape(72, -1)
        self.organ = case["organ"].reshape(3, 36, -1)
        self.beams = len(case["bath"])
        self.columns = np.arange(self.beams + 36, dtype=np.int32)
        self.target_rows = np.arange(72, dtype=np.int32)
        self.target_cap = np.full(72, 1.32 + slack)
        self.slack = slack

        # Each auxiliary dose bounds the same subregion in every setup.
        responses = np.concatenate((
            self.target, self.organ.reshape(108, -1), case["cord"].reshape(12, -1)
        ))
        auxiliary = np.zeros((192, 36))
        auxiliary[72:180] = -np.tile(np.eye(36), (3, 1))
        matrix = csr_matrix(np.column_stack((responses, auxiliary)))
        upper = np.r_[self.target_cap, np.zeros(108), np.full(12, 0.65 + slack)]
        lower = np.r_[np.zeros(72), np.full(120, -np.inf)]

        self.lp = Highs()
        self.lp.setOptionValue("output_flag", False)
        self.lp.setOptionValue("threads", 1)
        self.lp.setOptionValue("solver", "simplex")
        self.lp.setOptionValue("primal_feasibility_tolerance", 1e-9)
        self.lp.setOptionValue("dual_feasibility_tolerance", 1e-9)
        self.lp.addCols(
            len(self.columns), np.zeros(len(self.columns)), np.zeros(len(self.columns)),
            np.r_[np.full(self.beams, 1.5 + slack / 10), np.full(36, 0.95 + slack)],
            0, np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0),
        )
        self.lp.addRows(
            len(upper), lower, upper, matrix.nnz, matrix.indptr,
            matrix.indices, matrix.data,
        )

    def prescribe(self, targets):
        self.lp.changeRowsBounds(
            len(self.target_rows), self.target_rows,
            targets.astype(np.float64) * (1.0 - self.slack), self.target_cap,
        )

    def solve(self, costs):
        self.lp.changeColsCost(len(self.columns), self.columns, costs)
        self.lp.run()
        if self.lp.getModelStatus() != HighsModelStatus.kOptimal:
            return None
        return self.lp.getSolution()

    def organ_doses(self, weights):
        dose = np.einsum("srb,b->sr", self.organ, weights)
        return dose.max(axis=0).reshape(3, 12)


def plan_fields(case, miss):
    """Screen masks by a dose bound, then refine their spared-volume objectives."""
    masks = np.arange(256)
    levels = (masks[:, None] & (128 >> np.arange(8))) != 0
    positive = np.any(case["scans"] == 1, axis=0)
    eligible = np.all(levels[:, positive], axis=1)
    eligible &= np.quantile(miss, 0.975, axis=0) < case["tau"]
    fields = masks[eligible]
    sizes = levels[fields].sum(axis=1)
    k = max(1, int(sizes.min()))
    targets = np.tile(np.repeat(levels[fields], 3, axis=1), (1, 3))

    # Express the four deliverability losses in units of their pooled budgets.
    organ_cost = 100.0 / (8 * k**2 * np.array([0.159, 0.162, 0.151]))
    bath_cost = case["bath"] / (k * 1.378)
    residual = miss[:, fields].mean(axis=0) / (case["tau"] * 0.580)
    risk_cost = 1.25 * residual + 0.65 * np.maximum(0.0, residual - 1.0)

    # For any selected eight subregions, each beam contributes at least
    # its own eight-smallest sum of setup-averaged responses.
    average = case["organ"].mean(axis=0)
    beam_lower = np.partition(average, 7, axis=1)[:, :8].sum(axis=1)
    proxy = np.r_[bath_cost + np.sum(organ_cost[:, None] * beam_lower, axis=0),
                  np.zeros(36)]

    program = DoseProgram(case)
    best_score = np.inf
    best_field = None
    best_weights = None
    incumbents = {}

    def evaluate(index, solution):
        nonlocal best_score, best_field, best_weights
        weights = np.asarray(solution.col_value[:program.beams], dtype=np.float64)
        doses = program.organ_doses(weights)
        selected = np.argsort(doses, axis=1, kind="stable")[:, :8]
        spared = np.take_along_axis(doses, selected, axis=1).sum(axis=1)
        score = risk_cost[index] + np.sum(bath_cost * weights) + np.sum(organ_cost * spared)
        previous = incumbents.get(index)
        if previous is None or score < previous[0]:
            incumbents[index] = score, doses
        if score < best_score:
            best_score, best_field, best_weights = score, int(fields[index]), weights
        return score, selected

    def refine(index, selected, steps):
        score = np.inf
        for _ in range(steps):
            penalized = np.zeros((3, 12))
            np.put_along_axis(penalized, selected, organ_cost[:, None], axis=1)
            solution = program.solve(np.r_[bath_cost, penalized.ravel()])
            if solution is None:
                break
            next_score, next_selected = evaluate(index, solution)
            if next_score >= score - 1e-10 or np.array_equal(selected, next_selected):
                return next_score, next_selected
            score, selected = next_score, next_selected
        return score, selected

    # An optimal proxy dual gives a lower bound for every other mask by
    # evaluating it at that mask's target lower bounds.
    pending = np.ones(len(fields), dtype=bool)
    bounds = risk_cost.copy()
    candidates = []
    screening_order = np.lexsort((risk_cost, sizes))
    priority = np.empty(len(fields), dtype=int)
    priority[screening_order] = np.arange(len(fields))
    while np.any(pending):
        remaining = np.flatnonzero(pending)
        index = min(remaining, key=lambda i: (round(bounds[i], 8), priority[i]))
        if bounds[index] > best_score + 1e-7:
            break
        pending[index] = False
        program.prescribe(targets[index])
        solution = program.solve(proxy)
        if solution is None:
            if program.lp.getModelStatus() == HighsModelStatus.kInfeasible:
                pending &= (fields & fields[index]) != fields[index]
            continue

        score, selected = evaluate(index, solution)
        dual = np.maximum(0.0, np.asarray(solution.row_dual[:72]))
        base = program.lp.getObjectiveValue() - dual[targets[index]].sum()
        dual_bound = np.einsum("ij,j->i", targets, dual)
        bounds = np.maximum(bounds, risk_cost + base + dual_bound)
        candidates.append((score, index, selected))

    if best_weights is None:
        # Accept boundary solutions within the evaluator's dose tolerance.
        program = DoseProgram(case, slack=5e-7)
        for index in screening_order:
            program.prescribe(targets[index])
            solution = program.solve(proxy)
            if solution is not None:
                score, selected = evaluate(index, solution)
                refine(index, selected, 6)
                return best_field, best_weights
        raise ValueError("No deliverable mask satisfies the prescription constraints")

    # Alternate between choosing the eight lowest worst-setup doses and
    # minimizing their sum. Different seeds can select different subregions.
    by_score = sorted(candidates, key=lambda item: item[0])
    by_bound = sorted(candidates, key=lambda item: bounds[item[1]])
    shortlist = {item[1]: item for item in by_score[:8] + by_bound[:4]}
    refined = []
    for _, index, selected in shortlist.values():
        if bounds[index] > best_score + 1e-7:
            continue
        program.prescribe(targets[index])
        _, selected = refine(index, selected, 6)
        refined.append((index, selected))

    uniform = np.r_[bath_cost, np.repeat(organ_cost * (8.0 / 12), 12)]
    finalists = sorted(refined, key=lambda item: incumbents[item[0]][0])[:4]
    for index, selected in finalists:
        if bounds[index] > best_score + 1e-7:
            continue
        program.prescribe(targets[index])
        solution = program.solve(uniform)
        if solution is None:
            continue
        _, uniform_selected = evaluate(index, solution)
        if not np.array_equal(selected, uniform_selected):
            refine(index, uniform_selected, 6)

        # A low-bath solution can favor different trajectories.
        solution = program.solve(np.r_[bath_cost, np.zeros(36)])
        if solution is not None:
            _, bath_selected = evaluate(index, solution)
            if not (np.array_equal(selected, bath_selected)
                    or np.array_equal(uniform_selected, bath_selected)):
                refine(index, bath_selected, 6)

    # Try exchanging the subregions on either side of the eight-dose cutoff.
    # A small increase at the current weights can open up another set of fields.
    finalists.sort(key=lambda item: incumbents[item[0]][0])
    for index, _ in finalists[:3]:
        if bounds[index] > best_score + 1e-7:
            continue
        program.prescribe(targets[index])
        for structure in range(3):
            _, doses = incumbents[index]
            order = np.argsort(doses, axis=1, kind="stable")
            selected = order[:, :8].copy()
            selected[structure, -1] = order[structure, 8]
            refine(index, selected, 4)

    return best_field, best_weights
