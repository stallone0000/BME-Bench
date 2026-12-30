from math import comb
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import coo_matrix, vstack


_PLANES = np.array([1, 1, 2, 2])
_SLOTS = np.arange(4)


def _split_bernstein(coefficients):
    """Return the coefficients on the left and right halves."""
    left = np.empty_like(coefficients)
    right = np.empty_like(coefficients)
    left[:, 0] = coefficients[:, 0]
    right[:, -1] = coefficients[:, -1]
    for index in range(1, coefficients.shape[1]):
        coefficients = (coefficients[:, :-1] + coefficients[:, 1:]) * 0.5
        left[:, index] = coefficients[:, 0]
        right[:, -1 - index] = coefficients[:, -1]
    return left, right


def _nonpositive(coefficients):
    """Certify every polynomial with the Bernstein convex-hull bound."""
    safe = np.ones(len(coefficients), dtype=bool)
    owners = np.arange(len(coefficients))
    for _ in range(25):
        violates = (coefficients[:, 0] > 0) | (coefficients[:, -1] > 0)
        safe[owners[violates]] = False
        unresolved = safe[owners] & (coefficients.max(axis=1) > 0)
        if not unresolved.any():
            return safe
        left, right = _split_bernstein(coefficients[unresolved])
        coefficients = np.concatenate((left, right))
        owners = np.tile(owners[unresolved], 2)
    safe[owners] = False
    return safe


def _advance(coefficients, parent, stable, slip, q):
    """Multiply the degree-n evidence by the degree-two mode-weighted kernel."""
    degree = coefficients.shape[-1] - 1
    result = np.zeros((len(parent), 3, 3, 3, degree + 3))
    previous = coefficients[parent]
    for j in range(3):
        weight = q[:, j, None, None, None]
        kernel = (1 - weight) * stable + weight * slip
        moved = np.einsum("ngywi,nywv->ngyvi", previous, kernel)
        product_weights = [
            comb(degree, i) * comb(2, j) / comb(degree + 2, i + j)
            for i in range(degree + 1)
        ]
        result[..., j:j + degree + 1] += moved * product_weights
    return result


class Exam:
    def __init__(self, data, logits):
        self.data = data
        self.logits = logits
        self._audit = None

    def joint(self):
        if self._audit is None:
            self._build_audit()
        return self._audit.copy()

    def _build_audit(self):
        data = self.data
        prior, tilt = data["prior"], data["tilt"]
        coefficients = (prior[..., None] * (1 + tilt[..., None] * [-1, 1]))[None]
        audit = [prior[None]]
        eligible = [np.zeros(1, dtype=bool)]
        grades = [np.zeros(1, dtype=int)]
        group_of = [np.zeros(1, dtype=int)]
        group_parent = [np.array([-1])]
        group_slot = [np.array([-1])]
        times = [np.zeros(1)]
        legal = []
        reachable = [np.ones(1, dtype=bool)]

        used = np.zeros((1, 4), dtype=bool)
        slot_codes = np.full((1, 4), 4)
        history = np.empty((1, 0), dtype=int)
        codes = history.copy()
        finishes = np.empty((1, 0))
        scan = finish = np.zeros(1)
        loads = np.zeros((1, 3))
        plane = np.zeros(1, dtype=int)
        group_count = 1

        for depth in range(4):
            pair_parent, pair_slot = np.nonzero(~used)
            parent, slot = np.repeat(pair_parent, 5), np.repeat(pair_slot, 5)
            code = np.tile(np.arange(5), len(pair_parent))
            old_plane, new_plane = plane[parent], _PLANES[slot]
            duration = data["seconds"][depth, old_plane, slot, code]
            next_scan = scan[parent] + duration
            energy = data["energy"][slot, code]
            cooling = np.exp(-duration[:, None] / data["tau"][[0, 1, 1]])
            next_loads = loads[parent] * cooling
            rows = np.arange(len(parent))
            next_loads[:, 0] += 0.6 * energy
            next_loads[rows, new_plane] += 0.4 * energy

            legal_code = ((next_scan <= data["limit"] + 1e-9)
                          & (next_loads[:, 0] + next_loads[:, 1:].max(axis=1) <= 1 + 1e-9))
            legal_pair = legal_code.reshape(-1, 5).all(axis=1)
            legal_slots = np.zeros_like(used)
            legal_slots[pair_parent, pair_slot] = legal_pair
            legal.append(legal_slots)
            reachable.append(reachable[-1][parent] & np.repeat(legal_pair, 5))

            burden = np.minimum(1, loads[parent, 0] + loads[parent, new_plane])
            strain = data["strain"][old_plane, slot]
            q = 1 - (1 - strain) * (1 - 0.45 * burden[:, None])
            index = (depth, old_plane, slot)
            stable = (data["emit"][index + (slice(None), slice(None), code)][..., None]
                      * data["move"][index + (code,)][:, None])
            slip = (data["slip_emit"][index + (slice(None), slice(None), code)][..., None]
                    * data["slip_move"][index + (code,)][:, None])
            coefficients = _advance(coefficients, parent, stable, slip, q)
            audit.append(coefficients.mean(axis=-1))

            finish = np.where(code == 4, finish[parent],
                              np.maximum(finish[parent], next_scan) + data["lag"][slot])
            finishes = np.column_stack((finishes[parent], finish))
            times.append(np.maximum(next_scan, finish))
            history = np.column_stack((history[parent], slot))
            codes = np.column_stack((codes[parent], code))
            pending = (codes != 4) & (finishes > next_scan[:, None] + 1e-9)
            symbols = np.where(pending, np.where(codes == 3, 6, 5), codes)
            visible = (history * 7 + symbols) @ (28 ** np.arange(depth, -1, -1))
            _, representative, groups = np.unique(visible, return_index=True, return_inverse=True)
            group_parent.append(group_of[-1][parent[representative]])
            group_slot.append(slot[representative])
            group_of.append(groups + group_count)
            group_count += len(representative)

            used = used[parent]
            used[rows, slot] = True
            slot_codes = slot_codes[parent]
            slot_codes[rows, slot] = code
            prediction = self.logits[tuple(slot_codes.T)].argmax(axis=1)
            grades.append(prediction)

            evidence = coefficients.sum(axis=3)
            total = evidence.sum(axis=2)
            bad_grade = np.where(prediction == 2, 0, 2)
            threshold = np.where(prediction == 2, 0.20, 0.16) + 2e-12
            signed = evidence[rows, :, bad_grade] - threshold[:, None, None] * total
            safe = _nonpositive(signed.reshape(-1, signed.shape[-1])).reshape(-1, 3)
            eligible.append(safe.all(axis=1) & (slot_codes != 4).any(axis=1))
            scan, loads, plane = next_scan, next_loads, new_plane

        legal.append(np.zeros_like(used))
        self._audit = np.concatenate(audit)
        self._eligible = np.concatenate(eligible)
        self._grades = np.concatenate(grades)
        self._group = np.concatenate(group_of)
        self._parent = np.concatenate(group_parent)
        self._slot = np.concatenate(group_slot)
        self._legal = np.concatenate(legal)
        self._reachable = np.concatenate(reachable)
        turnaround = np.concatenate(times)
        self._turnaround = turnaround + 1.5 * np.maximum(0, turnaround - data["regular"])

    def policy(self, joint):
        if self._audit is None:
            self._build_audit()

        group = self._group
        group_count = len(self._parent)
        reachable_rows = np.flatnonzero(self._reachable)
        groups, first = np.unique(group[reachable_rows], return_index=True)
        representatives = reachable_rows[first]
        legal = np.zeros((group_count, 4), dtype=bool)
        legal[groups] = self._legal[representatives]
        action_group, action_slot = np.nonzero(legal)

        # Variables are products of controller probabilities along the path.
        # Observation probabilities enter the service rows through the joint law.
        acquire = np.full((group_count, 4), -1)
        acquire[action_group, action_slot] = np.arange(len(action_group))
        stop = np.full(group_count, -1)
        stop[groups[1:]] = len(action_group) + np.arange(len(groups) - 1)
        release_rows = np.flatnonzero(self._reachable & self._eligible)
        release = len(action_group) + len(groups) - 1 + np.arange(len(release_rows))
        variable_count = len(action_group) + len(groups) - 1 + len(release_rows)
        group_index = np.full(group_count, -1)
        group_index[groups] = np.arange(len(groups))
        incoming = acquire[self._parent[groups[1:]], self._slot[groups[1:]]]
        flow = coo_matrix((
            np.concatenate((np.ones(len(action_group) + len(groups) - 1),
                            -np.ones(len(groups) - 1))),
            (np.concatenate((group_index[action_group], np.arange(1, len(groups)),
                             np.arange(1, len(groups)))),
             np.concatenate((acquire[action_group, action_slot], stop[groups[1:]], incoming))),
        ), shape=(len(groups), variable_count + 1)).tocsr()
        source = np.zeros(len(groups))
        source[0] = 1

        # A full-evidence release may use at most its visible group's stop mass.
        cap_rows = np.arange(len(release))
        release_cap = coo_matrix((
            np.tile([1., -1.], len(release)),
            (np.repeat(cap_rows, 2),
             np.column_stack((release, stop[group[release_rows]])).ravel()),
        ), shape=(len(release), variable_count + 1)).tocsr()

        evidence = joint.sum(axis=-1)
        mass = evidence.sum(axis=-1)
        released_mass = mass[release_rows]
        significant = evidence[release_rows, :, 2]
        predicted = self._grades[release_rows]
        ordinal_error = np.einsum(
            "ngy,ny->ng", evidence[release_rows],
            np.abs(predicted[:, None] - np.arange(3)),
        )
        misses = significant * (predicted[:, None] < 2)
        weighted_time = mass * self._turnaround[:, None]
        group_time = np.column_stack([
            np.bincount(group, weights=weighted_time[:, g], minlength=group_count)
            for g in range(3)
        ])
        budget = self.data["budget"].T
        cost = np.zeros((4, 3, variable_count + 1))
        denominator = np.zeros_like(cost)
        cost[0][:, release] = ordinal_error.T / budget[0, :, None]
        cost[1][:, release] = misses.T / budget[1, :, None]
        cost[2][:, release] = -released_mass.T / budget[2, :, None]
        cost[3][:, stop[groups[1:]]] = group_time[groups[1:]].T / budget[3, :, None]
        denominator[0][:, release] = released_mass.T
        denominator[1][:, release] = significant.T
        constant = np.zeros((4, 3))
        constant[2] = 1 / budget[2]
        constant_denominator = np.zeros_like(constant)
        constant_denominator[2:] = 1

        # Positive release mass implies both conditional denominators are positive,
        # since every observation path has positive probability at every grade.
        positivity = np.zeros((int(len(release) > 0), variable_count + 1))
        positive_mass = np.empty(0)
        if len(release):
            largest_mass = released_mass[:, 0].max()
            positivity[0, release] = -released_mass[:, 0] / largest_mass
            positive_mass = np.array([-min(1e-6 / largest_mass, 0.01)])

        return self._solve_policy(
            groups, acquire, stop, release_rows, release, flow, source,
            release_cap, positivity, positive_mass, cost, denominator,
            constant, constant_denominator,
        )

    def _solve_policy(self, groups, acquire, stop, release_rows, release,
                      flow, source, release_cap, positivity, positive_mass,
                      cost, denominator, constant, constant_denominator):
        objective = np.zeros(flow.shape[1])
        objective[-1] = 1
        bounds = [(0, None)] * (len(objective) - 1) + [(None, None)]
        base_constraints = vstack((release_cap, positivity), format="csr")
        base_rhs = np.concatenate((np.zeros(len(release)), positive_mass))
        # Keep the significant-case residual on the scale of its conditioning mass.
        scale = np.ones_like(constant)
        scale[1] = self.data["prior"][:, 2].sum(axis=-1)
        target = 1.
        best = None
        best_score = np.inf
        for iteration in range(4):
            service = cost - target * denominator
            service[..., -1] = -scale
            rhs = target * constant_denominator - constant
            constraints = vstack((base_constraints, service.reshape(12, -1)), format="csr")
            upper = np.concatenate((base_rhs, rhs.ravel()))
            with catch_warnings():
                filterwarnings("ignore", message="Unrecognized options detected", category=OptimizeWarning)
                result = linprog(
                    objective, A_eq=flow, b_eq=source,
                    A_ub=constraints, b_ub=upper,
                    bounds=bounds, method="highs-ipm",
                    options={"threads": 1, "primal_feasibility_tolerance": 1e-9,
                             "dual_feasibility_tolerance": 1e-9,
                             "ipm_optimality_tolerance": 1e-10},
                )
                if not result.success and best is None:
                    result = linprog(
                        objective, A_eq=flow, b_eq=source, A_ub=constraints,
                        b_ub=upper, bounds=bounds, method="highs-ds",
                        options={"threads": 1, "primal_feasibility_tolerance": 1e-9,
                                 "dual_feasibility_tolerance": 1e-9},
                    )
            if not result.success:
                if best is None:
                    raise RuntimeError(f"Unable to optimize scanner policy: {result.message}")
                break

            plan = np.maximum(result.x, 0)
            plan[-1] = 0
            numerators = constant + cost @ plan
            denominators = constant_denominator + denominator @ plan
            if not len(release):
                best = plan
                break
            ratios = np.divide(numerators, denominators, out=np.full_like(numerators, np.inf),
                               where=denominators > 0)
            score = ratios.max()
            if best is None or score < best_score:
                best, best_score = plan, score
            if score <= 1 - 1e-8 or abs(score - target) <= 1e-8 or not np.isfinite(score):
                break
            # If the unit target cannot be met, check the regime ceiling before
            # refining the largest ratio by updating the linearized target.
            target = min(score, 1.018 - 1e-8) if iteration == 0 else score
            scale = np.maximum(denominators, 1e-8)

        scan_plan = np.zeros((len(stop), 5))
        enabled = acquire >= 0
        scan_plan[:, :4][enabled] = best[acquire[enabled]]
        scan_plan[groups[1:], 4] = best[stop[groups[1:]]]
        totals = scan_plan.sum(axis=1)
        missing = totals == 0
        scan_plan[missing, 4] = 1
        scan_plan /= scan_plan.sum(axis=1, keepdims=True)
        group = self._group
        policy = np.zeros((len(group), 6))
        policy[:, 1:5] = scan_plan[group, :4]
        end = scan_plan[group, 4]
        release_group = group[release_rows]
        stop_mass = best[stop[release_group]]
        fraction = np.divide(best[release], stop_mass, out=np.zeros_like(stop_mass),
                             where=stop_mass > 0)
        policy[release_rows, 0] = end[release_rows] * np.minimum(1, fraction)
        policy[:, 5] = end - policy[:, 0]
        return policy
