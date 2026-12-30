"""Convex planning in prescription-normalized dose and fluence units."""

import clarabel
import numpy as np
import scipy.sparse as sp


def solve_plan(case, influence, differences, *, recipe=None, include_recipe=False):
    """Return normalized fluence and the dose derivative of its Lagrangian."""
    region = case["region"]
    target = np.flatnonzero(region == 0)
    rx = case["rx"]
    cap = case["cap"] * case["fractions"] / rx
    m, n = influence.shape
    mt = target.size
    scale = min(cap, 1 / max(np.mean(influence[target].sum(axis=1)), 1e-12))
    beam = influence * scale

    dose_weight = np.zeros(m)
    for label, weight in enumerate((0.40, 0.32, 0.28), 1):
        mask = region == label
        dose_weight[mask] = weight / np.count_nonzero(mask)
    qx, qy = differences
    smoothness = 1.2 / qx.shape[0] * (qx.T @ qx) + 0.8 / qy.shape[0] * (qy.T @ qy)
    burden = beam.T @ (dose_weight[:, None] * beam) + scale**2 * smoothness.toarray()

    volume_rows = np.zeros((2, m))
    for j, label in enumerate((1, 2)):
        mask = region == label
        volumes = case["cc"][mask]
        volume_rows[j, mask] = volumes / volumes.sum()
    organ_limits = case["mean_gy"] / rx
    dose_limits = (case["max_gy"] / rx)[region]
    count_cold = mt // 10
    floor = 0.75055
    coverage = 0.90055
    reserve = 0.00035
    upper = dose_limits - np.minimum(reserve, 0.002 * dose_limits)
    means = organ_limits - np.minimum(reserve / 2, 0.002 * organ_limits)

    # Only rows with a signed coefficient can violate the nonnegative-dose
    # constraint. The other voxel constraints are added as needed.
    signed = np.flatnonzero(np.any(beam < 0, axis=1))
    voxel_ids = np.concatenate((np.arange(m), signed, target))
    signs = np.concatenate((np.ones(m), -np.ones(signed.size + mt)))
    voxel_bounds = np.concatenate((upper, np.zeros(signed.size), np.full(mt, -floor)))

    target_affine = np.column_stack((beam[target], np.ones(mt))) / np.sqrt(mt)
    if mt > n + 1:
        orthogonal, target_affine = np.linalg.qr(target_affine, mode="reduced")
    else:
        orthogonal = None

    eye = sp.eye(n, format="csc")
    means_matrix = sp.csc_matrix(volume_rows @ beam)
    bounds_matrix = sp.vstack((eye, -eye, means_matrix), format="csc")
    coordinate_limits = np.concatenate((np.full(n, cap / scale), np.zeros(n), means))
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.max_threads = 1
    settings.tol_feas = 2e-9
    settings.tol_gap_abs = 2e-9
    settings.tol_gap_rel = 2e-9

    def solve(covered, target_goal, seed=None, phase_one=False, relaxed=False, emphasis=3.5):
        # The last coordinates are the target RMS and its excess over the goal.
        # The feasibility pass also includes a shortfall for each target voxel.
        size = n + 2 + (mt if phase_one else 0)

        def extend(matrix):
            return sp.hstack((sp.csc_matrix(matrix),
                              sp.csc_matrix((matrix.shape[0], size - n))), format="csc")

        bounds = voxel_bounds.copy()
        target_bounds = bounds[-mt:]
        if relaxed:
            target_bounds.fill(0)
        target_bounds[np.isin(target, covered)] = -coverage

        excess = sp.csc_matrix(([1.0, -1.0, -1.0],
                                ([0, 0, 1], [n, n + 1, n + 1])), shape=(2, size))
        fixed_matrices = [extend(bounds_matrix), excess]
        fixed_limits = [coordinate_limits, np.array([target_goal, 0.0])]
        if phase_one:
            shortfall = sp.eye(mt, format="csc")
            fixed_matrices.extend([
                sp.hstack((sp.csc_matrix(-beam[target]), sp.csc_matrix((mt, 2)), -shortfall)),
                sp.hstack((sp.csc_matrix((mt, n + 2)), -shortfall)),
            ])
            fixed_limits.extend([np.full(mt, -coverage), np.zeros(mt)])
        fixed_matrix = sp.vstack(fixed_matrices, format="csc")
        fixed_limit = np.concatenate(fixed_limits)

        rms_row = sp.csc_matrix(([-1.0], ([0], [n])), shape=(1, size))
        rms_matrix = sp.vstack((rms_row, extend(-target_affine[:, :n])), format="csc")
        rms_limit = np.concatenate(([0.0], -target_affine[:, -1]))
        quadratic = sp.block_diag((2 * burden, sp.csc_matrix((size - n, size - n))), format="csc")
        quadratic = sp.triu(quadratic, format="csc")
        cost = np.zeros(size)
        cost[n:n + 2] = (0.24, emphasis) if not phase_one else (0.10, 0.3)
        if phase_one:
            cost[n + 2:] = 20 / mt

        active = np.zeros(voxel_ids.size, dtype=bool)
        if seed is not None:
            active = signs * seed[voxel_ids] >= bounds - 0.001
        for iteration in range(12):
            if iteration == 11:
                active[:] = True
            active_ids = voxel_ids[active]
            active_signs = signs[active]
            voxel_matrix = extend(active_signs[:, None] * beam[active_ids])
            matrix = sp.vstack((fixed_matrix, voxel_matrix, rms_matrix), format="csc")
            limits = np.concatenate((fixed_limit, bounds[active], rms_limit))
            cones = [clarabel.NonnegativeConeT(fixed_matrix.shape[0] + active_ids.size),
                     clarabel.SecondOrderConeT(rms_limit.size)]
            solution = clarabel.DefaultSolver(
                quadratic, cost, matrix, limits, cones, settings,
            ).solve()
            if solution.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
                return None

            s = np.clip(np.asarray(solution.x[:n]) * scale, 0, cap)
            d = influence @ s
            violated = signs * d[voxel_ids] > bounds + 2e-9
            if not np.any(violated & ~active):
                break
            active |= violated

        dual = np.asarray(solution.z)
        derivative = 2 * dose_weight * d + dual[2*n:2*n + 2] @ volume_rows
        if phase_one:
            derivative[target] -= dual[2*n + 4:2*n + 4 + mt]
        start = fixed_matrix.shape[0]
        np.add.at(derivative, active_ids, active_signs * dual[start:start + active_ids.size])
        rms_dual = dual[-rms_limit.size + 1:]
        derivative[target] -= (rms_dual if orthogonal is None else orthogonal @ rms_dual) / np.sqrt(mt)
        return s, d, derivative, (covered, target_goal, phase_one, relaxed, emphasis)

    def finish(result):
        if result is None:
            empty_plan = np.zeros(n), np.zeros(m)
            return (*empty_plan, None) if include_recipe else empty_plan
        if include_recipe:
            return result[0], result[2], result[3]
        return result[0], result[2]

    if recipe is not None:
        covered, goal, phase_one, relaxed, emphasis = recipe
        return finish(solve(covered, goal, phase_one=phase_one, relaxed=relaxed, emphasis=emphasis))

    empty = np.empty(0, dtype=int)

    def good_coverage(result):
        return result is not None and np.count_nonzero(
            result[1][target] < coverage - 1e-7,
        ) <= count_cold

    def with_coverage(goal, seed=None, emphasis=3.5):
        trial = solve(empty, goal, seed, emphasis=emphasis)
        if trial is None or good_coverage(trial):
            return trial
        order = np.argsort(trial[1][target], kind="stable")
        covered = np.sort(target[order[count_cold:]])
        result = solve(covered, goal, trial[1], emphasis=emphasis)
        if result is not None:
            return result

        # Reselect the permitted cold voxels using a convex shortfall penalty
        # if the initial choice makes the target floors infeasible.
        alternate = solve(empty, goal, trial[1], phase_one=True)
        if alternate is not None:
            order = np.argsort(alternate[1][target], kind="stable")
            covered = np.sort(target[order[count_cold:]])
            result = solve(covered, goal, alternate[1], emphasis=emphasis)
            if result is not None:
                return result
            if good_coverage(alternate):
                return alternate
        return trial

    def burden_value(s):
        z = s / scale
        return np.sqrt(max(0.0, z @ burden @ z))

    goal = 0.0445
    result = with_coverage(goal)
    if result is not None:
        s, d = result[:2]
        rms = np.linalg.norm(d[target] - 1) / np.sqrt(mt)
        current_burden = burden_value(s)
        if not good_coverage(result) or (current_burden > 0.422 and rms < 0.0638):
            looser = with_coverage(0.0638, d)
            if good_coverage(looser):
                new_s, new_d = looser[:2]
                new_burden = burden_value(new_s)
                new_rms = np.linalg.norm(new_d[target] - 1) / np.sqrt(mt)
                if new_rms < 0.0647:
                    if not good_coverage(result):
                        return finish(looser)
                    improvement = current_burden - new_burden
                    if improvement > 0.004:
                        fraction = (current_burden - 0.420) / improvement
                        if 0 < fraction < 0.95:
                            compromise = with_coverage(0.0545, d)
                            if good_coverage(compromise) and burden_value(compromise[0]) < 0.437:
                                return finish(compromise)
                        if current_burden > 0.437 or improvement > 0.012:
                            return finish(looser)
        if rms > 0.046 and (current_burden < 0.390 or rms > 0.0645):
            focused = with_coverage(goal, d, emphasis=22.0)
            if good_coverage(focused):
                focused_rms = np.linalg.norm(focused[1][target] - 1) / np.sqrt(mt)
                focused_burden = burden_value(focused[0])
                if (focused_rms < rms and (focused_burden <= 0.398
                                          or (rms > 0.0645 and focused_burden < 0.437))):
                    return finish(focused)
        return finish(result)

    # Allow a best-effort plan for interface fixtures or infeasible floors.
    return finish(solve(empty, goal, relaxed=True))
