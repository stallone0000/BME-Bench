"""Fit an influence model on a fixed sparse support."""

import numpy as np
import scipy.linalg as la


def response_banks(case):
    b, h, w = case["shape"]
    y, z = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    profiles = np.column_stack((np.ones(h * w), np.exp(-1.8 * (z*z + y*y)).ravel(),
                                z.ravel(), y.ravel()))
    profiles /= np.linalg.norm(profiles, axis=0)
    fields = np.kron(np.eye(b), profiles)

    organ = np.zeros((len(case["region"]), 16))
    for label in range(4):
        mask = case["region"] == label
        vol = case["cc"][mask]
        xyz = case["xyz"][mask]
        centered = xyz - np.average(xyz, weights=vol, axis=0)
        block = vol[:, None] * np.column_stack((np.ones(vol.size), centered))
        norms = np.linalg.norm(block, axis=0)
        organ[mask, 4 * label:4 * label + 4] = block / np.where(norms > 0, norms, 1)
    return fields, organ



class ResponseCoordinates:
    """Precondition factor coordinates in the response directions."""

    def __init__(self, bank, normal, weight):
        projected = bank - np.outer(normal, normal @ bank)
        basis, singular, _ = la.svd(projected, full_matrices=False, check_finite=False)
        # Zero singular values can have arbitrary singular vectors.
        nonzero = singular > 1e-12
        self.basis = basis[:, nonzero]
        self.scale = np.sqrt(1 + weight * singular[nonzero]**2)
        self.normal = normal

    def _change(self, matrix, delta):
        return matrix + self.basis @ (delta[:, None] * (self.basis.T @ matrix))

    def encode(self, matrix):
        return self._change(matrix, self.scale - 1)

    def decode(self, matrix):
        result = self._change(matrix, 1 / self.scale - 1)
        return result - np.outer(self.normal, self.normal @ result)


def direction(vector, fallback):
    size = np.linalg.norm(vector)
    if size > 0:
        return vector / size
    return fallback / np.linalg.norm(fallback)


def kernel_initialization(full, left, right, rows, cols):
    """Complete the low-rank kernel with a few unweighted masked updates."""
    rank = right.shape[0]
    rotation, values, right = la.svd(right, full_matrices=False, check_finite=False)
    left = (left @ rotation) * values
    rng = np.random.default_rng(0)
    probes = rng.standard_normal((right.shape[1], rank + 4))
    for _ in range(18):
        model = left @ right
        sparse = np.maximum(full[rows, cols] - model[rows, cols], 0)
        field = full.copy()
        field[rows, cols] -= sparse
        basis = np.column_stack((right.T, probes))
        q, _ = np.linalg.qr(field @ basis, mode="reduced")
        q, _ = np.linalg.qr(field.T @ q, mode="reduced")
        u, singular, vt = la.svd(field @ q, full_matrices=False, check_finite=False)
        left = u[:, :rank] * singular[:rank]
        right = vt[:rank] @ q.T
    return sparse, left, right


def fit(case, S, full, initial_left, initial_right, plan, derivative):
    from scipy.optimize import fmin_l_bfgs_b

    rows = np.repeat(np.arange(S.shape[0]), np.diff(S.indptr))
    cols = S.indices
    m, n = S.shape
    rank = initial_right.shape[0]
    fields, organs = response_banks(case)
    norm = np.linalg.norm(full)
    if norm == 0:
        return np.zeros_like(S.data), np.zeros_like(initial_left), np.zeros_like(initial_right)

    full = full / norm
    initial_error = full - (initial_left / norm) @ initial_right
    initial_error[rows, cols] -= S.data / norm
    if np.linalg.norm(initial_error) < 1e-11:
        return bounded_factors(S.data / norm, initial_left / norm, initial_right, norm, rank)
    p = direction(plan, np.ones(n))
    q = direction(derivative, organs[:, 0])
    full_forward = full @ p
    full_adjoint = q @ full
    field_scale = max(np.linalg.norm(full @ fields), 1e-12)
    organ_scale = max(np.linalg.norm(organs.T @ full), 1e-12)
    goals = np.array([0.03655, 0.01070, 0.00335])
    field_weight = (goals[0] / (goals[1] * field_scale))**2
    organ_weight = (goals[0] / (goals[2] * organ_scale))**2

    sparse, left, right = kernel_initialization(
        full, initial_left / norm, initial_right, rows, cols,
    )

    def anchors(sparse):
        forward = full_forward - np.bincount(rows, sparse * p[cols], minlength=m)
        adjoint = full_adjoint - np.bincount(cols, sparse * q[rows], minlength=n)
        return forward, adjoint, q @ forward

    forward, adjoint, intersection = anchors(sparse)
    if rank == 1:
        if abs(intersection) > 1e-8 * max(np.linalg.norm(forward), 1e-12):
            left, right, sparse = rank_one(
                full, sparse, anchors, p, q, rows, cols, fields, organs,
                field_weight, organ_weight, norm,
            )
        else:
            along_plan = (right @ p)[0]
            if abs(along_plan) > 1e-8:
                left, right = forward[:, None], right / along_plan
        return bounded_factors(sparse, left, right, norm, rank)

    free_rank = min(rank, m, n) - 2
    left_coords = ResponseCoordinates(organs, q, organ_weight)
    right_coords = ResponseCoordinates(fields, p, field_weight)
    sparse_scale = np.sqrt(
        1 + field_weight * np.sum(fields**2, axis=1)[cols]
        + organ_weight * np.sum(organs**2, axis=1)[rows],
    )

    def initial_coordinates(use_kernel):
        # A rank-r completion with exact forward and adjoint responses is
        # represented using two anchor factors and r-2 free factors.
        if use_kernel:
            # Rotate the kernel factors so that only the first carries the
            # forward response and only the first two carry the adjoint.
            along_plan = right @ p
            square = along_plan @ along_plan
            if square > 1e-14:
                first_right = (along_plan @ right) / square
                rest = left - np.outer(left @ along_plan, along_plan / square)
                along_adjoint = q @ rest
                adjoint_square = along_adjoint @ along_adjoint
                if adjoint_square > 1e-14:
                    second_left = (rest @ along_adjoint) / adjoint_square
                    leftover = (rest - np.outer(second_left, along_adjoint)) @ right
                    return first_right, second_left, leftover

        first_right = p.copy()
        second_right = adjoint - intersection * p
        leftover = full - np.outer(forward, p) - np.outer(q, second_right)
        leftover[rows, cols] -= sparse
        second_left = q + leftover @ second_right / max(second_right @ second_right, 1e-14)
        leftover -= np.outer(second_left - q, second_right)
        return first_right, second_left, leftover

    forward_scale = max(np.linalg.norm(forward), 0.004)
    adjoint_scale = max(np.linalg.norm(adjoint - intersection * p), 0.004)
    ns = sparse.size
    left_start = ns + m + n
    right_start = left_start + m * free_rank

    def pack(use_kernel):
        first_right, second_left, leftover = initial_coordinates(use_kernel)
        if free_rank:
            matrix = leftover if use_kernel else left_coords.encode(leftover)
            u, sv, vt = la.svd(matrix, full_matrices=False, check_finite=False)
            balanced = np.sqrt(sv[:free_rank])
            unscaled_left = u[:, :free_rank] * balanced
            if not use_kernel:
                unscaled_left = left_coords.decode(unscaled_left)
            unscaled_right = vt[:free_rank].T * balanced
        else:
            unscaled_left = np.empty((m, 0))
            unscaled_right = np.empty((n, 0))
        return np.concatenate((
            sparse * sparse_scale,
            left_coords.encode((second_left - q)[:, None]).ravel() * adjoint_scale,
            right_coords.encode((first_right - p)[:, None]).ravel() * forward_scale,
            left_coords.encode(unscaled_left).ravel(), right_coords.encode(unscaled_right).ravel(),
        ))

    exponent = 2

    def objective(params, output=False):
        values = params[:ns] / sparse_scale
        l = left_coords.decode(params[ns:ns + m, None]).ravel() / adjoint_scale
        z = right_coords.decode(params[ns + m:left_start, None]).ravel() / forward_scale
        u = left_coords.decode(params[left_start:right_start].reshape(m, free_rank))
        v = right_coords.decode(params[right_start:].reshape(n, free_rank))

        a, b, c = anchors(values)
        first_right = p + z
        second_left = q + l
        second_right = b - c * first_right
        fitted_left = np.column_stack((a, second_left, u))
        fitted_right = np.vstack((first_right, second_right, v.T))
        error = full - fitted_left @ fitted_right
        error[rows, cols] -= values
        field_error = error @ fields
        organ_error = organs.T @ error
        ratios = np.array([
            np.linalg.norm(error), np.linalg.norm(field_error) / field_scale,
            np.linalg.norm(organ_error) / organ_scale,
        ]) / goals
        if output:
            return values, fitted_left, fitted_right, ratios

        # An initial least-squares pass finds useful factor directions. The
        # subsequent norm gives increased weight to the least accurate metric.
        if exponent:
            total = max(np.sum(ratios**exponent), 1e-60)
            loss = total**(2 / exponent)
            weights = ratios**(exponent - 2) * total**(2 / exponent - 1)
        else:
            excess = np.maximum(ratios - 0.97, 0)
            loss = 0.08 * (ratios @ ratios) + 8 * (excess @ excess)
            weights = 0.08 + 8 * excess / np.maximum(ratios, 1e-30)
        grad = (weights[0] * error + weights[1] * field_weight * (field_error @ fields.T)
                + weights[2] * organ_weight * (organs @ organ_error))

        db = second_left @ grad
        da = grad @ first_right - q * (db @ first_right)
        ds = grad[rows, cols] - da[rows] * p[cols] - q[rows] * db[cols]
        dl = grad @ second_right
        dz = a @ grad - c * db
        du = grad @ v
        dv = grad.T @ u
        gradient = -np.concatenate((
            ds / sparse_scale,
            left_coords.decode(dl[:, None]).ravel() / adjoint_scale,
            right_coords.decode(dz[:, None]).ravel() / forward_scale,
            left_coords.decode(du).ravel(), right_coords.decode(dv).ravel(),
        ))
        return 0.5 * goals[0]**2 * loss, gradient

    params = min((pack(True), pack(False)), key=lambda seed: objective(seed)[0])
    bounds = [(0, hi) for hi in 10000 / norm * sparse_scale]
    bounds.extend([(None, None)] * (params.size - ns))
    best = None
    best_score = np.inf
    # Bound dense work at the largest contract dimensions while allowing
    # additional refinement on smaller cases.
    effort = min(1.0, (300_000 / full.size)**0.5)
    stages = [(round(effort * iterations), power)
              for iterations, power in ((130, 2), (160, 6), (170, 12), (160, 0))]
    polish = min(500, round(8_000_000 / full.size))
    stages.extend([(polish, 0), (polish, 0)])
    for iterations, power in stages:
        if power == 0 and (np.min(ratios) > 1.02 or np.max(ratios) > 1.35):
            break
        exponent = power
        params, _, _ = fmin_l_bfgs_b(
            objective, params, bounds=bounds, m=8, maxiter=iterations, factr=3e3, pgtol=1e-9,
        )
        values, fitted_left, fitted_right, ratios = objective(params, output=True)
        score = np.max(ratios) + 0.05 * np.mean(ratios)
        if score < best_score:
            best = values, fitted_left, fitted_right
            best_score = score
        if np.max(ratios) < 0.96:
            break
    return bounded_factors(*best, norm, rank)


def bounded_factors(sparse, left, right, norm, rank):
    """Balance the factor columns and keep the transmitted arrays in range."""
    left = left * norm
    left_max = np.max(np.abs(left), axis=0)
    right_max = np.max(np.abs(right), axis=1)
    scale = np.sqrt(np.divide(right_max, left_max, out=np.ones_like(left_max), where=left_max > 0))
    scale[scale == 0] = 1
    left = np.clip(left * scale, -10000, 10000)
    right = np.clip(right / scale[:, None], -10000, 10000)
    pad = rank - right.shape[0]
    return (np.clip(sparse * norm, 0, 10000),
            np.pad(left, ((0, 0), (0, pad))),
            np.pad(right, ((0, pad), (0, 0))))


def rank_one(full, sparse, anchors, p, q, rows, cols, fields, organs,
             field_weight, organ_weight, norm):
    """Fit the sparse values when exact plan responses fix the rank-one term."""
    from scipy.optimize import fmin_l_bfgs_b

    _, _, pivot = anchors(sparse)
    sign = np.sign(pivot)
    minimum = abs(pivot) * 1e-4
    scale = np.sqrt(1 + field_weight * np.sum(fields**2, axis=1)[cols]
                    + organ_weight * np.sum(organs**2, axis=1)[rows])

    def objective(params):
        values = params / scale
        a, b, c = anchors(values)
        if sign * c < minimum:
            # The rank-one completion has a pole at zero intersection.
            distance = minimum - sign * c
            return 1e12 * (1 + distance), 1e12 * sign * q[rows] * p[cols] / scale
        t = b / c
        error = full - np.outer(a, t)
        error[rows, cols] -= values
        ep = error @ fields
        ge = organs.T @ error
        cost = np.linalg.norm(error)**2 + field_weight * np.linalg.norm(ep)**2
        cost += organ_weight * np.linalg.norm(ge)**2
        grad = error + field_weight * (ep @ fields.T) + organ_weight * (organs @ ge)
        db = (a / c) @ grad
        da = grad @ t - q * (db @ t)
        ds = grad[rows, cols] - da[rows] * p[cols] - q[rows] * db[cols]
        return cost / 2, -ds / scale

    if sparse.size:
        bounds = [(0, hi) for hi in 10000 / norm * scale]
        params, _, _ = fmin_l_bfgs_b(
            objective, sparse * scale, bounds=bounds, maxiter=250, m=8, pgtol=1e-9,
        )
        sparse = params / scale
    a, b, c = anchors(sparse)
    return a[:, None], (b / c)[None, :], sparse


def plan_check(case, support, full, differences, model):
    """Check plan transfer and retain the solve recipe for a possible refit."""
    from ._planning import solve_plan

    data, left, right = model
    sparse = support.copy()
    sparse.data = data
    combined = sparse.toarray() + left @ right
    plan, _, recipe = solve_plan(case, combined, differences, include_recipe=True)
    if not np.any(plan > 0):
        return np.inf, recipe
    reference = full @ plan
    estimate = sparse @ plan + left @ (right @ plan)
    discrepancy = np.linalg.norm(estimate - reference) / max(np.linalg.norm(reference), 1e-30)
    limits = case["max_gy"][case["region"]] / case["rx"]
    violation = max(np.max(reference - limits), np.max(estimate - limits), -np.min(estimate))
    target = reference[case["region"] == 0]
    ordered = np.sort(target)
    coverage_violation = max(0.75 - ordered[0], 0.90 - ordered[ordered.size // 10])
    for label in (1, 2):
        mask = case["region"] == label
        limit = case["mean_gy"][label - 1] / case["rx"]
        violation = max(violation, np.average(reference[mask], weights=case["cc"][mask]) - limit,
                        np.average(estimate[mask], weights=case["cc"][mask]) - limit)
    rms = np.linalg.norm(target - 1) / np.sqrt(target.size)
    qx, qy = differences
    burden = np.sqrt(sum(
        weight * np.mean(reference[case["region"] == label]**2)
        for label, weight in enumerate((0.40, 0.32, 0.28), 1)
    ) + 1.2 * np.mean((qx @ plan)**2) + 0.8 * np.mean((qy @ plan)**2))
    # Matrices with a good transfer need no further optimization.
    score = max(discrepancy / 0.00040, 1 + 100 * (violation - 1e-7),
                1 + 100 * coverage_violation, rms / 0.065, burden / 0.438)
    return score, recipe


def response_score(case, support, full, model):
    """Return the largest fraction of the per-case response error limits."""
    fields, organs = response_banks(case)
    data, left, right = model
    error = full - left @ right
    rows = np.repeat(np.arange(full.shape[0]), np.diff(support.indptr))
    error[rows, support.indices] -= data
    return max(np.linalg.norm(error) / max(0.0385 * np.linalg.norm(full), 1e-30),
               np.linalg.norm(error @ fields) / max(0.0122 * np.linalg.norm(full @ fields), 1e-30),
               np.linalg.norm(organs.T @ error) / max(0.00405 * np.linalg.norm(organs.T @ full), 1e-30))
