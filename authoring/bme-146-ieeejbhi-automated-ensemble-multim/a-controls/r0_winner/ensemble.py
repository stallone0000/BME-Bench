# Modified for offline calibration and a limited review buffer.
import numpy as np
from scipy.optimize import linprog, minimize
from scipy.special import expit


_BLOCK_STARTS = [0, 6, 11, 17]
_BLOCK_SIZES = [6, 5, 6, 8]
_TARGET_ERROR = 0.00033
_EARLY_ERROR = 0.00027


def search_weights(val_preds, labels):
    """Fit probability weights on the adjudication cohort."""
    true_prob = val_preds[:, np.arange(len(labels)), labels]
    true_prob = true_prob / true_prob.max(axis=0)
    size = len(true_prob)

    def objective(weights):
        mixed = weights @ true_prob
        value = -np.log(mixed).mean() + 0.06 * (weights @ weights)
        gradient = 0.12 * weights - (true_prob / mixed).mean(axis=1)
        return value, gradient

    result = minimize(
        objective, np.full(size, 1.0 / size), jac=True, method="SLSQP",
        bounds=[(0, 1)] * size,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                      "jac": lambda w: np.ones_like(w)}],
        options={"ftol": 1e-14},
    )
    weights = np.maximum(0, result.x)
    weights /= weights.sum()
    # Polish using exact one-dimensional transfers if SLSQP stops on a
    # function-value tolerance before reaching the required simplex gap.
    for _ in range(2000):
        _, gradient = objective(weights)
        if weights @ gradient - gradient.min() <= 2e-9:
            break
        receive = gradient.argmin()
        give = np.where(weights > 0, gradient, -np.inf).argmax()
        limit = weights[give]
        remaining = weights.copy()
        remaining[[give, receive]] = 0
        base = remaining @ true_prob
        donor, recipient = true_prob[[give, receive]]
        direction = recipient - donor

        def derivative(step):
            mixed = base + (limit - step) * donor + (weights[receive] + step) * recipient
            with np.errstate(over="ignore"):
                return (0.12 * (weights[receive] - limit + 2 * step)
                        - (direction / mixed).mean())

        if derivative(limit) <= 0:
            step = limit
        else:
            lo, hi = 0.0, limit
            for _ in range(42):
                mid = (lo + hi) * 0.5
                if derivative(mid) > 0:
                    hi = mid
                else:
                    lo = mid
            step = (lo + hi) * 0.5
        weights[give] -= step
        weights[receive] += step
    return weights / weights.sum()


def _review_features(probability, attribution, mass):
    risk = probability[:, [1, 2, 4]].sum(axis=1)
    order = np.argsort(risk, kind="stable")
    thresholds = risk[order[np.searchsorted(mass[order].cumsum(), np.arange(1, 6) / 6)]]
    spread = np.sqrt(mass @ (risk - mass @ risk) ** 2)
    exceedance = expit((risk[:, None] - thresholds) / max(0.0001, 0.08 * spread))
    blocks = (probability, exceedance, attribution[:, :6], attribution[:, 6:])
    standardized = []
    for block in blocks:
        centered = block - mass @ block
        scale = np.maximum(1e-5, np.sqrt(mass @ centered ** 2))
        # Each block's Euclidean norm now measures its audit RMS error.
        standardized.append(centered / (scale * np.sqrt(block.shape[1])))
    return np.column_stack(standardized)


def _affine_fit(points, support):
    """Project the origin and all candidate rows onto the support's affine hull."""
    selected = points[support]
    center = selected.mean(axis=0)
    left, singular, right = np.linalg.svd(selected - center, full_matrices=False)
    keep = singular > singular[0] * 1e-12
    if np.count_nonzero(keep) != len(support) - 1:
        return None
    inverse = left[:, keep] / singular[keep]
    coordinates = ((points - center) @ right[keep].T) @ inverse.T + 1 / len(support)
    weights = (-center @ right[keep].T) @ inverse.T + 1 / len(support)
    residual = center + (weights - 1 / len(support)) @ (selected - center)
    return weights, residual, coordinates, inverse @ inverse.T


def _improve_support(points, support, weights, scores):
    """Search one-for-one support exchanges with a refit of all retained masses."""
    for _ in range(32):
        fit = _affine_fit(points, support)
        if fit is None:
            break
        fitted, residual, coordinates, curvature = fit
        if fitted.min() < -1e-12:
            break
        weights = fitted
        if _block_losses(weights @ scores[support]).max() < _EARLY_ERROR ** 2:
            break

        orthogonal = points - coordinates @ points[support]
        diagonal = curvature.diagonal()
        add_norm = np.einsum("ij,ij->i", orthogonal, orthogonal)
        inner = orthogonal @ (-residual)

        # Removing a row exposes one additional direction. Evaluate the
        # unconstrained improvement of each proposed addition in that space.
        norm = add_norm[:, None] + coordinates ** 2 / diagonal
        product = inner[:, None] + coordinates * (weights / diagonal)
        added = np.maximum(product, 0) / np.maximum(norm, 1e-28)
        gain = added * np.maximum(product, 0) - weights ** 2 / diagonal
        gain[support] = -np.inf
        candidates, removed = np.where(gain > max(1e-22, residual @ residual * 1e-9))
        if not len(candidates):
            break
        order = np.argsort(-gain[candidates, removed], kind="stable")
        found = False
        for start in range(0, len(order), 128):
            take = order[start:start + 128]
            new_rows, dropped = candidates[take], removed[take]
            new_mass = added[new_rows, dropped]
            correction = (weights[dropped] - new_mass * coordinates[new_rows, dropped])
            proposals = (weights - new_mass[:, None] * coordinates[new_rows]
                         - (correction / diagonal[dropped])[:, None] * curvature[dropped])
            proposals[np.arange(len(take)), dropped] = new_mass
            feasible = np.flatnonzero(proposals.min(axis=1) >= -1e-12)
            if len(feasible):
                best = feasible[0]
                support = support.copy()
                support[dropped[best]] = new_rows[best]
                weights = proposals[best]
                found = True
                break
        if not found:
            break
    weights = np.maximum(weights, 0)
    return support, weights / weights.sum()


def _pivot_vertices(constraints, points, support, weights, rng, steps):
    """Explore vertices while preserving the leading moment constraints."""
    tail = points[:, len(support) - 1:]
    for iteration in range(steps):
        if iteration % 8 == 0:
            try:
                coordinates = np.linalg.solve(constraints[:, support], constraints).T
            except np.linalg.LinAlgError:
                return
        # Add mass in the incoming row's affine direction until a retained
        # row reaches zero. This keeps the leading moments fixed.
        ratios = np.full_like(coordinates, np.inf)
        np.divide(weights, coordinates, out=ratios, where=coordinates > 1e-12)
        dropped = ratios.argmin(axis=1)
        step = ratios[np.arange(len(points)), dropped]
        step[support] = 0
        remainder = tail - coordinates @ tail[support]
        residuals = weights @ tail[support] + step[:, None] * remainder
        losses = np.einsum("ij,ij->i", residuals, residuals)
        losses[(step < 1e-10) | ~np.isfinite(losses)] = np.inf
        choices = np.argsort(losses, kind="stable")[:24]
        choices = choices[np.isfinite(losses[choices])]
        if not len(choices):
            return
        # Mix greedy descent with longer steps across adjacent vertices.
        breadth = (1, 3, 12, 24)[iteration % 4]
        added = rng.choice(choices[:breadth])
        replaced = dropped[added]
        direction = coordinates[added].copy()
        weights = weights - step[added] * direction
        weights[replaced] = step[added]
        support = support.copy()
        support[replaced] = added
        if iteration % 8 != 7:
            factor = coordinates[:, replaced] / direction[replaced]
            coordinates -= factor[:, None] * direction
            coordinates[:, replaced] = factor
        yield support, weights


def _block_losses(errors):
    return np.add.reduceat(errors ** 2, _BLOCK_STARTS)


def _review_loss(block_losses):
    # Penalize concentrating the mismatch in a single group.
    return block_losses.sum() + 0.5 * (block_losses @ block_losses) / _TARGET_ERROR ** 2


def _balance_weights(scores, weights):
    """Adjust masses on the final support to balance the four fidelity errors."""
    if len(weights) <= 1:
        return weights

    def objective(change):
        residual = (weights @ scores) / _TARGET_ERROR + change @ scores
        blocks = _block_losses(residual)
        gradient = 2 * (scores @ (residual * np.repeat(1 + blocks, _BLOCK_SIZES)))
        return blocks.sum() + 0.5 * (blocks @ blocks), gradient

    result = minimize(
        objective, np.zeros_like(weights), jac=True, method="SLSQP",
        bounds=[(-w / _TARGET_ERROR, None) for w in weights],
        constraints=[{"type": "eq", "fun": lambda x: x.sum(),
                      "jac": lambda x: np.ones_like(x)}],
        options={"ftol": 1e-10, "maxiter": 80},
    )
    candidate = np.maximum(0, weights + _TARGET_ERROR * result.x)
    candidate /= candidate.sum()
    if _review_loss(_block_losses(candidate @ scores)) < _review_loss(_block_losses(weights @ scores)):
        return candidate
    return weights


def reduce_panel(probability, attribution, mass, k):
    """Fit a sparse review measure on original paired examinations."""
    if k >= len(mass):
        return mass / mass.sum()

    scores = _review_features(probability, attribution, mass)
    if k == 1:
        best = np.zeros(len(mass))
        best[np.argmin([_review_loss(_block_losses(row)) for row in scores])] = 1
        return best

    rng = np.random.default_rng(8021)
    best_loss = np.inf
    best = np.zeros(len(mass))
    best_blocks = np.zeros(4)
    visited = set()
    for attempt in range(192):
        if attempt % 24 == 0:
            # Vary the projection used to propose supports when a group is
            # harder to represent. Final selection uses the same audit metric.
            block_weights = np.ones(4)
            if attempt % 48 and np.isfinite(best_loss):
                block_weights[np.argmax(best_blocks)] = 1.35
            weighted_scores = scores * np.repeat(block_weights, _BLOCK_SIZES)
            _, singular, axes = np.linalg.svd(weighted_scores, full_matrices=False)
            rank = np.count_nonzero(singular > singular[0] * 1e-12)
            dimension = min(k - 1, rank)
            points = weighted_scores @ axes[:rank].T
            leading = points[:, :dimension] / singular[:dimension]
            constraints = np.vstack((np.ones(len(mass)), leading.T))
            target = constraints @ mass
            visited.clear()
        objective = rng.standard_normal(len(mass))
        if attempt % 3 and k > 2 and np.count_nonzero(best) == k:
            keep = rng.choice(np.flatnonzero(best), size=k - rng.integers(2, min(10, k)),
                              replace=False)
            objective = np.abs(objective)
            objective[keep] = -0.15
        result = linprog(objective, A_eq=constraints, b_eq=target,
                         bounds=(0, None), method="highs-ds",
                         options={"primal_feasibility_tolerance": 1e-9})
        if not result.success:
            continue
        support = np.flatnonzero(result.x > 0)
        if len(support) > k:
            continue
        weights = result.x[support]
        vertices = [(support, weights)]
        if len(support) == k and rank >= k:
            vertices.extend(_pivot_vertices(constraints, points, support, weights, rng, 16))
        for support, weights in vertices:
            key = tuple(sorted(support))
            if key in visited:
                continue
            visited.add(key)
            if len(support) > 1 and rank >= len(support):
                support, weights = _improve_support(points, support, weights, scores)
            blocks = _block_losses(weights @ scores[support])
            loss = _review_loss(blocks)
            if loss < best_loss:
                best_loss = loss
                best_blocks = blocks
                best[:] = 0
                best[support] = weights / weights.sum()
            if best_blocks.max() < _EARLY_ERROR ** 2:
                return best

    support = np.flatnonzero(best)
    if len(support):
        best[support] = _balance_weights(scores[support], best[support])
    else:
        support = np.argsort(-mass, kind="stable")[:k]
        best[support] = mass[support] / mass[support].sum()
    return best
