"""Compare singlet genotypes to parental mixtures at allele dosage 0, 1 and 2."""

import numpy as np


def _parent_pairs(genotypes):
    # Equivalent genotypes need one representative for detection. Keep all
    # representatives tied to their input indices for deterministic output.
    profiles, representatives, counts = np.unique(
        genotypes.T, axis=0, return_index=True, return_counts=True
    )
    a, b = np.triu_indices(len(profiles), 1)
    return profiles, representatives[a], representatives[b], a, b, counts


def score_doublets(model, genotypes, singlets, *, detect, contaminated=False):
    """Return barcode -> best distinct parental pair, using global column indices."""
    m, n = genotypes.shape
    if len(singlets) < 2:
        return {}
    profile, first, second, a, b, counts = _parent_pairs(genotypes[:, singlets])
    first, second = singlets[first], singlets[second]
    if not len(a):
        return {}

    targets = singlets if detect else np.setdiff1d(np.arange(n), singlets)
    if not len(targets):
        return {}

    odds = model.log_odds()
    if detect:
        # Exclude mutations whose entire positive evidence comes from the
        # barcode being tested. They carry no information about its parents.
        positive = (genotypes[:, singlets] > 0) & (odds[:, singlets] > 1.2)
        support = positive.sum(axis=1, keepdims=True) - positive
        weights = support > 0
    else:
        weights = np.ones((m, len(targets)), dtype=bool)
    reference = (odds[:, targets] * weights).astype(np.float32)
    single = np.maximum(0.0, np.max(profile.astype(np.float32) @ reference, axis=0))
    evidence = ((odds[:, targets] > 1.4) & weights).astype(np.float32)
    recurrent = ((odds[:, targets] > 4.0) & (support >= 2)).astype(np.float32) if (
        detect and contaminated
    ) else None

    # Fit a small nuisance grid. The dosage model is shared across pairs, so
    # all pairs for a barcode can be scored with dense matrix products.
    cohort_rho = np.median(model.rho[singlets])
    settings = [(0.10, max(3.0, cohort_rho)), (0.29, np.clip(cohort_rho, 4.0, 35.0)),
                (0.47, np.clip(cohort_rho, 2.0, 15.0))]
    dosage_odds = []
    for dropout, rho in settings:
        one, two = model.doublet_odds(dropout, rho)
        dosage_odds.append((one[:, targets] * weights, two[:, targets] * weights))
    dosage_odds = np.concatenate(
        [np.concatenate(states, axis=1) for states in dosage_odds], axis=1
    ).astype(np.float32)

    best = np.full(len(targets), -np.inf)
    best_pair = np.zeros(len(targets), dtype=np.int64)
    for start in range(0, len(a), 768):
        stop = min(len(a), start + 768)
        left, right = profile[a[start:stop]], profile[b[start:stop]]
        shared = (left & right).astype(np.float32)
        exclusive = (left ^ right).astype(np.float32)
        score = np.full((stop - start, len(targets)), -np.inf, dtype=np.float32)
        for k in range(len(settings)):
            at_one = dosage_odds[:, 2 * k * len(targets):(2 * k + 1) * len(targets)]
            at_two = dosage_odds[:, (2 * k + 1) * len(targets):(2 * k + 2) * len(targets)]
            np.maximum(score, exclusive @ at_one + shared @ at_two, out=score)
        if detect:
            # Require positive evidence for both private branches of the
            # proposed parents. A dosage shift on a shared branch is insufficient.
            left_only = (left & ~right.astype(bool)).astype(np.float32)
            right_only = (right & ~left.astype(bool)).astype(np.float32)
            support_left = left_only @ evidence
            support_right = right_only @ evidence
            union_advantage = (exclusive + shared) @ reference - single
            valid = (support_left >= 2) & (support_right >= 2)
            if recurrent is not None:
                # A short branch can have one observed marker at a doublet.
                # Rescue it only with independent recurrence and strong
                # evidence for the other branch.
                valid |= (((left_only @ recurrent >= 1) & (support_right >= 4))
                          | ((right_only @ recurrent >= 1) & (support_left >= 4)))
            valid &= union_advantage > 0.0
            single_left = counts[a[start:stop], None] == 1
            single_right = counts[b[start:stop], None] == 1
            valid &= ~(single_left & (first[start:stop, None] == targets))
            valid &= ~(single_right & (second[start:stop, None] == targets))
            score = np.where(valid, score - single, -np.inf)
        row = np.argmax(score, axis=0)
        value = score[row, np.arange(len(targets))]
        better = value > best
        best[better] = value[better]
        best_pair[better] = start + row[better]

    if detect:
        # The search includes many pairs and a small dosage parameter grid.
        # After a cohort has independently established contamination,
        # weak candidates compete against profiles refit without those cells.
        prior_penalty = 0.0 if contaminated else 2.0
        cutoff = max(7.0 if contaminated else 8.5, np.log(len(a)) + prior_penalty)
        selected = np.flatnonzero(best > cutoff)
        if len(selected) > len(singlets) - 2:
            selected = selected[np.argsort(-best[selected], kind="stable")[:len(singlets) - 2]]
        return {int(targets[i]): (int(first[best_pair[i]]), int(second[best_pair[i]]))
                for i in selected}

    return {int(target): (int(first[pair]), int(second[pair]))
            for target, pair in zip(targets, best_pair)}
