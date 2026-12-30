import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import logsumexp


def _run_terms(p, run):
    """Compute the information form of each slot's evidence about the target."""
    eeg = p["eeg"][run]
    groups, _, samples = eeg.shape
    live = p["live"][run]
    leads = int(live.sum())
    slots = p["initial"].size
    dims, _, duration = p["h"].shape
    drives = slots * dims
    response = p["h"][:, live] * p["gain"][run, live][None, :, None]
    evoked = np.zeros((slots, dims, leads, samples))
    for slot in range(slots):
        onset = 40 + slot * p["isi"]
        evoked[slot, :, :, onset:onset + duration] = response

    # Whiten the design and observations by the same stationary AR(1)
    # transform and the innovation covariance of the observed leads.
    nuisance = p["nuisance"][run][:, live]
    data = np.concatenate((evoked.reshape(drives, leads, samples),
                           nuisance, eeg[:, live]))
    rho = p["rho"]
    data[..., 1:] -= rho * data[..., :-1]
    data[..., 0] *= np.sqrt((1 - rho) * (1 + rho))
    chol = np.linalg.cholesky(p["cov"][np.ix_(live, live)])
    columns = data.shape[0]
    white = solve_triangular(
        chol, data.transpose(1, 0, 2).reshape(leads, columns * samples),
        lower=True,
    )
    white = white.reshape(leads, columns, samples).transpose(1, 0, 2)
    white = white.reshape(columns, leads * samples)
    design, observed = white[:-groups], white[-groups:]

    # In the reference model, all flash drives and nuisance coefficients
    # have independent standard normal priors.
    posterior = cho_factor(np.eye(len(design)) + design @ design.T, lower=True)
    drive_mean = cho_solve(posterior, design @ observed.T)[:drives]
    drive_mean = drive_mean.T.reshape(groups, slots, dims).swapaxes(0, 1)
    drive_cov = cho_solve(posterior, np.eye(len(design))[:, :drives])[:drives]
    slot_indices = np.arange(slots)
    drive_cov = drive_cov.reshape(slots, dims, slots, dims)
    drive_cov = drive_cov[slot_indices, :, slot_indices, :]

    # A target drive has the same marginal prior as a distractor. Given
    # its drive, the shared coordinates have mean a*drive and variance s².
    variance = p["scatter"] ** 2
    mean = np.sqrt(1 - variance) * drive_mean
    identity = np.eye(dims)
    cov = variance * identity + (1 - variance) * drive_cov
    precision = np.linalg.inv(cov)
    natural = mean @ precision
    constant = -0.5 * (np.linalg.slogdet(cov)[1][:, None]
                       + np.einsum("jnd,jnd->jn", mean, natural))
    # Divide the conditional Gaussian by the common standard normal prior
    # to get the likelihood ratio of this slot at fixed shared coordinates.
    return precision - identity, natural, constant


def _log_prob(prob):
    return np.log(prob, out=np.full_like(prob, -np.inf), where=prob > 0)


def infer(p):
    """Return exact event marginals and run-zero conditional neural means."""
    runs, groups = p["eeg"].shape[:2]
    slots = p["initial"].size
    dims = p["h"].shape[0]
    run_terms = [_run_terms(p, run) for run in range(runs)]
    precision, natural, constant = (np.stack(terms) for terms in zip(*run_terms))

    # Factor each six-run path into two triples to reuse its Gaussian sums.
    triples = np.indices((slots, slots, slots)).reshape(3, -1).T
    first_runs = np.arange(3)
    last_runs = first_runs + 3
    first_precision = np.eye(dims) + precision[first_runs, triples].sum(axis=1)
    last_precision = precision[last_runs, triples].sum(axis=1)
    first_natural = natural[first_runs, triples].sum(axis=1)
    last_natural = natural[last_runs, triples].sum(axis=1)
    first_constant = constant[first_runs, triples].sum(axis=1)
    last_constant = constant[last_runs, triples].sum(axis=1)
    a, b, c = triples.T
    transition = _log_prob(p["transition"])
    first_prior = _log_prob(p["initial"])[a] + transition[0, a, b] + transition[1, b, c]
    last_prior = transition[3, a, b] + transition[4, b, c]
    indicators = np.eye(slots)[triples].reshape(len(triples), 3 * slots)

    prefix_mass = np.full((len(triples), groups), -np.inf)
    prefix_mean = np.zeros((len(triples), groups, dims))
    suffix_marginals = np.zeros((len(triples), groups, 3 * slots))
    for idx, end in enumerate(c):
        log_prior = first_prior[idx] + transition[2, end, a] + last_prior
        valid = np.isfinite(log_prior)
        if not valid.any():
            continue

        # Integrate the shared Gaussian for every suffix and retain its
        # conditional neural mean for the subsequent mixture.
        path_precision = first_precision[idx] + last_precision[valid]
        path_natural = first_natural[idx] + last_natural[valid]
        path_mean = path_natural @ np.linalg.inv(path_precision)
        quadratic = np.einsum("pnd,pnd->pn", path_natural, path_mean)
        log_weight = (first_constant[idx] + last_constant[valid]
                      + log_prior[valid, None]
                      + 0.5 * (quadratic - np.linalg.slogdet(path_precision)[1][:, None]))
        prefix_mass[idx] = logsumexp(log_weight, axis=0)
        weights = np.exp(log_weight - prefix_mass[idx])
        prefix_mean[idx] = np.einsum("pn,pnd->nd", weights, path_mean)
        suffix_marginals[idx] = weights.T @ indicators[valid]

    weights = np.exp(prefix_mass - logsumexp(prefix_mass, axis=0))
    early = weights.T @ indicators
    late = np.einsum("pn,pnk->nk", weights, suffix_marginals)
    probabilities = np.concatenate((early, late), axis=1).reshape(groups, runs, slots)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)

    conditional = np.zeros((groups, slots, dims))
    reachable = np.isfinite(first_prior)
    for slot in range(slots):
        selected = (a == slot) & reachable
        if selected.any():
            mass = prefix_mass[selected]
            within_slot = np.exp(mass - logsumexp(mass, axis=0))
            conditional[:, slot] = np.einsum("pn,pnd->nd", within_slot, prefix_mean[selected])
    return probabilities, np.clip(conditional, -12, 12)
