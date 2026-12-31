sed -i '/        risk = self.get_R_matrix(times\[deaths\]) if bool(deaths.all()) else (/,+2c\        risk = times[None, :] >= times[deaths, None]' survival.py
sed -i '/        for _ in range(13):/i\        previous_fits = [coefficient, coefficient]' survival.py
sed -i '/                if fits or _:/,+3c\                previous = previous_fits[len(fits)]' survival.py
cat >> survival.py <<'PY'


def _biology(central):
    """Separate the strong stream factors from coordinate-scale variation."""
    n, streams, width = central.shape
    blocks = []
    minor = np.zeros((streams * width, streams * width))
    for stream in range(streams):
        features = central[:, stream] - central[:, stream].mean(axis=0)
        eigenvalue, eigenvector = np.linalg.eigh(features.T @ features / n)
        if eigenvalue[-1] <= 1e-12:
            rank = 0
        else:
            ratios = eigenvalue[1:] / np.maximum(eigenvalue[:-1], eigenvalue[-1] * 1e-6)
            split = np.argmax(ratios)
            rank = width - 1 - split if ratios[split] > 4 else width
        split = width - rank
        basis = eigenvector[:, split:] * np.sqrt(np.maximum(eigenvalue[split:], 1e-10))
        block = np.zeros((streams * width, rank))
        region = slice(stream * width, (stream + 1) * width)
        block[region] = basis
        blocks.append(block)
        small = (eigenvector[:, :split] * np.maximum(eigenvalue[:split], 0)) @ eigenvector[:, :split].T
        minor[region, region] = small
    return np.concatenate(blocks, axis=1), minor


def _patient_model(model, biology, minor, center):
    coefficient, technical, variance, rate, broad = model
    channels = len(center)
    width = coefficient.shape[1] - 1
    transform = np.zeros((channels, channels))
    for start in range(0, channels, width):
        region = slice(start, start + width)
        transform[region, region] = coefficient[region, 1:]
    offset = coefficient[:, 0] + transform @ center
    loading = np.column_stack((transform @ biology, technical))
    cross = minor @ transform.T
    local_minor = transform @ cross
    return offset, loading, cross, local_minor, variance, rate, broad


def _infer_patients(data, observed, model, prior, initial):
    offset, loading, _, local_minor, noise, rate, broad = model
    mean, covariance = prior
    rank = len(mean)
    prior_precision = np.eye(loading.shape[1])
    prior_precision[:rank, :rank] = np.linalg.inv(covariance)
    residual = np.where(observed, data - offset - mean @ loading[:, :rank].T, 0)
    variance = noise + np.diag(local_minor)
    if initial is None:
        adjusted = residual
        for expansion in (25, 12, 6, 3):
            soft = variance * expansion
            precision = observed / (soft * np.sqrt(1 + adjusted**2 / (4 * soft)))
            factor, _, _, _ = _gaussian_posterior(residual, precision, loading, prior_precision)
            adjusted = residual - factor @ loading.T
    else:
        shifted = initial.copy()
        shifted[:, :rank] -= mean
        adjusted = residual - shifted @ loading.T
    for expansion in ((2.5, 1.5, 1, 1, 1, 1, 1, 1) if initial is None else (1, 1, 1, 1, 1)):
        good, _ = _mixture(adjusted, variance * expansion, broad, rate)
        precision = observed * (good / (variance * expansion) + (1 - good) / broad)
        factor, posterior, uncertainty, information = _gaussian_posterior(residual, precision, loading, prior_precision)
        adjusted = residual - factor @ loading.T
    _, evidence = _mixture(adjusted, variance, broad, rate)
    penalty = ((factor @ prior_precision) * factor).sum(axis=1)
    volume = np.linalg.slogdet(information)[1] + np.linalg.slogdet(covariance)[1]
    evidence = (evidence * observed).sum(axis=1) - 0.5 * (penalty + volume)
    # Predict each cell using the other cells before estimating its fault probability.
    cavity = np.maximum(1 - precision * uncertainty, 0.015)
    predictive_variance = uncertainty / cavity
    good, _ = _mixture(adjusted / cavity, variance + predictive_variance, broad + predictive_variance, rate)
    factor[:, :rank] += mean
    return factor, posterior[:, :rank, :rank], evidence, good


def _reconstruct(data, observed, model, prior, good, biology, center):
    offset, loading, cross, local_minor, noise, _, broad = model
    mean, covariance = prior
    rank = len(mean)
    technical = loading[:, rank:]
    biologic = loading[:, :rank]
    cov_factor_local = covariance @ biologic.T
    local_cov = local_minor + technical @ technical.T + biologic @ cov_factor_local
    central_cov = cross + biology @ cov_factor_local
    result = []
    for start in range(0, len(data), 256):
        batch = slice(start, start + 256)
        available = observed[batch]
        probability = good[batch]
        residual = np.where(available, data[batch] - offset - biologic @ mean, 0)
        precision = probability / noise + (1 - probability) / broad
        system = local_cov * (available[:, None, :] & available[:, :, None])
        diagonal = np.arange(len(offset))
        system[:, diagonal, diagonal] += 1 / precision
        update = np.linalg.solve(system, residual[..., None])[..., 0]
        result.append(center + biology @ mean + update @ central_cov.T)
    return np.concatenate(result)


def _transfer(central, local, x):
    panel = local.reshape(len(local), -1)
    design, identity = _design(central)
    if np.array_equal(central, local):
        return np.clip(x, -12, 12)
    candidates = _panel_starts(design, identity, panel)
    _, fitted = max((_fit_panel(design, identity, panel, *candidate) for candidate in candidates), key=lambda result: result[0])
    biology, minor = _biology(central)
    center = central.reshape(len(central), -1).mean(axis=0)
    models = [_patient_model(model, biology, minor, center) for model in fitted]
    patient = x.reshape(len(x), -1)
    observed = np.isfinite(patient)
    result = np.empty_like(patient)
    rank = biology.shape[1]
    unit = np.eye(rank)
    # A separate factor distribution and version frequency can follow each cohort.
    cohorts = (slice(0, 1024), slice(1024, None)) if len(x) > 1024 else (slice(None),)
    for cohort in cohorts:
        data = patient[cohort]
        mask = observed[cohort]
        priors = [(np.zeros(rank), unit * 3) for _ in models]
        initial = [None for _ in models]
        version = np.full(len(models), 1 / len(models))
        for iteration in range(4):
            fit = [_infer_patients(data, mask, model, prior, seed)
                   for model, prior, seed in zip(models, priors, initial)]
            evidence = np.column_stack([entry[2] for entry in fit]) + np.log(version)
            probability = np.exp(evidence - logsumexp(evidence, axis=1, keepdims=True))
            if iteration == 3:
                break
            initial = [entry[0] for entry in fit]
            version = (probability.sum(axis=0) + 2) / (len(data) + 2 * len(models))
            updated = []
            for (factor, posterior, _, _), share in zip(fit, probability.T):
                factor = factor[:, :rank]
                count = share.sum() + 16
                mean = share @ factor / count
                centered = factor - mean
                covariance = ((centered.T * share) @ centered + np.einsum('n,nij->ij', share, posterior)
                              + 16 * (unit + np.outer(mean, mean))) / count
                updated.append((mean, covariance))
            priors = updated
        restored = [_reconstruct(data, mask, model, prior, entry[3], biology, center)
                    for model, prior, entry in zip(models, priors, fit)]
        result[cohort] = sum(values * share[:, None] for values, share in zip(restored, probability.T))
    return np.where(observed, np.clip(result, -12, 12), np.nan).reshape(x.shape)


def restore_joint(central, local, x):
    """Transfer observed descriptors to the central scale without changing support."""
    with threadpool_limits(limits=1, user_api='blas'):
        return _transfer(central, local, x)
PY
