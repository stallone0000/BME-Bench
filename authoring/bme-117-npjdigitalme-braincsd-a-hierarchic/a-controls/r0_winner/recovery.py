"""Robust Gaussian inversion of the calibrated observation model."""
import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.linalg.lapack import get_lapack_funcs, spotrf
from scipy.special import expit, softmax
from scipy.sparse.linalg import LinearOperator, cg


class Acquisition:
    """Whitened observation operator and parcel-wise preconditioner."""

    def __init__(self, signal, scan):
        basis = scan["basis"]
        self.times, self.parcels = signal.shape
        self.columns = basis.shape[1]
        self.nuisance = scan["nuisance"]
        self.width = self.columns + self.nuisance.shape[1]
        self.size = self.width * self.parcels
        self.basis = basis
        self.step = np.concatenate((np.diff(basis, axis=0), np.zeros_like(basis[:1])))
        self.shift = scan["shift"]
        valid = scan["valid"]
        self.time, self.row = np.nonzero(valid)
        self.indices = scan["index"][valid]
        self.sigma = scan["sigma"][valid]
        self.mix = scan["mix"][valid] / self.sigma[:, None]
        # Merge repeated sources before forming the diagonal of the precision.
        for j in range(1, self.mix.shape[1]):
            for i in range(j):
                repeated = self.indices[:, i] == self.indices[:, j]
                self.mix[repeated, i] += self.mix[repeated, j]
                self.mix[repeated, j] = 0.0
        self.source = self.time[:, None] * self.parcels + self.indices
        self.observed = self.time * self.parcels + self.row
        self.data = signal[valid] / self.sigma
        self.local_basis = basis[None] + self.shift[:, None, None] * self.step[None]
        self.local_nuisance = np.broadcast_to(
            self.nuisance[None], (self.parcels, *self.nuisance.shape)
        )

    def forward(self, parameters):
        amplitude = parameters[:, :self.columns].T
        clean = self.basis @ amplitude + (self.step @ amplitude) * self.shift
        nuisance = self.nuisance @ parameters[:, self.columns:].T
        return np.sum(clean.ravel()[self.source] * self.mix, axis=1) + (
            nuisance.ravel()[self.observed] / self.sigma
        )

    def adjoint(self, residual):
        size = self.times * self.parcels
        source = np.bincount(
            self.source.ravel(), (residual[:, None] * self.mix).ravel(), minlength=size
        ).reshape(self.times, self.parcels)
        row = np.bincount(
            self.observed, residual / self.sigma, minlength=size
        ).reshape(self.times, self.parcels)
        amplitude = source.T @ self.basis + (source.T @ self.step) * self.shift[:, None]
        return np.concatenate((amplitude, row.T @ self.nuisance), axis=1)

    def local_inverse(self, weights, prior_diagonal):
        basis = self.local_basis
        nuisance = self.local_nuisance
        l = self.columns
        shape = (self.times, self.parcels)
        size = self.times * self.parcels
        basis_weight = np.bincount(
            self.source.ravel(), (weights[:, None] * self.mix ** 2).ravel(), minlength=size
        ).reshape(shape).T
        nuisance_weight = np.bincount(
            self.observed, weights / self.sigma ** 2, minlength=size
        ).reshape(shape).T
        direct = np.sum(self.mix * (self.indices == self.row[:, None]), axis=1)
        cross_weight = np.bincount(
            self.observed, weights * direct / self.sigma, minlength=size
        ).reshape(shape).T
        precision = np.empty((self.parcels, self.width, self.width))
        precision[:, :l, :l] = basis.transpose(0, 2, 1) @ (basis * basis_weight[..., None])
        precision[:, l:, l:] = (
            nuisance.transpose(0, 2, 1) @ (nuisance * nuisance_weight[..., None])
        )
        cross = basis.transpose(0, 2, 1) @ (nuisance * cross_weight[..., None])
        precision[:, :l, l:] = cross
        precision[:, l:, :l] = cross.transpose(0, 2, 1)
        diagonal = np.arange(self.width)
        precision[:, diagonal, diagonal] += prior_diagonal
        inverse = np.linalg.inv(precision)

        basis_var = np.sum((basis @ inverse[:, :l, :l]) * basis, axis=2).T
        nuisance_var = np.sum((nuisance @ inverse[:, l:, l:]) * nuisance, axis=2).T
        cross_var = np.sum((basis @ inverse[:, :l, l:]) * nuisance, axis=2).T
        unweighted_leverage = (
            np.sum(basis_var.ravel()[self.source] * self.mix ** 2, axis=1)
            + nuisance_var.ravel()[self.observed] / self.sigma ** 2
            + 2 * cross_var.ravel()[self.observed] * direct / self.sigma
        )
        return inverse, unweighted_leverage

    def observation_matrix(self):
        positions = np.broadcast_to(np.arange(len(self.data))[:, None], self.mix.shape)
        active = self.mix != 0
        row, source = positions[active], self.indices[active]
        design = self.local_basis[source, self.time[row]] * self.mix[active, None]
        rr, cc = np.nonzero(design)
        nuisance = self.nuisance[self.time] / self.sigma[:, None]
        rn, cn = np.nonzero(nuisance)
        indices = np.concatenate((
            source[rr] * self.width + cc,
            self.row[rn] * self.width + self.columns + cn,
        ))
        values = np.concatenate((design[rr, cc], nuisance[rn, cn])).astype(np.float32)
        return sparse.csc_matrix(
            (values, (np.concatenate((row[rr], rn)), indices)),
            shape=(len(self.data), self.size),
        )


def robust_weights(model, amplitude_precision, state=None):
    """Fit a broad contamination component using leave-one-row-out residuals."""
    amplitude_precision = np.broadcast_to(
        amplitude_precision, (model.columns, model.parcels, model.parcels)
    )
    prior_diagonal = np.ones((model.parcels, model.width))
    prior_diagonal[:, :model.columns] = np.diagonal(
        amplitude_precision, axis1=-2, axis2=-1
    ).T

    if not len(model.data):
        return model.data.copy(), np.zeros_like(prior_diagonal), 0.05, 1.0

    def prior(parameters):
        output = parameters.copy()
        amplitude = parameters[:, :model.columns].T
        output[:, :model.columns] = (
            amplitude_precision @ amplitude[..., None]
        )[..., 0].T
        return output

    typical_variance = np.median(model.sigma) ** 2
    if state is None:
        weights = np.ones(len(model.data))
        fit = np.zeros_like(prior_diagonal)
        fraction = 0.05
        spike_variance = 80.0 * typical_variance
        warmup, iterations = 2, 11
    else:
        weights, fit, fraction, spike_variance = state
        warmup, iterations = 0, 4

    for iteration in range(iterations):
        inverse, raw_leverage = model.local_inverse(weights, prior_diagonal)

        def multiply(vector):
            parameters = vector.reshape(fit.shape)
            return (model.adjoint(weights * model.forward(parameters)) + prior(parameters)).ravel()

        def precondition(vector):
            return np.einsum("vij,vj->vi", inverse, vector.reshape(fit.shape)).ravel()

        precision = LinearOperator((model.size, model.size), matvec=multiply, dtype=np.float64)
        preconditioner = LinearOperator(
            precision.shape, matvec=precondition, dtype=np.float64
        )
        fit = cg(
            precision, model.adjoint(weights * model.data).ravel(),
            x0=fit.ravel(), M=preconditioner, rtol=0.00012, maxiter=85,
        )[0].reshape(fit.shape)

        residual = model.data - model.forward(fit)
        leverage = np.clip(weights * raw_leverage, 0.0, 0.9)
        remaining = 1.0 - leverage
        # A row's cavity variance includes uncertainty about its fitted signal.
        variance = 1.0 + (leverage / weights) / remaining
        loo = residual / remaining
        if iteration < warmup:
            standardized = np.abs(loo) / np.sqrt(variance)
            cutoff = 2.4 * max(1.0, np.median(standardized) / 0.67449)
            proposed = np.minimum(1.0, cutoff / np.maximum(standardized, cutoff)) ** 2
        else:
            excess = spike_variance / model.sigma ** 2
            broad_variance = variance + excess
            log_odds = (
                np.log(fraction / (1.0 - fraction))
                + 0.5 * np.log(variance / broad_variance)
                + 0.5 * loo ** 2 * (1.0 / variance - 1.0 / broad_variance)
            )
            outlier = expit(log_odds)
            # Match the row's posterior mean under the two noise components.
            # This accounts for uncertain predictions at heavily mixed rows.
            influence = (1.0 - outlier) / variance + outlier / broad_variance
            proposed = influence / (1.0 - (variance - 1.0) * influence)
            fraction = np.clip(0.65 * outlier.mean() + 0.35 * fraction, 0.003, 0.30)
            if outlier.sum() > 2:
                spread = np.dot(outlier, (loo ** 2 - variance) * model.sigma ** 2) / outlier.sum()
                target = np.clip(spread, 12.0 * typical_variance, 1000.0 * typical_variance)
                spike_variance = 0.55 * spike_variance + 0.45 * target
        change = np.mean(np.abs(weights - proposed))
        weights = 0.25 * weights + 0.75 * proposed
        if iteration >= warmup + 2 and change < 0.0006:
            break
    return weights, fit, fraction, spike_variance


def gram_matrix(model, weights):
    design = model.observation_matrix()
    weighted = design.copy()
    weighted.data *= weights[weighted.indices].astype(np.float32)
    transpose = design.T.tocsc()
    gram = np.empty((model.size, model.size), dtype=np.float32, order="F")
    # Limit sparse multiplication workspace even when the atlas normal matrix
    # is dense because of the moving partial-volume mixtures.
    for start in range(0, model.size, 320):
        section = slice(start, min(model.size, start + 320))
        product = transpose @ weighted[:, section]
        product.toarray(out=gram[:, section])
    return gram


def add_prior(matrix, model, precisions):
    parcels = np.arange(model.parcels) * model.width
    for column, prior in enumerate(precisions):
        indices = parcels + column
        matrix[np.ix_(indices, indices)] += prior
    nuisance = (parcels[:, None] + np.arange(model.columns, model.width)).ravel()
    matrix[nuisance, nuisance] += 1.0


def factor(matrix):
    diagonal = matrix.diagonal().copy()
    result, info = spotrf(matrix, lower=1, overwrite_a=1, clean=0)
    if info > 0:
        # The upper triangle is intact if the single-precision factor failed.
        retry = np.array(result.T, dtype=np.float64, order="F")
        indices = np.diag_indices_from(retry)
        retry[indices] = diagonal + 2e-7 * diagonal.max()
        potrf = get_lapack_funcs("potrf", (retry,))
        result, info = potrf(retry, lower=1, overwrite_a=1, clean=0)
    if info:
        raise np.linalg.LinAlgError("Observation precision is not positive definite")
    return result


def factor_solve(cholesky, rhs):
    potrs = get_lapack_funcs("potrs", (cholesky,))
    return potrs(cholesky, rhs.astype(cholesky.dtype), lower=1, overwrite_b=1)[0]


def library_scores(cavity, natural, library_precisions, prior_logdet, count):
    """Evidence for replacing the block prior while keeping other blocks fixed."""
    scores = np.empty(len(library_precisions))
    for k, prior in enumerate(library_precisions):
        system = cavity.copy(order="F")
        width = prior.shape[0]
        for column in range(count):
            section = slice(column * width, (column + 1) * width)
            system[section, section] += prior
        chol = cho_factor(system, lower=True, overwrite_a=True, check_finite=False)
        solved = cho_solve(chol, natural, check_finite=False)
        scores[k] = (
            0.5 * count * prior_logdet[k] - np.log(chol[0].diagonal()).sum()
            + 0.5 * np.dot(natural, solved)
        )
    return scores


def block_evidence(marginal, mean, current, precisions, prior_logdet):
    count = len(mean) // len(current)
    cavity = cho_solve(
        cho_factor(marginal, lower=True, check_finite=False),
        np.eye(len(mean)), check_finite=False,
    )
    natural = cavity @ mean
    for i in range(count):
        section = slice(i * len(current), (i + 1) * len(current))
        cavity[section, section] -= current
    return library_scores(cavity, natural, precisions, prior_logdet, count)


def infer_patterns(gram, rhs, model, library, groups, baseline):
    baseline_matrix = gram.copy(order="F")
    add_prior(baseline_matrix, model, [baseline] * model.columns)
    chol = factor(baseline_matrix)
    mean = factor_solve(chol, rhs)
    potri = get_lapack_funcs("potri", (chol,))
    inverse, info = potri(chol, lower=1, overwrite_c=1)
    if info:
        raise np.linalg.LinAlgError("Could not invert observation precision")

    precisions = np.linalg.inv(library)
    prior_logdet = -np.linalg.slogdet(library)[1]
    probabilities = np.empty((len(groups), len(library)))
    parcel_start = np.arange(model.parcels) * model.width
    for block, columns in enumerate(groups):
        # Bound the factor sizes for unusually large recruitment intervals.
        # All chunks still contribute evidence to the same pattern.
        scores = np.zeros(len(library))
        for chunk in np.array_split(columns, (len(columns) + 9) // 10):
            indices = (chunk[:, None] + parcel_start).ravel()
            small = np.minimum(indices[:, None], indices)
            large = np.maximum(indices[:, None], indices)
            marginal = inverse[large, small].astype(np.float64)
            scores += block_evidence(marginal, mean[indices], baseline, precisions, prior_logdet)
        probabilities[block] = softmax(scores)
    return probabilities


def refresh_patterns(model, groups, library, probabilities, current, chol, mean):
    """Revisit uncertain blocks with the other inferred patterns in place."""
    confidence = probabilities.max(axis=1)
    uncertain = np.flatnonzero(confidence < 0.995)
    if not len(uncertain):
        return probabilities

    precisions = np.linalg.inv(library)
    prior_logdet = -np.linalg.slogdet(library)[1]
    updated = probabilities.copy()
    parcel_start = np.arange(model.parcels) * model.width
    remaining_columns = 16
    for block in uncertain[np.argsort(confidence[uncertain])]:
        columns = groups[block]
        if len(columns) > min(10, remaining_columns):
            continue
        remaining_columns -= len(columns)
        indices = (columns[:, None] + parcel_start).ravel()
        selected = np.zeros((model.size, len(indices)), dtype=chol.dtype, order="F")
        selected[indices, np.arange(len(indices))] = 1.0
        solved = solve_triangular(
            chol, selected, lower=True, overwrite_b=True, check_finite=False
        )
        marginal = (solved.T @ solved).astype(np.float64)
        scores = block_evidence(
            marginal, mean[indices], current[columns[0]], precisions, prior_logdet
        )
        updated[block] = softmax(scores)
        del selected, solved
    return updated


def posterior_deviations(model, chol):
    """Draw clean-series deviations from the fitted Gaussian posterior."""
    rng = np.random.default_rng(5827)
    count = 160
    noise = rng.standard_normal((model.size, count), dtype=np.float32)
    deviations = solve_triangular(
        chol, noise, trans="T", lower=True, overwrite_b=True, check_finite=False
    ).reshape(model.parcels, model.width, count)[:, :model.columns]
    deviations = deviations.transpose(2, 1, 0).astype(np.float64)
    return model.basis @ deviations


def column_patterns(probabilities, library, block_index):
    block_covariance = np.einsum("bk,kij->bij", probabilities, library)
    return block_covariance[block_index], np.linalg.inv(block_covariance)[block_index]


def fit_posterior(gram, model, weights, precisions):
    add_prior(gram, model, precisions)
    chol = factor(gram)
    rhs = model.adjoint(weights * model.data)
    mean = factor_solve(chol, rhs.ravel()).astype(np.float64).reshape(rhs.shape)
    # Correct rounding in the single-precision normal equations against the
    # original forward operator and double-precision prior.
    prior_mean = mean.copy()
    amplitude = mean[:, :model.columns].T
    prior_mean[:, :model.columns] = (precisions @ amplitude[..., None])[..., 0].T
    residual = model.adjoint(weights * (model.data - model.forward(mean))) - prior_mean
    mean += factor_solve(chol, residual.ravel()).reshape(rhs.shape)
    return chol, mean


def recover(signal, scan):
    model = Acquisition(signal, scan)
    library = scan["library"]
    baseline = np.linalg.inv(library.mean(axis=0))
    _, block_index = np.unique(scan["block"], return_inverse=True)
    groups = [np.flatnonzero(block_index == b) for b in range(block_index.max() + 1)]
    state = robust_weights(model, baseline)
    weights = state[0]
    gram = gram_matrix(model, weights)
    rhs = model.adjoint(weights * model.data).ravel()

    single_pattern = len(library) == 1 or np.all(library == library[0])
    if single_pattern:
        probabilities = np.ones((len(groups), 1))
        library = library[:1]
    else:
        probabilities = infer_patterns(gram, rhs, model, library, groups, baseline)
    patterns, precisions = column_patterns(probabilities, library, block_index)
    if not single_pattern:
        weights = robust_weights(model, precisions, state)[0]
        del gram
        gram = gram_matrix(model, weights)

    chol, mean = fit_posterior(gram, model, weights, precisions)
    if not single_pattern:
        revised = refresh_patterns(
            model, groups, library, probabilities, precisions, chol, mean.ravel()
        )
        if np.max(np.abs(revised - probabilities)) > 0.01:
            patterns, precisions = column_patterns(revised, library, block_index)
            del chol, gram
            gram = gram_matrix(model, weights)
            chol, mean = fit_posterior(gram, model, weights, precisions)

    fitted_series = model.basis @ mean[:, :model.columns].T
    deviations = posterior_deviations(model, chol)
    series = np.clip(fitted_series, -10.0, 10.0)
    for window in np.split(series, 5):
        constant = np.ptp(window, axis=0) == 0
        if np.any(constant):
            window[:, constant] = (
                (1.0 - 1e-10) * window[:, constant]
                + 1e-10 * np.linspace(-1, 1, len(window))[:, None]
            )
    return series, (patterns, fitted_series, deviations)
