"""Subject-level inverse model for the visual localizer and rapid runs."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, cholesky_banded, cho_solve_banded
from scipy.linalg import eigh, solve_banded
from scipy.special import logsumexp
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits


def profiles(data):
    axis = np.arange(8, dtype=np.float64) - 3.5
    centers = data['xy'][None, :, :] + data['gaze'][:, None, :]
    dx = axis - centers[..., 0, None]
    dy = axis - centers[..., 1, None]
    log_weights = -(dy[..., :, None] ** 2 + dx[..., None, :] ** 2)
    log_weights = log_weights.reshape(*centers.shape[:2], 64)
    log_weights -= log_weights.max(axis=-1, keepdims=True)
    log_weights /= 2 * data['sigma'][None, :, None] ** 2
    weights = np.exp(log_weights)
    return weights / weights.sum(axis=-1, keepdims=True)


def subject_maps(data, tuning):
    return (profiles(data)[:, :, None, :] * tuning[None, :, :, None]).reshape(
        len(data['gaze']), len(tuning), 128
    )


def event_gaze(run, offsets):
    return run['options'][offsets[run['epoch']], run['look']]


def ar_coefficients(times, rho):
    if len(times) == 0:
        return np.empty(0), np.empty(0)
    decay = rho ** np.diff(times)
    scale = 1 / np.sqrt(1 - decay**2)
    return np.r_[1., scale], -decay * scale


def ar_whiten(values, diagonal, lower):
    extra = (None,) * (values.ndim - 1)
    result = values * diagonal[(slice(None),) + extra]
    result[1:] += values[:-1] * lower[(slice(None),) + extra]
    return result


def ar_transpose(values, diagonal, lower):
    result = values * diagonal[:, None]
    result[:-1] += values[1:] * lower[:, None]
    return result


def nuisance_basis(z):
    if z.size == 0:
        return np.empty((len(z), 0))
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    return u[:, s > s[0] * 1e-11]


def spatial_covariance(data, voxels):
    modes = data['modes'][voxels]
    return np.diag(data['noise'][voxels] ** 2) + modes @ modes.T


def fault_evidence(residual, variance, spatial_eigenvalues):
    """Compare a clean slab with a mixture of added readout variances."""
    extra = np.array([0.35, 0.65, 1., 1.45, 2., 2.8]) ** 2
    clean = variance[:, None] * spatial_eigenvalues[None, :]
    ratio = extra[None, None, :] / clean[:, :, None]
    standardized = residual**2 / clean
    evidence = 0.5 * np.sum(
        standardized[:, :, None] * (ratio / (1 + ratio)) - np.log1p(ratio), axis=1
    )
    return logsumexp(evidence, axis=1) - np.log(len(extra))


def initial_good_rows(data, run, times, predictors=None, beta_variance=None):
    """Use leave-one-volume-out residuals to find contaminated slabs.

    The rapid-run screening model integrates out unrestricted event amplitudes.
    The localizer screening model uses the two known contrast predictors.
    """
    voxels = len(data['noise'])
    slabs = (voxels + 23) // 24
    good = np.ones((slabs, len(times)), dtype=bool)
    if len(times) < 16:
        return good
    y = run['y'][times]
    z = run['z'][times]
    rho = float(data['rho'])
    h = run['h'][:, times]
    for slab in range(slabs):
        vs = slice(24 * slab, min(24 * (slab + 1), voxels))
        groups = data['group'][vs]
        covariance = spatial_covariance(data, vs)
        eigenvalues, eigenvectors = eigh(covariance)
        # The temporal screening covariance is voxelwise. The detection
        # statistic also accounts for the shared spatial noise within the slab.
        marginal = np.diag(covariance)
        models = []
        if predictors is None:
            for group in np.unique(groups):
                columns = np.flatnonzero(groups == group)
                ratio = np.median(beta_variance[vs][columns] / marginal[columns])
                design = np.sqrt(ratio) * h[group]
                models.append((columns, design, z))
        else:
            for col in range(vs.stop - vs.start):
                design = np.column_stack((z, predictors[times, vs.start + col]))
                models.append((np.array([col]), None, design))

        for _ in range(8):
            rows = np.flatnonzero(good[slab])
            ar_d, ar_l = ar_coefficients(times[rows], rho)
            residuals = np.empty((len(rows), vs.stop - vs.start))
            slab_y = y[rows, vs]
            ar_precision_diag = ar_d**2
            ar_precision_diag[:-1] += ar_l**2
            shared_q = nuisance_basis(ar_whiten(z[rows], ar_d, ar_l))
            for columns, events, regressors in models:
                q = (shared_q if events is not None else
                     nuisance_basis(ar_whiten(regressors[rows], ar_d, ar_l)))
                column = ar_whiten(slab_y[:, columns], ar_d, ar_l)
                projected = column - q @ (q.T @ column)
                transformed_q = ar_transpose(q, ar_d, ar_l)
                precision_diag = ar_precision_diag - np.sum(transformed_q**2, axis=1)
                if events is not None:
                    design = ar_whiten(events[rows], ar_d, ar_l)
                    design -= q @ (q.T @ design)
                    factor = cho_factor(np.eye(design.shape[1]) + design.T @ design,
                                        check_finite=False)
                    projected -= design @ cho_solve(factor, design.T @ projected,
                                                   check_finite=False)
                    transformed = ar_transpose(design, ar_d, ar_l)
                    precision_diag -= np.einsum(
                        'ij,ji->i', transformed, cho_solve(factor, transformed.T, check_finite=False)
                    )
                residuals[:, columns] = ar_transpose(projected, ar_d, ar_l) / (
                    np.sqrt(np.maximum(precision_diag, 1e-12))[:, None]
                )
            # These are variance-normalized conditional residuals. Recover the
            # typical physical residual scale for the added-noise likelihood.
            scores = fault_evidence(residuals @ eigenvectors, np.ones(len(rows)), eigenvalues)
            threshold = max(7., float(np.max(scores)) * 0.25)
            bad = rows[scores > threshold]
            if len(bad) == 0 or len(rows) - len(bad) < z.shape[1] + 4:
                break
            good[slab, bad] = False
    return good


class Slab:
    """Whiten the retained measurements of a slab and remove its nuisance fit."""

    def __init__(self, data, run, times, good, voxels):
        self.rows = np.flatnonzero(good)
        self.voxels = voxels
        self.scales = data['noise'][voxels]
        self.loadings = data['modes'][voxels] / self.scales[:, None]
        self.diagonal, self.lower = ar_coefficients(times[self.rows], float(data['rho']))
        self.nuisance = nuisance_basis(self.whiten(run['z'][times[self.rows]]))
        self.y = self.project(self.whiten(run['y'][times[self.rows], voxels] / self.scales))
        groups = data['group'][voxels]
        self.kernels = []
        self.event_energy = np.empty((len(run['slot']), len(groups)))
        for group in np.unique(groups):
            cols = np.flatnonzero(groups == group)
            kernel = self.project(self.whiten(run['h'][group, times[self.rows]]))
            self.kernels.append((cols, kernel))
            self.event_energy[:, cols] = np.sum(kernel**2, axis=0)[:, None]

    def whiten(self, values):
        return ar_whiten(values, self.diagonal, self.lower)

    def project(self, values):
        return values - self.nuisance @ (self.nuisance.T @ values)

    def mode_forward(self, modes):
        return self.project(self.whiten(modes[self.rows])) @ self.loadings.T

    def mode_adjoint(self, values):
        return ar_transpose(self.project(values @ self.loadings), self.diagonal, self.lower)


class Run:
    def __init__(self, data, run, good):
        self.run = run
        self.times = np.flatnonzero(run['keep'])
        self.slabs = [
            Slab(data, run, self.times, good[i], slice(start, start + 24))
            for i, start in enumerate(range(0, len(data['noise']), 24))
        ]
        self.diagonal, self.lower = ar_coefficients(self.times, float(data['rho']))
        self.whitened_z = nuisance_basis(ar_whiten(run['z'][self.times], self.diagonal, self.lower))
        ar_band = np.zeros((2, len(self.times)))
        ar_band[0] = self.diagonal
        ar_band[1, :-1] = self.lower
        self.mode_nuisance = solve_banded((1, 0), ar_band, self.whitened_z, check_finite=False)
        self.mode_shape = (len(self.times), data['modes'].shape[1])
        self.mode_factor = self.factor_modes()
        self.energy = np.concatenate([slab.event_energy for slab in self.slabs], axis=1)

    def factor_modes(self):
        """Factor the banded latent AR precision before nuisance projection."""
        nt, width = self.mode_shape
        if not width or not nt:
            return None
        gap = max((np.max(np.diff(s.rows), initial=1) for s in self.slabs), default=1)
        band = np.zeros((min(nt * width, (gap + 1) * width), nt * width))
        coordinate = width * np.arange(nt)
        diagonal = self.diagonal**2
        diagonal[:-1] += self.lower**2
        band[0] = np.repeat(diagonal, width)
        if nt > 1:
            band[width, : -width] = np.repeat(self.lower * self.diagonal[1:], width)

        for slab in self.slabs:
            gram = slab.loadings.T @ slab.loadings
            diag = slab.diagonal**2
            diag[:-1] += slab.lower**2
            row = slab.rows
            cross = slab.lower * slab.diagonal[1:]
            delta = (row[1:] - row[:-1]) * width
            for i in range(width):
                for j in range(width):
                    if i >= j:
                        band[i - j, coordinate[row] + j] += diag * gram[i, j]
                    band[delta + i - j, coordinate[row[:-1]] + j] += cross * gram[i, j]
        return cholesky_banded(band, lower=True, check_finite=False)

    def mode_prior(self, modes):
        return ar_transpose(ar_whiten(modes, self.diagonal, self.lower), self.diagonal, self.lower)

    def mode_precondition(self, gradient):
        if self.mode_factor is None:
            return gradient
        # The nuisance directions have an AR-orthogonal decomposition. Keep
        # their exact prior inverse and use the banded inverse on the complement.
        coeff = self.mode_nuisance.T @ gradient
        nuisance_dual = ar_transpose(self.whitened_z @ coeff, self.diagonal, self.lower)
        result = cho_solve_banded((self.mode_factor, True), (gradient - nuisance_dual).ravel(),
                                  check_finite=False).reshape(self.mode_shape)
        projected = self.whitened_z.T @ ar_whiten(result, self.diagonal, self.lower)
        return result + self.mode_nuisance @ (coeff - projected)

    def forward(self, beta, modes):
        prediction = []
        for slab in self.slabs:
            values = slab.mode_forward(modes)
            slab_beta = beta[:, slab.voxels]
            for cols, kernel in slab.kernels:
                values[:, cols] += kernel @ (slab_beta[:, cols] / slab.scales[cols])
            prediction.append(values)
        return prediction

    def adjoint(self, residuals):
        beta = np.empty_like(self.energy)
        modes = np.zeros(self.mode_shape)
        for slab, values in zip(self.slabs, residuals):
            modes[slab.rows] += slab.mode_adjoint(values)
            slab_beta = beta[:, slab.voxels]
            for cols, kernel in slab.kernels:
                slab_beta[:, cols] = (kernel.T @ values[:, cols]) / slab.scales[cols]
        return beta, modes


def solve_joint(runs, shape, forward, adjoint, precondition, prior, maxiter, rtol):
    """Solve for the response and latent physiology in one GLS system."""
    boundaries = np.cumsum([np.prod(shape)] + [np.prod(run.mode_shape) for run in runs])

    def unpack(vector):
        response = vector[:boundaries[0]].reshape(shape)
        modes = [
            vector[start:stop].reshape(run.mode_shape)
            for run, start, stop in zip(runs, boundaries[:-1], boundaries[1:])
        ]
        return response, modes

    def normal(vector):
        response, modes = unpack(vector)
        response_gradient = prior * response
        gradients = [response_gradient.ravel()]
        for i, (run, mode) in enumerate(zip(runs, modes)):
            beta_gradient, mode_gradient = run.adjoint(run.forward(forward(i, response), mode))
            response_gradient += adjoint(i, beta_gradient)
            gradients.append((mode_gradient + run.mode_prior(mode)).ravel())
        return np.concatenate(gradients)

    def inverse(vector):
        response, modes = unpack(vector)
        return np.concatenate([precondition(response).ravel()] + [
            run.mode_precondition(mode).ravel() for run, mode in zip(runs, modes)
        ])

    response_rhs = np.zeros(shape)
    mode_rhs = []
    for i, run in enumerate(runs):
        beta, mode = run.adjoint([slab.y for slab in run.slabs])
        response_rhs += adjoint(i, beta)
        mode_rhs.append(mode.ravel())
    rhs = np.concatenate([response_rhs.ravel()] + mode_rhs)
    size = len(rhs)
    result, _ = cg(
        LinearOperator((size, size), matvec=normal),
        rhs,
        M=LinearOperator((size, size), matvec=inverse),
        rtol=rtol, maxiter=maxiter,
    )
    return unpack(result)


def calibration_predictors(data, run, spatial_profiles):
    gazes = event_gaze(run, np.zeros(int(run['epoch'].max()) + 1, dtype=np.int64))
    fields = data['known'][run['slot']].reshape(-1, 2, 64)
    return np.einsum('evp,ecp->evc', spatial_profiles[gazes], fields)


def calibration_fit(data, runs, designs):
    shape = (len(data['noise']), 2)
    gram = np.broadcast_to(1e-8 * np.eye(2), (shape[0], 2, 2)).copy()
    for run, design in zip(runs, designs):
        for slab in run.slabs:
            for cols, kernel in slab.kernels:
                predictors = np.einsum('te,evc->tvc', kernel, design[:, slab.voxels][:, cols])
                predictors /= slab.scales[cols, None]
                gram[slab.voxels.start + cols] += np.einsum('tvi,tvj->vij', predictors, predictors)
    inverse = np.linalg.inv(gram)
    return solve_joint(
        runs, shape,
        lambda i, response: np.einsum('evc,vc->ev', designs[i], response),
        lambda i, beta: np.einsum('evc,ev->vc', designs[i], beta),
        lambda response: np.einsum('vij,vj->vi', inverse, response),
        prior=1e-8, maxiter=160, rtol=2e-9,
    )


def localizer_time_predictors(data, run, design):
    result = np.empty((run['y'].shape[0], *design.shape[1:]))
    for group in np.unique(data['group']):
        cols = np.flatnonzero(data['group'] == group)
        result[:, cols] = np.einsum('te,evc->tvc', run['h'][group], design[:, cols])
    return result


def clean_signal(data, run, beta, times):
    result = np.empty((len(times), beta.shape[1]))
    for group in np.unique(data['group']):
        cols = np.flatnonzero(data['group'] == group)
        result[:, cols] = run['h'][group, times] @ beta[:, cols]
    return result


def refine_good_rows(data, solved_run, beta, modes, previous):
    """Recheck each slab against the recovered signal and nearby clean rows."""
    run = solved_run.run
    times = solved_run.times
    signal = clean_signal(data, run, beta, times) + modes @ data['modes'].T
    residual = run['y'][times] - signal
    good = previous.copy()
    if len(times) < 16:
        return good
    rho = float(data['rho'])
    for i, slab in enumerate(solved_run.slabs):
        selected = slab.rows
        if len(selected) <= run['z'].shape[1] + 3:
            continue
        voxels = slab.voxels
        z = run['z'][times]
        coef = np.linalg.lstsq(slab.whiten(z[selected]), slab.whiten(residual[selected, voxels]),
                               rcond=1e-11)[0]
        values = residual[:, voxels] - z @ coef

        # Predict each row from its two closest other accepted observations.
        left = np.searchsorted(selected, np.arange(len(times)), side='left') - 1
        right = np.searchsorted(selected, np.arange(len(times)), side='right')
        left_index = selected[np.maximum(left, 0)]
        right_index = selected[np.minimum(right, len(selected) - 1)]
        a = np.where(left >= 0, rho ** np.abs(times - times[left_index]), 0)
        b = np.where(right < len(selected), rho ** np.abs(times[right_index] - times), 0)
        denominator = 1 - (a * b)**2
        lcoef = a * (1 - b**2) / denominator
        rcoef = b * (1 - a**2) / denominator
        variance = np.maximum(1 - lcoef * a - rcoef * b, 1e-8)

        # The mode estimate is less constrained at previously rejected rows.
        # Use the marginal slab variance there when testing whether to restore.
        spatial = spatial_covariance(data, voxels)
        eigenvalues, eigenvectors = eigh(spatial)
        innovations = values - lcoef[:, None] * values[left_index] - rcoef[:, None] * values[right_index]
        scores = fault_evidence(innovations @ eigenvectors, variance, eigenvalues)
        good[i] = scores < np.where(previous[i], 4.5, 2.5)
        if good[i].sum() < run['z'].shape[1] + 4:
            good[i] = previous[i]
    return good


def calibrate(data):
    with threadpool_limits(limits=2, user_api='blas'):
        spatial = profiles(data)
        designs = [calibration_predictors(data, run, spatial) for run in data['runs']]
        masks = [
            initial_good_rows(data, run, np.flatnonzero(run['keep']),
                              predictors=localizer_time_predictors(data, run, design))
            for run, design in zip(data['runs'], designs)
        ]
        runs = [Run(data, run, good) for run, good in zip(data['runs'], masks)]
        tuning, modes = calibration_fit(data, runs, designs)
        for _ in range(2):
            updated = [
                refine_good_rows(data, run, np.einsum('evc,vc->ev', design, tuning), mode, good)
                for run, design, mode, good in zip(runs, designs, modes, masks)
            ]
            if all(np.array_equal(a, b) for a, b in zip(masks, updated)):
                break
            masks = updated
            runs = [Run(data, run, good) for run, good in zip(data['runs'], masks)]
            tuning, modes = calibration_fit(data, runs, designs)
        norm = np.linalg.norm(tuning, axis=1, keepdims=True)
        return tuning * np.divide(np.clip(norm, 0.6, 1.4), norm,
                                  out=np.ones_like(norm), where=norm > 0)


def field_covariance_root(data):
    eigenvalues, eigenvectors = eigh(data['cov'])
    return eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))


def maps_for_run(run, offsets, maps):
    return maps[event_gaze(run, offsets)]


def predict_beta(maps, fields, slot):
    return np.einsum('evd,ed->ev', maps, fields[slot])


def field_fit(data, runs, designs):
    n = data['context'].shape[1]
    d = designs[0].shape[-1]
    gram = np.broadcast_to(np.eye(d), (n, d, d)).copy()
    loads = data['modes'] / data['noise'][:, None]
    nmodes = loads.shape[1]
    if nmodes:
        mode_precision = cho_factor(np.eye(nmodes) + loads.T @ loads, check_finite=False)
    inverse_slots = [np.argsort(run.run['slot']) for run in runs]
    for run, design, inverse_slot in zip(runs, designs, inverse_slots):
        # A block per stimulus models the within-event information. The spatial
        # correction keeps the preconditioner useful with strong shared noise.
        weighted = design * (np.sqrt(run.energy) / data['noise'])[..., None]
        block = weighted.transpose(0, 2, 1) @ weighted
        if nmodes:
            shared = loads.T @ weighted
            packed = shared.transpose(1, 0, 2).reshape(nmodes, -1)
            cross = cho_solve(mode_precision, packed, check_finite=False)
            cross = cross.reshape(nmodes, len(design), d).transpose(1, 0, 2)
            block -= shared.transpose(0, 2, 1) @ cross
        gram += block[inverse_slot]
    inv = np.linalg.inv(gram)

    return solve_joint(
        runs, (n, d),
        lambda i, response: predict_beta(designs[i], response, runs[i].run['slot']),
        lambda i, beta: np.einsum('evd,ev->ed', designs[i], beta)[inverse_slots[i]],
        lambda response: np.einsum('nij,nj->ni', inv, response),
        prior=1., maxiter=220, rtol=1e-8,
    )


def profile_modes(run, gradients):
    """Compute the Schur correction for a small set of registration vectors."""
    size = np.prod(run.mode_shape)
    if not size:
        return np.zeros((len(gradients), len(gradients)))

    def normal(vector):
        modes = vector.reshape(run.mode_shape)
        result = run.mode_prior(modes)
        for slab in run.slabs:
            result[slab.rows] += slab.mode_adjoint(slab.mode_forward(modes))
        return result.ravel()

    operator = LinearOperator((size, size), matvec=normal)
    preconditioner = LinearOperator(
        (size, size), matvec=lambda x: run.mode_precondition(x.reshape(run.mode_shape)).ravel()
    )
    packed = gradients.reshape(len(gradients), size)
    solutions = [
        cg(operator, vector, M=preconditioner, rtol=1e-7, maxiter=80)[0]
        for vector in packed
    ]
    return packed @ np.array(solutions).T


def register(run, fields, maps, offsets):
    """Score every epoch combination using their summed full-run responses."""
    from itertools import product

    raw = run.run
    nepoch = len(offsets)
    noption = len(raw['options'])
    if noption == 1:
        return offsets.copy(), np.inf
    candidates = np.array(list(product(range(noption), repeat=nepoch)), dtype=np.int64)
    count = nepoch * noption
    gram = np.zeros((count + 1, count + 1))
    gradients = np.zeros((count + 1, *run.mode_shape))
    stimulus = fields[raw['slot']]
    for slab in run.slabs:
        responses = np.zeros((count + 1, len(slab.rows), len(slab.scales)))
        for epoch in range(nepoch):
            events = np.flatnonzero(raw['epoch'] == epoch)
            for option in range(noption):
                gaze = raw['options'][option, raw['look'][events]]
                beta = np.einsum('evd,ed->ev', maps[gaze, slab.voxels], stimulus[events])
                beta /= slab.scales
                for cols, kernel in slab.kernels:
                    responses[epoch * noption + option][:, cols] = kernel[:, events] @ beta[:, cols]
        responses[-1] = slab.y
        packed = responses.reshape(count + 1, -1)
        gram += packed @ packed.T
        for i, response in enumerate(responses):
            gradients[i, slab.rows] += slab.mode_adjoint(response)

    gram -= profile_modes(run, gradients)
    indicators = np.zeros((len(candidates), count + 1))
    indicators[:, -1] = -1.
    indicators[np.arange(len(candidates))[:, None], noption * np.arange(nepoch) + candidates] = 1.
    loss = np.sum((indicators @ gram) * indicators, axis=1)
    order = np.argsort(loss, kind='stable')
    return candidates[order[0]], loss[order[1]] - loss[order[0]]


def recover(data, maps):
    with threadpool_limits(limits=2, user_api='blas'):
        root = field_covariance_root(data)
        standardized_maps = np.ascontiguousarray(maps @ root)
        beta_variance = np.mean(np.sum(standardized_maps**2, axis=-1), axis=0)
        raw_runs = data['runs']
        masks = [
            initial_good_rows(data, run, np.flatnonzero(run['keep']), beta_variance=beta_variance)
            for run in raw_runs
        ]
        runs = [Run(data, run, good) for run, good in zip(raw_runs, masks)]
        offsets = np.zeros((len(runs), 1 + max(int(run['epoch'].max()) for run in raw_runs)),
                           dtype=np.int64)
        def make_design(i):
            return maps_for_run(raw_runs[i], offsets[i], standardized_maps)

        if len(runs) > 1:
            reference, _ = field_fit(data, runs[:1], [make_design(0)])
            gaps = np.full(len(runs), np.inf)
            for i in range(1, len(runs)):
                offsets[i], gaps[i] = register(runs[i], reference, standardized_maps, offsets[i])

            # Close scores benefit from a reference fit with a second run.
            # Exclude the target run to avoid fitting the field to its candidate.
            for i in np.argsort(gaps):
                if gaps[i] >= 120 or len(runs) < 3:
                    break
                others = [k for k in range(len(runs)) if k != i]
                reference, _ = field_fit(data, [runs[k] for k in others], [make_design(k) for k in others])
                offsets[i], _ = register(runs[i], reference, standardized_maps, offsets[i])

        designs = [make_design(i) for i in range(len(runs))]
        fields, modes = field_fit(data, runs, designs)
        for _ in range(2):
            updated = [
                refine_good_rows(data, run, predict_beta(design, fields, run.run['slot']), mode, good)
                for run, design, mode, good in zip(runs, designs, modes, masks)
            ]
            if all(np.array_equal(a, b) for a, b in zip(masks, updated)):
                break
            masks = updated
            runs = [Run(data, run, good) for run, good in zip(raw_runs, masks)]
            fields, modes = field_fit(data, runs, designs)
        return offsets, np.clip(fields @ root.T, -8, 8)
