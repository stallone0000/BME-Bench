def eigen(mk, nc, tol=1E-8):
	"""Computes eigenvalues and eigenvectors for full (per sample) kinship matrix.
	Uses reduced (per donor) representation of kinship matrix as input.
	mk:		numpy.array(shape=(nd,nd)) Kinship matrix between donors
	nc:		numpy.array(shape=(nd,)) Number of cells/samples from each donor.
			Must match every row/column of mk.
	tol:	Tolerance level of small eigenvalues. When any eigenvalue is smaller than tol
			times the largest eigenvalue, it's regarded as 0 and therefore mk is low rank.

	Return:	(mkl,mku). Full kinship matrix mk_{full}=mku_{full}^T*mkl*mku_{full}
	mkl:	numpy.array(shape=(nk,)) Eigenvalues
	mku:	numpy.array(shape=(nk,nd)) Reduced eigenvectors
			Each full eigenvector x is:
			mku_{full}[x]=np.concatenate([np.repeat(y,(dd==y).sum()) for y in mku[x]])

	Dimensions: 
	nd:		Number of Donors
	"""
	import logging

	import numpy as np
	from scipy.linalg import svd
	if mk.ndim != 2:
		raise ValueError('kinship matrix must have 2 dimensions.')
	nd = mk.shape[0]
	if mk.shape[1] != nd:
		raise ValueError('kinship matrix must be a square matrix.')
	if nc.shape != (nd, ):
		raise ValueError(
			'ncell should have shape ({},) instead of {}. Check sizes of kinship matrix and ncell.'
			.format(nd, nc.shape))
	if (nc < 0).any():
		raise ValueError('ncell must be all positive integers.')
	if tol < 0 or tol >= 1:
		raise ValueError('tol must be between 0 and 1')

	t1 = svd((mk.T * np.sqrt(nc)).T * np.sqrt(nc))
	mkl = t1[1]
	mku = t1[2] / np.sqrt(nc)
	t2 = mkl.min()
	if t2 < 0:
		raise ValueError('Kinship matrix is not semi-positive definite.')
	t3 = tol * mkl.max()
	if t2 <= t3:
		t2 = mkl > t3
		logging.warning(
			'Kinship matrix is low rank. Removed {}/{} eigenvectors.'.format(
				mkl.size - t2.sum(), mkl.size))
		mkl = mkl[t2]
		mku = mku[t2]

	return (mkl, mku)


# --- extension ---
import numpy as np
from scipy.interpolate import CubicSpline
from threadpoolctl import threadpool_limits


def _quality_basis(quality):
    knots = np.quantile(quality, [0, .05, .25, .5, .75, .95, 1])
    knots = knots[np.r_[True, np.diff(knots) > 1e-10 * np.ptp(knots)]]
    if knots.size < 2:
        return np.empty((quality.size, 0))
    spline = CubicSpline(knots, np.eye(knots.size), bc_type="natural")
    # Drop one column because the basis sums to an intercept.
    return spline(quality)[:, 1:]


def _locations(y, counts, quality):
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    groups = np.repeat(np.arange(counts.size), counts)
    basis = _quality_basis(quality)
    centered = basis - (np.add.reduceat(basis, starts, axis=0) / counts[:, None])[groups]
    fit = np.linalg.pinv(centered.T, rcond=1e-8)
    basis -= basis.mean(axis=0)
    leverage = np.sqrt(1.0 - 1.0 / counts[groups])
    locations = np.empty((len(y), len(counts)))
    noise = np.empty(len(y))

    for first in range(0, len(y), 128):
        batch = y[first:first + 128].astype(np.float64)
        means = np.add.reduceat(batch, starts, axis=1) / counts
        within = batch - means[:, groups]
        scale = np.maximum(np.median(np.abs(within / leverage), axis=1) / .67449, 1e-6)
        limit = 1.8 * scale[:, None]
        coef = np.clip(within, -limit, limit) @ fit
        for iteration in range(4):
            adjusted = batch - coef @ basis.T
            loc = np.add.reduceat(adjusted, starts, axis=1) / counts
            # Initialize with the median for groups where outliers can be identified.
            for h, (start, count) in enumerate(zip(starts, counts)):
                if count >= 3:
                    loc[:, h] = np.median(adjusted[:, start:start + count], axis=1)
            for _ in range(4):
                res = adjusted - loc[:, groups]
                loc += np.add.reduceat(np.clip(res, -limit, limit), starts, axis=1) / counts
            res = adjusted - loc[:, groups]
            scale = np.maximum(np.median(np.abs(res / leverage), axis=1) / .67449, 1e-6)
            limit = 1.8 * scale[:, None]
            # The centered design makes the update independent of group offsets.
            if iteration < 3:
                coef += np.clip(res, -limit, limit) @ fit
        locations[first:first + len(batch)] = loc
        noise[first:first + len(batch)] = scale ** 2
    return locations, noise


def _ancestry(dosage):
    genotype = dosage.astype(np.float64)
    genotype -= genotype.mean(axis=-1, keepdims=True)
    sd = np.sqrt(np.mean(genotype ** 2, axis=-1, keepdims=True))
    genotype /= np.maximum(sd, .3)
    flat = genotype.reshape(-1, genotype.shape[-1])
    eigenvalues, vectors = np.linalg.eigh(flat.T @ flat / len(flat))
    # Within-panel LD reduces the effective number of markers.
    ld = genotype @ genotype.transpose(0, 2, 1) / genotype.shape[-1]
    effective = (np.trace(ld, axis1=1, axis2=2).sum() ** 2
                 / max(np.sum(ld ** 2), 1e-12))
    bulk = max(np.mean(eigenvalues[:-4]), 1e-8)
    edge = bulk * (1 + np.sqrt(genotype.shape[-1] / max(effective, 1))) ** 2
    keep = np.flatnonzero(eigenvalues > 1.15 * edge)[-3:]
    return vectors[:, keep]


def _project(z, covariates):
    u, s, _ = np.linalg.svd(covariates, full_matrices=False)
    u = u[:, s > 1e-9 * s[0]]
    return z - (z @ u) @ u.T, u


def _pair_covariance(residual, counts, cell_noise, rank):
    donors = counts.size // 2
    # Normalization by within-group noise estimates the random-effect covariance
    # in the same units as the engine's independent cell noise.
    v0, v1 = np.split(residual / np.sqrt(cell_noise[:, None]), 2, axis=1)
    variance = np.array([np.mean(v0 ** 2, axis=1), np.mean(v1 ** 2, axis=1)])
    cross = np.mean(v0 * v1, axis=1)
    correction = counts.size / max(counts.size - rank, 1)
    diagonal = np.median(variance, axis=1) * correction - np.mean(
        (1 / counts).reshape(2, donors), axis=1
    )
    diagonal = np.maximum(diagonal, .025)
    offdiag = np.clip(np.median(cross) * correction,
                      -.95 * np.sqrt(diagonal.prod()), .95 * np.sqrt(diagonal.prod()))
    return np.array([[diagonal[0], offdiag], [offdiag, diagonal[1]]])


def prepare(y, dosage, counts, quality):
    with threadpool_limits(limits=2):
        return _prepare(y, dosage, counts, quality)


def _prepare(y, dosage, counts, quality):
    donors = counts.size // 2
    quality = quality / max(np.max(np.abs(quality)), np.finfo(np.float64).tiny)
    split = counts[:donors].sum()
    z0, noise0 = _locations(y[:, :split], counts[:donors], quality[:split])
    z1, noise1 = _locations(y[:, split:], counts[donors:], quality[split:])
    z = np.column_stack((z0, z1))
    noise = (noise0 + noise1) * .5
    noise = np.maximum(noise, max(np.median(noise) * .05, 1e-8))

    starts = np.r_[0, np.cumsum(counts)[:-1]]
    mean_quality = np.add.reduceat(quality, starts) / counts
    ancestry = _ancestry(dosage)
    state_covariates = []
    for depth, group_quality in zip(np.split(np.log(counts), 2), np.split(mean_quality, 2)):
        technical = np.column_stack((depth, group_quality))
        technical -= technical.mean(axis=0)
        technical /= np.maximum(np.linalg.norm(technical, axis=0), 1e-12)
        state_covariates.append(np.column_stack((technical, ancestry)))
    covariates = np.zeros((2 * donors, 2 * state_covariates[0].shape[1]))
    covariates[:donors, :state_covariates[0].shape[1]] = state_covariates[0]
    covariates[donors:, state_covariates[0].shape[1]:] = state_covariates[1]
    intercepts = np.repeat(np.eye(2), donors, axis=0)
    design = np.column_stack((intercepts, covariates))
    residual, base = _project(z, design)

    pair = _pair_covariance(residual, counts, noise, base.shape[1])
    covariance = np.kron(pair, np.eye(donors)) + np.diag(1 / counts)
    chol = np.linalg.cholesky(covariance)
    whitened = np.linalg.solve(chol, residual.T).T
    whitened, _ = _project(whitened, np.linalg.solve(chol, base))
    # Correlation PCA limits the influence of high-variance genes on the programs.
    row_scale = np.sqrt(np.mean(whitened ** 2, axis=1))
    row_scale = np.maximum(row_scale, max(.3 * np.median(row_scale), 1e-8))
    _, singular, directions = np.linalg.svd(whitened / row_scale[:, None],
                                            full_matrices=False)
    dimensions = min(len(y), len(counts) - base.shape[1])
    spectrum = singular[:dimensions] ** 2
    # Compare with the noise edge, estimating bulk scale from the lower spectrum.
    rng = np.random.default_rng(21)
    reference = rng.standard_normal((len(y), len(counts) - base.shape[1]))
    reference /= np.sqrt(np.mean(reference ** 2, axis=1, keepdims=True))
    ref_spectrum = np.linalg.svd(reference, compute_uv=False) ** 2
    bulk = slice(dimensions // 3, 3 * dimensions // 4)
    scale = np.median(spectrum[bulk] / ref_spectrum[bulk])
    factors = min(20 - covariates.shape[1], np.count_nonzero(
        spectrum > 1.12 * scale * ref_spectrum[0]))
    if factors:
        programs = chol @ directions[:factors].T
        programs /= np.linalg.norm(programs, axis=0)
        covariates = np.column_stack((covariates, programs))
        residual, base = _project(z, np.column_stack((intercepts, covariates)))

    pair = _pair_covariance(residual, counts, noise, base.shape[1])
    values, vectors = np.linalg.eigh(pair)
    pair = (vectors * np.clip(values, 2e-5, 49.99)) @ vectors.T
    k = np.kron(pair, np.eye(donors))
    c = np.zeros((len(counts), 20))
    c[:, :covariates.shape[1]] = covariates
    return np.clip(z, -100, 100), np.clip(c, -100, 100), k
