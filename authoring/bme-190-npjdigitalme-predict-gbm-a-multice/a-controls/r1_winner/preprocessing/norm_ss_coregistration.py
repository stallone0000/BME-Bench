# Modified for array inputs and physical displacement output. See LICENCE.
from itertools import permutations

import numpy as np
from numba import njit
from scipy.linalg import LinAlgError, cho_factor, cho_solve, solve_triangular
from scipy.linalg.blas import ssyrk
from scipy.ndimage import binary_fill_holes, gaussian_filter, map_coordinates, spline_filter
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits


def affine_pre_to_post_mm(parameters, centre):
    """Convert a centred 3D affine to global physical coordinates."""
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    affine = np.eye(4)
    affine[:3, :3] = matrix
    affine[:3, 3] = translation + centre - matrix @ centre
    return affine


def _smooth_basis(points, support, spacing, length, density):
    """Represent smooth motion by whitened Gaussian kernel functions."""
    low, high = support.min(axis=0), support.max(axis=0)
    midpoint = (high + low) / 2
    knot_step = max(20.0, (np.prod(high - low + 21.0) / density)**(1.0 / 3.0))
    counts = np.maximum(1, np.ceil((high - low) / (2 * knot_step)).astype(int))
    axes = [mid + knot_step * np.arange(-n, n + 1)
            for mid, n in zip(midpoint, counts)]
    knots = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    distance, _ = cKDTree(support).query(knots)
    knots = knots[distance <= 17.0 + 0.25 * spacing.max()]
    if not len(knots):
        knots = midpoint[None]

    gram = np.exp(cdist(knots, knots, "sqeuclidean") / (-2 * length**2))
    gram.flat[::len(knots) + 1] += 1e-6
    factor = cho_factor(gram, lower=True)[0]
    values = np.exp(cdist(knots, points, "sqeuclidean") / (-2 * length**2))
    smooth = solve_triangular(factor, values, lower=True, overwrite_b=True).T
    normalized = (points - midpoint) / 55.0
    affine = np.column_stack((np.ones(len(points)), normalized))
    return np.column_stack((affine, smooth)).astype(np.float32, order="F"), normalized


def _receive_basis(normalized):
    """Low spatial frequencies of the multiplicative receive field."""
    x, y, z = normalized.T
    return np.column_stack((np.ones(len(x)), x, y, z, x*x, y*y, z*z,
                            x*y, x*z, y*z, x**3, y**3, z**3,
                            x*x*y, x*x*z, y*y*x, y*y*z, z*z*x, z*z*y, x*y*z
                            )).astype(np.float32)


def _packet_basis(packet):
    """Orthonormal contrasts on four packets with exactly zero mean."""
    contrasts = 0.5 * np.array([[1, 1, 1], [-1, 1, -1],
                                [1, -1, -1], [-1, -1, 1]], dtype=np.float32)
    return contrasts[packet]


def _cubic_image(image):
    # Match scipy's prefilter for order three with nearest extension.
    return spline_filter(np.pad(image, 12, mode="edge"), order=3, mode="nearest",
                         output=np.float32)


@njit
def _spline_weights(t, values, slopes):
    u = 1.0 - t
    values[0] = u**3 / 6.0
    values[1] = (4.0 - 6.0*t*t + 3.0*t**3) / 6.0
    values[2] = (4.0 - 6.0*u*u + 3.0*u**3) / 6.0
    values[3] = t**3 / 6.0
    slopes[0] = -0.5*u*u
    slopes[1] = -2.0*t + 1.5*t*t
    slopes[2] = 2.0*u - 1.5*u*u
    slopes[3] = 0.5*t*t


@njit
def _sample_image(coefficients, position, spacing):
    """Evaluate the prefiltered tensor spline and its physical gradient."""
    samples = np.empty(len(position), dtype=np.float32)
    gradient = np.empty((len(position), 3), dtype=np.float32)
    values = np.empty((3, 4))
    slopes = np.empty((3, 4))
    indices = np.empty((3, 4), dtype=np.int64)
    for row in range(len(position)):
        for axis in range(3):
            coordinate = position[row, axis] / spacing[axis] + 12.0
            lower = int(np.floor(coordinate))
            _spline_weights(coordinate - lower, values[axis], slopes[axis])
            for k in range(4):
                indices[axis, k] = min(max(lower + k - 1, 0),
                                       coefficients.shape[axis] - 1)
        signal = dx = dy = dz = 0.0
        for i in range(4):
            for j in range(4):
                value = slope = 0.0
                for k in range(4):
                    coefficient = coefficients[indices[0, i], indices[1, j], indices[2, k]]
                    value += coefficient * values[2, k]
                    slope += coefficient * slopes[2, k]
                signal += values[0, i] * values[1, j] * value
                dx += slopes[0, i] * values[1, j] * value
                dy += values[0, i] * slopes[1, j] * value
                dz += values[0, i] * values[1, j] * slope
        samples[row] = signal
        gradient[row, 0] = dx / spacing[0]
        gradient[row, 1] = dy / spacing[1]
        gradient[row, 2] = dz / spacing[2]
    return samples, gradient


def _bed_motion(points, shape, origin, derivative=False):
    """Gaussian radial expansion with a fitted centre and physical radius."""
    strength, radius = shape[:2]
    offset = points - (origin + shape[2:])
    squared_distance = np.einsum("ij,ij->i", offset, offset)
    envelope = np.exp(-0.5 * squared_distance / radius**2)
    radial = offset * envelope[:, None] / 18.0
    motion = strength * radial
    if not derivative:
        return motion
    jacobian = np.empty((len(points), 3, 5), dtype=np.float32)
    jacobian[:, :, 0] = radial
    jacobian[:, :, 1] = motion * (squared_distance / radius**3)[:, None]
    jacobian[:, :, 2:] = motion[:, :, None] * offset[:, None, :] / radius**2
    for axis in range(3):
        jacobian[:, axis, axis + 2] -= strength * envelope / 18.0
    return motion, jacobian


class _StackFit:
    """One stack's image data and nuisance parameters for the joint solve."""

    def __init__(self, image, acquired, points, indices, normalized, basis, phase_basis,
                 channel, slices, geometry_size):
        self.coefficients = _cubic_image(image)
        self.blurred = _cubic_image(gaussian_filter(image, 0.9))
        self.observations = acquired.astype(np.float32)
        self.packet = _packet_basis(indices[:, 2 - channel] % 4)
        self.slice = indices[:, 2]
        self.receive = _receive_basis(normalized)
        self.basis = basis
        self.phase_basis = phase_basis
        self.points = points
        self.polarity = 1 - 2 * channel
        # Per stack: packet translations, log receive gains, packet log gains,
        # global offset, and a sparsely used log gain for each axial slice.
        start = geometry_size
        self.shift = slice(start, start + 9)
        self.bias = slice(start + 9, start + 9 + self.receive.shape[1])
        self.gain = slice(self.bias.stop, self.bias.stop + 3)
        self.offset = self.gain.stop
        self.attenuation = slice(self.offset + 1, self.offset + 1 + slices)
        self.local_size = self.attenuation.stop - start
        self.rows = np.arange(len(points))

    def predict(self, anatomy, bed_jacobian, phase, params, spacing,
                coarse):
        shift = self.packet @ params[self.shift].reshape(3, 3).T
        position = self.points + anatomy + shift
        position[:, 0] += self.polarity * phase.clip(-4.0, 4.0)
        exponent = (self.receive @ params[self.bias] + self.packet @ params[self.gain]
                    + params[self.attenuation][self.slice])
        scale = np.exp(np.clip(exponent, -2.1, 1.2))
        coefficients = self.blurred if coarse else self.coefficients
        values, gradient = _sample_image(coefficients, position, spacing)
        signal = scale * values
        prediction = signal + params[self.offset]
        residual = self.observations - np.clip(prediction, 0.0, 1.0)

        # For saturated predictions keep a gradient when the residual points
        # back toward the range of the image.
        residual = np.where(((prediction < 0) & (self.observations > 0.02)) |
                            ((prediction > 1) & (self.observations < 0.98)),
                            self.observations - prediction, residual)
        gradient *= scale[:, None]
        n = self.basis.shape[1]
        p = self.phase_basis.shape[1]
        jacobian = np.empty((len(values), len(params)), np.float32, order="F")
        for axis in range(3):
            jacobian[:, axis*n:(axis+1)*n] = self.basis * gradient[:, axis, None]
        phase_slope = self.polarity * gradient[:, 0]
        # A saturated estimate can move inward when the residual supports it.
        # Suppress small inward steps that are indistinguishable from noise.
        inward = (phase * residual * phase_slope < 0) & (np.abs(residual) > 0.017)
        phase_slope *= np.where(np.abs(phase) <= 4.0, 1.0, 0.4 * inward)
        jacobian[:, 3*n:3*n+p] = self.phase_basis * phase_slope[:, None]
        jacobian[:, 3*n+p:self.shift.start] = np.einsum("ni,nij->nj", gradient,
                                                      bed_jacobian)
        jacobian[:, self.shift] = (gradient[:, :, None] *
                                   self.packet[:, None, :]).reshape(len(values), 9)
        jacobian[:, self.bias] = self.receive * signal[:, None]
        jacobian[:, self.gain] = self.packet * signal[:, None]
        jacobian[:, self.offset] = 1.0
        jacobian[:, self.attenuation] = 0.0
        jacobian[self.rows, self.attenuation.start + self.slice] = signal
        active = ((prediction > 0) & (prediction < 1)) | (residual != 0)
        return residual, jacobian, active

    def prior(self, axial_penalty):
        prior = np.full(self.local_size, 0.0002, dtype=np.float32)
        first = self.shift.start
        prior[self.bias.start-first:self.gain.start-first] = 0.016
        prior[self.bias.start-first:self.bias.start-first+4] = 0.002
        prior[self.gain.start-first:self.offset-first] = 0.012
        prior[self.offset-first] = 0.02
        prior[self.attenuation.start-first:] = axial_penalty
        return prior


def _fit_reverse(pre, post, grid, spacing, initial, baseline, follow):
    support_mask = post[0] > 0
    use = support_mask & (follow == 0)
    if np.count_nonzero(use) < 60:
        return initial, np.zeros_like(initial)

    indices = np.argwhere(use)
    if len(indices) > 18000:
        # Bound the dense least-squares system on grids with unusually large
        # foreground support. Keep a repeatable sample across both stacks.
        rows = np.random.default_rng(0).choice(len(indices), 18000, replace=False)
        indices = indices[np.sort(rows)]
    selected = tuple(indices.T)
    points = grid[selected]
    support = grid[support_mask]
    anatomical_basis, normalized = _smooth_basis(points, support, spacing, 23.0, 215.0)
    phase_basis, _ = _smooth_basis(points, support, spacing, 26.0, 150.0)
    n = anatomical_basis.shape[1]
    p = phase_basis.shape[1]
    bed_start = 3*n + p
    geometry_size = bed_start + 5

    core = grid[(baseline == 1) | (baseline == 3)]
    cavity = grid[follow == 4]
    if len(core):
        core_center = core.mean(axis=0)
        center_index = np.rint(core_center / spacing).astype(int)
        bed_origin = core_center - initial[tuple(center_index)]
        if len(cavity):
            bed_origin = 0.65 * bed_origin + 0.35 * cavity.mean(axis=0)
    elif len(cavity):
        bed_origin = cavity.mean(axis=0)
    else:
        bed_origin = points.mean(axis=0)

    stacks = [_StackFit(pre[m], post[m][selected], points, indices, normalized,
                        anatomical_basis, phase_basis, m, pre.shape[-1],
                        geometry_size) for m in range(2)]
    params = np.zeros(geometry_size + sum(stack.local_size for stack in stacks),
                      dtype=np.float32)
    params[bed_start:geometry_size] = [1.0, 17.0, 0, 0, 0]
    reference = params.copy()
    affine_prior = [0.000025, 0.00006, 0.00006, 0.00006]
    anatomy_prior = np.tile(np.r_[affine_prior, np.full(n-4, 0.00034)], 3)
    phase_prior = np.r_[affine_prior, np.full(p-4, 0.00019)]
    bed_prior = [0.00013, 0.00016, 0.00010, 0.00010, 0.00010]
    geometry_prior = np.r_[anatomy_prior, phase_prior, bed_prior].astype(np.float32)
    stack_columns = []
    last = geometry_size
    for stack in stacks:
        stack_columns.append(np.r_[np.arange(geometry_size),
                                   np.arange(last, last + stack.local_size)])
        last += stack.local_size
    initial_points = initial[selected]

    def geometry(state):
        motion = initial_points + anatomical_basis @ state[:3*n].reshape(3, n).T
        local, jacobian = _bed_motion(points, state[bed_start:geometry_size], bed_origin, True)
        phase = phase_basis @ state[3*n:bed_start]
        return motion + local, jacobian, phase

    # Joint robust Gauss-Newton. The linear system has shared anatomy and
    # susceptibility columns, with separate translation and intensity columns.
    for iteration, robust_scale in enumerate((0.14, 0.11, 0.09, 0.09, 0.07, 0.05, 0.040,
                                               0.034, 0.032, 0.032, 0.032, 0.032, 0.032)):
        coarse = iteration < 3
        motion, bed_jacobian, phase = geometry(params)
        normal = np.zeros((len(params), len(params)), dtype=np.float32)
        rhs = np.zeros_like(params)
        current_prior = geometry_prior.copy()
        if iteration < 6:
            current_prior[bed_start+1:geometry_size] += 0.003
        priors = [current_prior]
        for stack, columns in zip(stacks, stack_columns):
            local_params = params[columns]
            residual, design, active = stack.predict(
                motion, bed_jacobian, phase, local_params, spacing, coarse)
            robust_weight = active / np.sqrt(1.0 + (residual / robust_scale)**2)
            # Cauchy influence in the final fit, with a wider initial basin.
            if iteration > 4:
                robust_weight *= robust_weight
            weight = np.sqrt(robust_weight).astype(np.float32)
            if coarse:
                affine_columns = np.r_[0:4, n:n+4, 2*n:2*n+4, 3*n:3*n+4,
                                       geometry_size:len(columns)]
                design = design[:, affine_columns]
                columns = columns[affine_columns]
            design *= weight[:, None]
            gram = ssyrk(1.0, design, trans=1, lower=1)
            normal[np.ix_(columns, columns)] += gram
            rhs[columns] += design.T @ (residual * weight)
            attenuation = local_params[stack.attenuation]
            # Shrink ordinary slices strongly so the periodic gain is identified.
            axial_penalty = 0.15 + 1.5 / (1.0 + (attenuation / 0.075)**2)
            priors.append(stack.prior(axial_penalty))
        prior = np.concatenate(priors)
        rhs -= prior * (params - reference)
        diagonal = normal.diagonal().copy()
        normal.flat[::len(params)+1] += prior + 0.0015 * diagonal
        try:
            update = cho_solve(cho_factor(normal, lower=True, check_finite=False),
                               rhs, check_finite=False)
        except LinAlgError:
            break
        if not np.isfinite(update).all():
            break
        # Limit steps while the two interleaved stacks settle into alignment.
        scale = max(1.0, np.max(np.abs(update[bed_start+1:geometry_size])) / 4.0)
        for stack, columns in zip(stacks, stack_columns):
            local_update = update[columns]
            scale = max(scale, np.max(np.abs(local_update[stack.shift])) / 2.5,
                        np.max(np.abs(local_update[stack.attenuation])) / 0.6)
        params += update / scale
        for stack, columns in zip(stacks, stack_columns):
            shift_columns = columns[stack.shift]
            translation_norm = np.linalg.norm(params[shift_columns])
            if translation_norm > 4.2:
                params[shift_columns] *= 4.2 / translation_norm
        params[bed_start] = np.clip(params[bed_start], -3.0, 13.0)
        params[bed_start+1] = np.clip(params[bed_start+1], 9.0, 29.0)
        params[bed_start+2:geometry_size] = params[bed_start+2:geometry_size].clip(-15, 15)
        if iteration == 2 and len(core):
            # Update the bed prior after the coarse global correction.
            midpoint = 0.5 * (support.min(axis=0) + support.max(axis=0))
            affine_correction = params[:3*n].reshape(3, n)[:, :4]
            affine_at_bed = affine_correction @ np.r_[1.0, (bed_origin - midpoint) / 55.0]
            bed_origin -= affine_at_bed * (0.65 if len(cavity) else 1.0)
        if iteration >= 9 and np.max(np.abs(update)) < 0.025:
            break

    # Reuse the fitted kernel span on the entire nominal grid.
    full_basis, _ = _smooth_basis(grid.reshape(-1, 3), support, spacing, 23.0, 215.0)
    displacement = full_basis @ params[:3*n].reshape(3, n).T
    bed_shape = params[bed_start:geometry_size]
    local = _bed_motion(grid.reshape(-1, 3), bed_shape, bed_origin).reshape(grid.shape)
    offset = grid - (bed_origin + bed_shape[2:])
    taper = np.exp(-np.einsum("...i,...i->...", offset, offset) / (0.5 * bed_shape[1]**2))
    return initial + displacement.reshape(grid.shape) + local, local * taper[..., None]


def _inverse_field(reverse, index, spacing):
    """Invert the sampled reverse map with trilinear edge replication."""
    forward = -reverse.copy()
    for _ in range(32):
        q = index + np.moveaxis(forward / spacing, -1, 0)
        inverse = -np.stack([map_coordinates(reverse[..., axis], q, order=1,
                                             mode="nearest", prefilter=False)
                             for axis in range(3)], axis=-1)
        error = np.max(np.abs(inverse - forward))
        forward = inverse
        if error < 1e-6:
            break
    return forward


def _valid_field(field, spacing):
    """Check the centred Jacobians and orientation of mapped tetrahedra."""
    if not np.isfinite(field).all() or np.max(np.abs(field)) > 25.0:
        return False
    derivatives = np.gradient(field, *spacing, axis=(0, 1, 2))
    jacobian = np.stack(derivatives, axis=-1) + np.eye(3)
    determinant = np.linalg.det(jacobian)
    if determinant.min() < 0.45 or determinant.max() > 2.25:
        return False

    # Edge vectors of each cell are expressed in voxel units. The sign of
    # the same permutation in the original grid sets the orientation test.
    mapping = field / spacing + np.moveaxis(np.indices(field.shape[:3]), 0, -1)

    def corner(offset):
        return mapping[tuple(slice(shift, dim - 1 + shift)
                             for shift, dim in zip(offset, mapping.shape[:3]))]

    low = corner((0, 0, 0))
    high = corner((1, 1, 1))
    for a, b, c in permutations(range(3)):
        offset = [0, 0, 0]
        offset[a] = 1
        first = corner(offset)
        offset[b] = 1
        second = corner(offset)
        determinant = np.einsum("...i,...i->...", first - low,
                                np.cross(second - first, high - second))
        parity = 1 if (b - a) * (c - a) * (c - b) > 0 else -1
        if np.any(parity * determinant <= 0):
            return False
    return True


def _round_trip(forward, reverse, index, spacing, pre_support, post_support):
    def residual(field, other, mask):
        coordinates = index[:, mask] + (field[mask] / spacing).T
        interpolated = np.column_stack([map_coordinates(other[..., axis], coordinates,
                                                        order=1, mode="nearest")
                                        for axis in range(3)])
        return interpolated + field[mask]

    baseline_error = residual(forward, reverse, pre_support)
    follow_error = residual(reverse, forward, post_support)
    mean_baseline = np.mean(np.sum(baseline_error**2, axis=1))
    mean_follow = np.mean(np.sum(follow_error**2, axis=1))
    return np.sqrt(0.5 * (mean_baseline + mean_follow))


def _balance_inverse(forward, reverse, index, spacing, pre_support, post_support):
    """Reduce interpolation error in the two sampled compositions."""
    q = index[:, post_support].T + reverse[post_support] / spacing
    q = q.clip(0.0, np.array(pre_support.shape) - 1)
    low = np.floor(q).astype(int)
    fraction = q - low
    destination, weights = [], []
    for corner in np.ndindex(2, 2, 2):
        destination.append(np.ravel_multi_index(
            np.minimum(low + corner, np.array(pre_support.shape) - 1).T,
            pre_support.shape))
        weights.append(np.prod(np.where(corner, fraction, 1 - fraction), axis=1))
    count = len(q)
    interpolation = csr_matrix(
        (np.concatenate(weights), (np.tile(np.arange(count), 8), np.concatenate(destination))),
        shape=(count, pre_support.size))
    nominal = forward.reshape(-1, 3)
    residual = reverse[post_support] + interpolation @ nominal
    ratio = count / np.count_nonzero(pre_support)
    anchor = ratio * np.where(pre_support.ravel(), 1.0, 0.35)
    normal = interpolation.T @ interpolation + diags(anchor)
    rhs = -(interpolation.T @ residual)
    correction = np.column_stack([cg(normal, rhs[:, axis], rtol=1e-5, maxiter=30)[0]
                                  for axis in range(3)])
    return (nominal + correction).reshape(forward.shape)


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    """Estimate the two anatomical pull fields in millimetres."""
    affine = affine_pre_to_post_mm(parameters, centre)
    reverse_affine = np.linalg.inv(affine)
    index = np.indices(pre.shape[1:], dtype=np.float64)
    grid = np.moveaxis(index, 0, -1) * spacing
    initial = grid @ (reverse_affine[:3, :3] - np.eye(3)).T + reverse_affine[:3, 3]
    pre_support = binary_fill_holes(np.any(pre > 0, axis=0)) | (baseline != 0)
    post_support = post[0] > 0
    with threadpool_limits(limits=2, user_api="blas"):
        if not np.any(pre_support) or (not np.any(initial) and np.array_equal(pre, post)):
            reverse, local_adjustment = initial, np.zeros_like(initial)
        else:
            reverse, local_adjustment = _fit_reverse(
                pre, post, grid, spacing, initial, baseline, follow)

        def checked_inverse(candidate):
            if not _valid_field(candidate, spacing):
                return None
            forward = _inverse_field(candidate, index, spacing)
            if np.any(pre_support) and np.any(post_support):
                error = _round_trip(forward, candidate, index, spacing,
                                    pre_support, post_support)
                if error > 0.043:
                    forward = _balance_inverse(forward, candidate, index, spacing,
                                               pre_support, post_support)
                    error = _round_trip(forward, candidate, index, spacing,
                                        pre_support, post_support)
                if error > 0.0445:
                    return None
            return forward if _valid_field(forward, spacing) else None

        forward = checked_inverse(reverse)
        if forward is not None:
            return forward, reverse

        # Excess compression in the inverse can originate at the centre of
        # the expansion. Adjust that neighbourhood before scaling the field.
        if np.any(local_adjustment):
            repaired = reverse - local_adjustment
            forward = checked_inverse(repaired)
            if forward is not None:
                low, high = 0.0, 1.0
                for _ in range(7):
                    middle = (low + high) / 2
                    candidate = reverse - middle * local_adjustment
                    trial = checked_inverse(candidate)
                    if trial is None:
                        low = middle
                    else:
                        high, repaired, forward = middle, candidate, trial
                return forward, repaired

        for _ in range(18):
            reverse *= 0.88
            forward = checked_inverse(reverse)
            if forward is not None:
                return forward, reverse

    return np.zeros_like(grid), np.zeros_like(grid)
