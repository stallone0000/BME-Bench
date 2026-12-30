# Modified for array inputs and physical displacement output. See LICENCE.
import numpy as np
from numba import njit
from scipy.fft import dctn, idctn
from scipy.ndimage import (distance_transform_edt, gaussian_filter, map_coordinates,
                           spline_filter)
from scipy.signal import fftconvolve
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits


def affine_pre_to_post_mm(parameters, centre):
    """Convert a centred 3D affine to global physical coordinates."""
    matrix = parameters[:9].reshape(3, 3)
    translation = parameters[9:]
    affine_pre_to_post_mm = np.eye(4)
    affine_pre_to_post_mm[:3, :3] = matrix
    affine_pre_to_post_mm[:3, 3] = translation + centre - matrix @ centre
    return affine_pre_to_post_mm


def _cubic(t):
    return ((1 - t)**3 / 6, (3*t**3 - 6*t*t + 4) / 6,
            (-3*t**3 + 3*t*t + 3*t + 1) / 6, t**3 / 6)


@njit(inline="always")
def _spline_axis(coordinate, spacing):
    index = int(np.floor(coordinate))
    t = coordinate - index
    weights = ((1 - t)**3 / 6, (3*t**3 - 6*t*t + 4) / 6,
               (-3*t**3 + 3*t*t + 3*t + 1) / 6, t**3 / 6)
    slopes = (-0.5*(1 - t)**2 / spacing, (1.5*t*t - 2*t) / spacing,
              (-1.5*t*t + t + 0.5) / spacing, 0.5*t*t / spacing)
    return index - 1, weights, slopes


@njit
def _sample_source(coefficients, points, spacing):
    """Evaluate both spline channels and analytic derivatives in physical units."""
    n = len(points)
    values = np.empty((n, 2), np.float32)
    gradients = np.empty((n, 2, 3), np.float32)
    for row in range(n):
        a, wa, da = _spline_axis(points[row, 0], spacing[0])
        b, wb, db = _spline_axis(points[row, 1], spacing[1])
        c, wc, dc = _spline_axis(points[row, 2], spacing[2])
        for channel in range(2):
            value, dx, dy, dz = 0., 0., 0., 0.
            for i in range(4):
                for j in range(4):
                    along_z, slope_z = 0., 0.
                    for k in range(4):
                        sample = coefficients[a+i, b+j, c+k, channel]
                        along_z += wc[k] * sample
                        slope_z += dc[k] * sample
                    value += wa[i] * wb[j] * along_z
                    dx += da[i] * wb[j] * along_z
                    dy += wa[i] * db[j] * along_z
                    dz += wa[i] * wb[j] * slope_z
            values[row, channel] = value
            gradients[row, channel, 0] = dx
            gradients[row, channel, 1] = dy
            gradients[row, channel, 2] = dz
    return values, gradients


class _Lattice:
    """Separable cubic B-spline basis and its exact transpose on the image grid."""

    def __init__(self, shape, spacing, step):
        self.axes = []
        self.transpose = []
        self.shape = tuple(int(np.ceil((n - 1) * s / step)) + 4
                           for n, s in zip(shape, spacing))
        self.volume = np.prod(step / spacing)
        for n, s, knots in zip(shape, spacing, self.shape):
            position = np.arange(n) * s / step
            cell = position.astype(int)
            basis = csr_matrix((np.stack(_cubic(position - cell), axis=1).ravel(),
                                (np.repeat(np.arange(n), 4),
                                 (cell[:, None] + np.arange(4)).ravel())),
                               shape=(n, knots), dtype=np.float32)
            self.axes.append(basis)
            self.transpose.append(basis.T.tocsr())

        frequencies = [4 * np.sin(np.pi * np.arange(n) / (2 * n))**2
                       for n in self.shape]
        self.laplacian = (frequencies[0][:, None, None]
                          + frequencies[1][None, :, None]
                          + frequencies[2][None, None, :]).astype(np.float32)

    @staticmethod
    def _apply(array, operators):
        # Cycle the first axis to the rear, leaving the component axis in place.
        for operator in operators:
            shape = array.shape
            array = operator @ array.reshape(shape[0], -1)
            array = np.moveaxis(array.reshape((operator.shape[0],) + shape[1:]), 0, 2)
        return array

    def expand(self, array):
        return self._apply(array, self.axes)

    def project(self, array):
        return self._apply(array, self.transpose)


def _spectral(array):
    return dctn(array, axes=(0, 1, 2), norm="ortho", workers=1)


def _spatial(array):
    return idctn(array, axes=(0, 1, 2), norm="ortho", workers=1)


def _radial_modes(grid, pre_labels, post_labels, affine):
    """Give the registration local expansion modes in the surgical region."""
    core = np.isin(pre_labels, (1, 3))
    cavity = post_labels == 4
    if cavity.any():
        bed = grid[cavity].mean(axis=0)
    elif core.any():
        bed = grid[core].mean(axis=0) @ affine[:3, :3].T + affine[:3, 3]
    else:
        return np.empty(grid.shape[:-1] + (3, 0), np.float32)

    offset = grid - bed
    squared_radius = np.sum(offset**2, axis=-1)
    modes = []
    for width in (10., 16., 24., 34.):
        envelope = np.exp(-0.5 * squared_radius / width**2)
        modes.append(offset * (envelope[..., None] / width))
    return np.stack(modes, axis=-1).astype(np.float32)


@njit
def _apply_tangent(displacement, photo, drift, slices, active, slice_index,
                   slopes, gain, trend):
    output = np.empty_like(gain)
    for row, index in enumerate(active):
        for channel in range(2):
            receive = photo[index, channel]
            for axis in range(3):
                receive += slices[axis][slice_index[axis, row], channel]
            result = receive * gain[row, channel] + .045 * photo[index, 2 + channel]
            for axis in range(3):
                result += slopes[row, channel, axis] * displacement[index, axis]
            for term in range(drift.shape[0]):
                result += trend[row, term, channel] * drift[term, channel]
            output[row, channel] = result
    return output


@njit
def _apply_tangent_transpose(signal, size, shape, active, slice_index,
                             slopes, gain, trend):
    deformation = np.zeros((size, 3), np.float32)
    photo = np.zeros((size, 4), np.float32)
    drift = np.zeros((trend.shape[1], 2), np.float32)
    slices = (np.zeros((shape[0], 2), np.float32), np.zeros((shape[1], 2), np.float32),
              np.zeros((shape[2], 2), np.float32))
    for row, index in enumerate(active):
        for channel in range(2):
            force = signal[row, channel]
            receive = force * gain[row, channel]
            photo[index, channel] = receive
            photo[index, 2 + channel] = .045 * force
            for axis in range(3):
                slices[axis][slice_index[axis, row], channel] += receive
                deformation[index, axis] += force * slopes[row, channel, axis]
            for term in range(trend.shape[1]):
                drift[term, channel] += force * trend[row, term, channel]
    return deformation, photo, drift, slices


class _Fit:
    """Robust joint fit of geometry and acquisition nuisance parameters."""

    def __init__(self, pre, post, spacing, baseline, follow, grid, reverse, modes):
        self.shape = grid.shape[:-1]
        self.spacing = spacing
        self.reverse = reverse
        self.modes = modes
        self.radial_basis = modes.reshape(grid.size, modes.shape[-1])
        self.size = int(np.prod(self.shape))
        self.coefficients = np.stack([
            spline_filter(np.pad(image, 12, mode="edge"), order=3, mode="nearest",
                          output=np.float32) for image in pre
        ], axis=-1)
        self.pre = pre
        self.grid = grid
        self.photo = _Lattice(self.shape, spacing, 26.)
        self.slice_index = np.indices(self.shape, dtype=np.int32).reshape(3, -1)

        # Out-of-skull zero fill has no corresponding tissue intensity.
        support_distance = distance_transform_edt(~np.any(pre > .02, axis=0),
                                                  sampling=spacing)
        source = (grid + reverse) / spacing
        nearby = map_coordinates(support_distance, np.moveaxis(source, -1, 0),
                                 order=1, mode="nearest") < 16.
        active = (np.max(post, axis=0) > .018) & nearby
        self.active = np.flatnonzero(active)
        self.points = grid.reshape(-1, 3)[self.active]
        self.observed = post.reshape(2, -1)[:, self.active].T.copy()
        self.slice_index = self.slice_index[:, self.active]
        tissue = np.array([1., .07, .37, .07, .004], dtype=np.float32)
        self.pre_weight = np.sqrt(tissue[baseline])
        self.post_weight = tissue[follow.ravel()[self.active]]
        self.ghost = np.zeros_like(self.observed)

        mid = np.array(self.shape) * spacing / 2
        xyz = (grid - mid) / max(mid)
        self.affine_basis = np.concatenate((xyz, np.ones(self.shape + (1,))),
                                           axis=-1).astype(np.float32)
        self.geom = None
        self.parts = []
        self.penalty = []
        self.photo_start = 0

    def _setup(self, step, noise):
        self.geom = None if step is None else _Lattice(self.shape, self.spacing, step)
        geom_shape = (4, 3) if self.geom is None else self.geom.shape + (3,)
        self.parts = [geom_shape, (self.modes.shape[-1],), self.photo.shape + (4,),
                      (3, 2)] + [(n, 2) for n in self.shape]
        self.photo_start = int(np.prod(geom_shape))
        # The cosine basis diagonalizes the lattice smoothness penalty and
        # leaves the affine stage free to correct low-frequency alignment.
        if self.geom is None:
            geom_penalty = .035
        else:
            lap = self.geom.laplacian[..., None]
            strength = self.geom.volume * (.0000013 + .045 * noise**2)
            geom_penalty = strength * (.16 + .45 * lap**2 + .27 * lap**4)
        photo_lap = self.photo.laplacian[..., None]
        photo_penalty = self.photo.volume * (
            np.array([.000055, .000055, .00042, .00042], np.float32)
            + .000055 * photo_lap**2)
        radial_penalty = np.array([.023, .003, .004, .030], dtype=np.float32)
        radial_penalty = radial_penalty[:self.modes.shape[-1]]
        self.penalty = [geom_penalty, radial_penalty, photo_penalty, .018, .024, .024, .024]

    def _unpack(self, vector):
        offset = 0
        arrays = []
        for shape in self.parts:
            size = int(np.prod(shape))
            arrays.append(vector[offset:offset + size].reshape(shape))
            offset += size
        return arrays

    @staticmethod
    def _pack(arrays):
        return np.concatenate([np.asarray(a, dtype=np.float32).ravel() for a in arrays])

    def _geometry(self, coefficients, radial):
        if self.geom is None:
            displacement = (self.affine_basis.reshape(-1, 4) @ coefficients).reshape(
                self.shape + (3,))
        else:
            displacement = self.geom.expand(_spatial(coefficients))
        return displacement + np.einsum("...r,r->...", self.modes, radial)

    def _photo_fields(self, photo, slices):
        fields = self.photo.expand(_spatial(photo)).reshape(-1, 4)[self.active]
        for indices, gain in zip(self.slice_index, slices):
            fields[:, :2] += gain[indices]
        return fields

    def _linearize(self, vector, cutoff):
        coefficients, radial, photo, drift, *slices = self._unpack(vector)
        displacement = self._geometry(coefficients, radial) + self.reverse
        source = (self.points + displacement.reshape(-1, 3)[self.active]) / self.spacing
        values, slopes = _sample_source(self.coefficients, np.clip(
            source, -9, np.array(self.shape) + 8) + 12, self.spacing)
        photo_fields = self._photo_fields(photo, slices)
        gain = 1 + .10 * photo_fields[:, :2]
        nonlinear = values * (values - .5)
        curvature = nonlinear * (values - .5)
        trend = np.stack((nonlinear, curvature, self.ghost), axis=1) * .15
        prediction = gain * values + .045 * photo_fields[:, 2:] + np.sum(
            trend * drift[None, :, :], axis=1)
        residual = prediction - self.observed
        # Clipped measurements bound the latent signal from one side.
        censored = ((self.observed == 0) & (prediction < 0)
                    | (self.observed >= 1) & (prediction > 1))
        residual[censored] = 0
        source_weight = map_coordinates(self.pre_weight, source.T, order=1, mode="nearest")
        tissue = np.minimum(self.post_weight, source_weight)
        weights = tissue[:, None] / (1 + (residual / cutoff)**2)**2
        weights[censored] = 0
        derivative = gain + .15 * ((2 * values - .5) * drift[0]
                                    + (values - .5) * (3 * values - .5) * drift[1])
        slopes *= derivative[..., None]
        return residual, weights, slopes, values * .10, trend

    def _forward(self, vector, slopes, gain, trend):
        coefficients, radial, photo, drift, *slices = self._unpack(vector)
        displacement = self._geometry(coefficients, radial).reshape(-1, 3)
        fields = self.photo.expand(_spatial(photo)).reshape(-1, 4)
        return _apply_tangent(displacement, fields, drift, tuple(slices),
                              self.active, self.slice_index, slopes, gain, trend)

    def _adjoint(self, signal, slopes, gain, trend):
        field, photo, drift, slices = _apply_tangent_transpose(
            signal, self.size, self.shape, self.active, self.slice_index, slopes, gain, trend)
        if self.geom is None:
            deformation = self.affine_basis.reshape(-1, 4).T @ field
        else:
            deformation = _spectral(self.geom.project(field.reshape(self.shape + (3,))))
        radial = np.einsum("nr,n->r", self.radial_basis, field.ravel())
        photo = _spectral(self.photo.project(photo.reshape(self.shape + (4,))))
        return self._pack([deformation, radial, photo, drift, *slices])

    def _preconditioner(self, weights, slopes, gain, trend):
        slopes_energy = np.sum(weights[..., None] * slopes**2, axis=1)
        if self.geom is None:
            basis = self.affine_basis.reshape(-1, 4)[self.active]
            deformation = (basis**2).T @ slopes_energy
        else:
            deformation = self._lattice_diagonal(self.geom, slopes_energy)
        modes = self.modes.reshape(np.prod(self.shape), 3, -1)[self.active]
        radial = np.einsum("ncr,nc->r", modes**2, slopes_energy)
        gain_energy = weights * gain**2
        photo_energy = np.concatenate((gain_energy, weights * .045**2), axis=1)
        photo = self._lattice_diagonal(self.photo, photo_energy)
        drift = np.sum(trend**2 * weights[:, None, :], axis=0)
        slices = [np.stack([np.bincount(index, weights=energy, minlength=n)
                            for energy in gain_energy.T], axis=-1)
                  for index, n in zip(self.slice_index, self.shape)]
        diagonal = [deformation, radial, photo, drift, *slices]
        return self._pack([a + b for a, b in zip(diagonal, self.penalty)])

    def _lattice_diagonal(self, lattice, energy):
        curvature = energy.sum(axis=0) / np.prod(self.shape) * lattice.volume
        return np.exp(-.36 * lattice.laplacian[..., None]) * curvature

    def _find_ghost(self, vector, residual, weights, slopes):
        """Look for a coherent shifted copy of anatomical edges in the residual."""
        displacement = self._geometry(*self._unpack(vector)[:2]) + self.reverse
        position = np.moveaxis((self.grid + displacement) / self.spacing, -1, 0)
        offsets = np.indices(tuple(2*n - 1 for n in self.shape), dtype=np.int16)
        centre = np.array(self.shape) - 1
        offsets -= centre.astype(np.int16)[:, None, None, None]
        radius = np.sum((offsets * self.spacing[:, None, None, None])**2, axis=0)
        search = (radius >= 13**2) & (radius <= 70**2)
        for channel in range(2):
            # The aligned image and the native image cover ghosting introduced
            # on either side of the resampling step.
            aligned = map_coordinates(self.pre[channel], position, order=3, mode="nearest")
            confidence = (weights[:, channel] * (self.post_weight >= .9)
                          / (1 + (np.linalg.norm(slopes[:, channel], axis=1) / .045)**4))
            valid = np.zeros(self.shape, np.float32)
            valid.flat[self.active] = confidence
            error = np.zeros(self.shape, np.float32)
            error.flat[self.active] = -confidence * residual[:, channel]
            error_energy = np.sum(confidence * residual[:, channel]**2)
            best = .12
            for source in (self.pre[channel], aligned):
                edges = source - gaussian_filter(source, .9)
                numerator = fftconvolve(error, edges[::-1, ::-1, ::-1])
                energy = fftconvolve(valid, (edges**2)[::-1, ::-1, ::-1])
                normalization = np.sqrt(np.maximum(energy * error_energy, 1.e-10))
                agreement = np.where(search & (energy > .6), numerator / normalization, 0)
                index = np.unravel_index(np.argmax(agreement), agreement.shape)
                amplitude = numerator[index] / max(energy[index], 1.e-6)
                if agreement[index] > best and amplitude > .017:
                    shift = np.asarray(index) - centre
                    coordinates = np.moveaxis(self.grid / self.spacing - shift, -1, 0)
                    displaced = map_coordinates(source, coordinates, order=1,
                                                mode="constant", cval=0)
                    self.ghost[:, channel] = displaced.ravel()[self.active]
                    best = agreement[index]
        return self.ghost.any()

    def _noise_level(self, residual, weights, slopes):
        healthy = ((self.post_weight >= .9)[:, None] & (weights > .38)
                   & (np.linalg.norm(slopes, axis=-1) < .048)
                   & (self.observed > .1) & (self.observed < .97))
        if np.count_nonzero(healthy) < 50:
            return None
        return max(.003, float(np.median(np.abs(residual[healthy]))) / .65)

    def solve(self, step, noise, iterations, prior_photo=None, initial_radial=None):
        """Reweight residuals and solve damped normal equations with matrix-free CG."""
        self._setup(step, noise)
        vector = self._pack([np.zeros(shape, np.float32) for shape in self.parts])
        if prior_photo is not None:
            vector[self.photo_start + self.modes.shape[-1]:] = prior_photo
        if initial_radial is not None:
            self._unpack(vector)[1][:] = initial_radial

        regularization = self._pack([np.broadcast_to(p, s) for p, s in
                                     zip(self.penalty, self.parts)])
        for iteration in range(iterations):
            if step is not None and iteration == 5:
                estimate = self._noise_level(residual, weights, slopes)
                if estimate is not None:
                    noise = np.clip(estimate, .62 * noise, 1.2 * noise)
                    self._setup(step, noise)
                    regularization = self._pack([np.broadcast_to(p, s) for p, s in
                                                 zip(self.penalty, self.parts)])
            cutoff = max(2.9 * noise, .011) + (.065 if step is None else .011) * .55**iteration
            residual, weights, slopes, gain, trend = self._linearize(vector, cutoff)

            if step is not None and iteration == 5:
                if self._find_ghost(vector, residual, weights, slopes):
                    residual, weights, slopes, gain, trend = self._linearize(vector, cutoff)

            def normal(delta):
                projected = self._forward(delta, slopes, gain, trend)
                return (self._adjoint(weights * projected, slopes, gain, trend)
                        + regularization * delta)

            gradient = self._adjoint(weights * residual, slopes, gain, trend)
            rhs = -gradient - regularization * vector
            diagonal = self._preconditioner(weights, slopes, gain, trend)
            update = _conjugate_gradient(normal, rhs, diagonal, 25 if step is None else 37)
            geometry = self._unpack(update)[:2]
            maximum = np.max(np.abs(self._geometry(*geometry)))
            fraction = min(1., 3. / max(maximum, 1.e-6))
            vector += fraction * update
        estimate = self._noise_level(residual, weights, slopes)
        if estimate is not None:
            noise = estimate

        coeff, radial = self._unpack(vector)[:2]
        displacement = self._geometry(coeff, np.zeros_like(radial))
        return displacement, radial, vector[self.photo_start + len(radial):], noise


def _conjugate_gradient(normal, rhs, diagonal, iterations):
    solution = np.zeros_like(rhs)
    residual = rhs.copy()
    z = residual / diagonal
    direction = z.copy()
    rz = np.sum(residual * z, dtype=np.float64)
    threshold = max(1.e-12, rz * .00012)
    for _ in range(iterations):
        if not np.isfinite(rz) or rz < threshold:
            break
        applied = normal(direction)
        curvature = np.sum(direction * applied, dtype=np.float64)
        if not np.isfinite(curvature) or curvature <= 0:
            break
        alpha = rz / curvature
        solution += alpha * direction
        residual -= alpha * applied
        z = residual / diagonal
        next_rz = np.sum(residual * z, dtype=np.float64)
        direction *= next_rz / rz
        direction += z
        rz = next_rz
    return solution


def _sample_field(field, positions):
    axes = np.moveaxis(positions, -1, 0)
    return np.stack([map_coordinates(part, axes, order=1, mode="nearest")
                     for part in np.moveaxis(field, -1, 0)], axis=-1)


def _inverse_field(reverse, indices, spacing):
    forward = -reverse
    for iteration in range(48):
        updated = -_sample_field(reverse, indices + forward / spacing)
        if np.max(np.abs(updated - forward)) < 1.e-5:
            return updated
        forward = updated if iteration < 24 else (forward + updated) * .5
    return forward


def _valid_field(field, spacing):
    if not np.isfinite(field).all() or np.max(np.abs(field)) > 25.:
        return False
    gradient = np.stack([np.stack(np.gradient(component, *spacing), axis=-1)
                         for component in np.moveaxis(field, -1, 0)], axis=-2)
    determinant = np.linalg.det(gradient + np.eye(3))
    return determinant.min() >= .30 and determinant.max() <= 2.85


def _consistent_fields(reverse, indices, spacing, support):
    """Check the sampled maps and correct large edge-clamping residuals."""
    for _ in range(24):
        if _valid_field(reverse, spacing):
            for _ in range(3):
                forward = _inverse_field(reverse, indices, spacing)
                if not _valid_field(forward, spacing):
                    break
                residual = reverse + _sample_field(forward, indices + reverse / spacing)
                reverse_mse = (np.mean(np.sum(residual[support]**2, axis=-1))
                               if support.any() else 0.)
                forward_residual = forward + _sample_field(
                    reverse, indices + forward / spacing)
                forward_bound = np.max(np.sum(forward_residual**2, axis=-1))
                if (forward_bound + reverse_mse) * .5 <= .085**2:
                    return forward, reverse
                # Composition of sampled maps is least accurate at grid faces,
                # where one of the maps may be evaluated beyond the image.
                magnitude = np.linalg.norm(residual, axis=-1, keepdims=True)
                shrink = np.maximum(0., 1. - .05 / np.maximum(magnitude, 1.e-6))
                correction = residual * shrink
                candidate = reverse - .75 * correction
                if not _valid_field(candidate, spacing):
                    break
                reverse = candidate
        reverse *= .85
    return _inverse_field(reverse, indices, spacing), reverse


def register_recurrence(pre, post, spacing, parameters, centre, baseline, follow):
    """Fit the follow-up pull map and invert it on the baseline voxel grid."""
    affine = affine_pre_to_post_mm(parameters, centre)
    indices = np.moveaxis(np.indices(pre.shape[1:], dtype=np.float64), 0, -1)
    grid = indices * spacing
    with threadpool_limits(limits=2, user_api="blas"):
        inverse = np.linalg.inv(affine)
        reverse = grid @ (inverse[:3, :3] - np.eye(3)).T + inverse[:3, 3]
        if np.array_equal(pre, post) and np.max(np.abs(reverse)) < 1.e-8:
            return reverse.copy(), reverse

        modes = _radial_modes(grid, baseline, follow, affine)
        fit = _Fit(pre, post, spacing, baseline, follow, grid, reverse, modes)
        if len(fit.active):
            affine_update, radial, photo, noise = fit.solve(None, .008, 6)
            fit.reverse = reverse + affine_update
            update, radial, _, _ = fit.solve(9.2, min(noise, .020), 11, photo, radial)
            candidate = fit.reverse + update + modes @ radial
            if np.isfinite(candidate).all():
                reverse = candidate

        return _consistent_fields(reverse, indices, spacing, post[0] > 0)
