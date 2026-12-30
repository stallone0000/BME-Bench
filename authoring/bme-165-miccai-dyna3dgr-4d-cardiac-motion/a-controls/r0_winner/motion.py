"""Joint estimation of material motion and contrast from slice exposures."""
import ctypes

import numpy as np
from scipy.linalg import cho_factor, cho_solve, null_space
from scipy.linalg.blas import dsyrk, ssyrk
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from native import render


def _time_covariance(time, length):
    separation = time[:, None] - time
    chord = np.sin(np.pi * separation) / (np.pi * length)
    covariance = (1.0 + np.sqrt(3.0) * abs(chord)) * np.exp(-np.sqrt(3.0) * abs(chord))
    return covariance[1:, 1:] - np.outer(covariance[1:, 0], covariance[0, 1:])


def _motion_prior(case):
    """Precision in the control coordinates, conditional on the ED state."""
    nodes = case['nodes']
    count = len(nodes)
    time = case['time']
    axial = nodes[:, 0] - nodes[:, 0].mean()
    in_plane = nodes[:, 1:] - case['center'][:, 1:].mean(axis=0)
    direction = in_plane / np.maximum(np.linalg.norm(in_plane, axis=1, keepdims=True), 1.0)
    axial /= max(np.std(axial), 1.0)
    in_plane /= max(np.sqrt(np.mean(in_plane**2)), 1.0)
    local = np.column_stack((axial, in_plane))
    distance = cdist(local, local)
    smooth = (1 + distance) * np.exp(-distance)
    z, x, y = local.T
    c, s = direction.T
    global_shape = np.column_stack((np.ones(count), z, x, y, z*x, z*y,
                                    x*x-y*y, x*y, z*z, c, s, z*c, z*s))
    global_shape[:, 1:] /= np.maximum(np.linalg.norm(global_shape[:, 1:], axis=0)
                                      / np.sqrt(count), 1.0)
    global_shape = global_shape @ global_shape.T / 5.0
    broad_time = _time_covariance(time, 0.20)
    local_time = _time_covariance(time, 0.18)
    time_size = len(time) - 1
    identity = np.eye(count)
    priors = []
    for broad, regional, independent in [(5.5, 1.35, 0.48), (0.26, 0.085, 0.032)]:
        spatial_cov = regional**2 * smooth + independent**2 * identity
        cov = broad**2 * np.kron(broad_time, global_shape)
        cov += np.kron(local_time, spatial_cov)
        cov += (0.23 * independent)**2 * np.eye(time_size * count)
        priors.append(cho_solve(cho_factor(cov), np.eye(len(cov))))
    return priors


def _orthogonal_groups(patterns):
    """Get successive orthogonal subspaces from ordered sets of patterns."""
    groups = []
    used = np.empty((len(patterns[0]), 0))
    for pattern in patterns:
        perpendicular = pattern - used @ (used.T @ pattern)
        u, singular, _ = np.linalg.svd(perpendicular, full_matrices=False)
        group = u[:, singular > 1e-7]
        if group.shape[1]:
            groups.append(group)
            used = np.column_stack((used, group))
        else:
            groups.append(np.empty((len(used), 0)))
    groups.append(null_space(used.T))
    return groups


def _regional_modes(case, d, width_change):
    nodes = case['nodes']
    time = case['time']
    weights = case['weights']
    axial = nodes[:, 0] - nodes[:, 0].mean()
    axial /= max(np.std(axial), 1.0)
    radial = nodes[:, 1:] - case['center'][:, 1:].mean(axis=0)
    radial /= np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-9)
    radial[np.linalg.norm(radial, axis=1) < .5] = (1., 0.)
    c, s = radial.T
    spatial_groups = _orthogonal_groups([
        np.ones((len(nodes), 1)),
        axial[:, None],
        np.column_stack((c, s)),
        np.column_stack((axial*c, axial*s)),
        np.column_stack((c*c-s*s, c*s)),
        (axial**2)[:, None]
    ])

    material_d = weights @ d
    material_s = weights @ width_change
    center = case['center']
    direction = center[:, 1:] - center[:, 1:].mean(axis=0)
    direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1.0)
    shortening = center[:, 0] - center[:, 0].mean()
    shortening /= max(np.std(shortening), 1.0)
    signals = np.column_stack((material_s.mean(axis=1) * 11.0,
                               np.mean(material_d[..., 1:] * direction, axis=1).sum(axis=1),
                               (material_d[..., 0] * shortening).mean(axis=1)))
    frequency = 2*np.pi*np.arange(1, 4)
    angle = time[1:, None] * frequency
    fourier = np.column_stack((np.cos(angle)-1, np.sin(angle)))
    strength = np.array([1.0, .50, .16] * 2)
    base = (fourier * strength**2) @ fourier.T + .024 * _time_covariance(time, .15)
    regression = np.linalg.solve(fourier.T @ fourier + np.diag(.004 / strength**2),
                                 fourier.T)
    signals = fourier @ (regression @ signals[1:])
    u, singular, _ = np.linalg.svd(signals, full_matrices=False)
    pulse = u[:, :1] if singular[0] > .12 else fourier[:, :1]
    derivative_operator = np.column_stack((-np.sin(angle)*frequency,
                                            (np.cos(angle)-1)*frequency))
    derivative = derivative_operator @ (regression @ pulse)
    temporal_groups = _orthogonal_groups([pulse, derivative, fourier[:, [0, 3, 1, 4]]])
    temporal_scales = []
    for i, group in enumerate(temporal_groups):
        spectrum, rotate = np.linalg.eigh(group.T @ base @ group)
        temporal_groups[i] = group @ rotate
        if i < 2:
            temporal_scales.append(np.full(group.shape[1], np.sqrt(len(time) - 1)))
        else:
            temporal_scales.append(np.sqrt(np.maximum(spectrum, .018)))
    rotation = np.zeros((3, 3, len(nodes)))
    rotation[0, 0] = 1
    rotation[1, 1], rotation[1, 2] = c, -s
    rotation[2, 1], rotation[2, 2] = s, c
    return spatial_groups, temporal_groups, temporal_scales, rotation


def _learn_prior(case, d, width_change, data_normal, data_rhs, peak_scale, sigma):
    """Fit grouped prior scales to the likelihood of the linearized acquisition."""
    spatial, temporal, temporal_scales, rotation = _regional_modes(case, d, width_change)
    nodes = len(case['nodes'])
    peaks = len(peak_scale)
    dimension = len(data_rhs)
    basis = np.zeros((dimension, dimension))
    basis[:peaks, :peaks] = np.eye(peaks)
    scales = np.empty(dimension)
    scales[:peaks] = peak_scale
    groups = {}
    offset = peaks
    for component in range(6):
        if component < 3:
            spatial_sd = [3., 2., 1.8, .86, .76, .60, .36]
        else:
            spatial_sd = [.20, .060, .077, .038, .035, .031, .023]
        temporal_sd = [1., .38, .30, .28] if component < 3 else [1., .42, .22, .24]
        for i, space in enumerate(spatial):
            for j, time in enumerate(temporal):
                block = np.kron(time, space)
                count = block.shape[1]
                if not count:
                    continue
                columns = slice(offset, offset + count)
                view = basis[peaks:, columns].reshape(len(d)-1, 6, nodes, count)
                local = block.reshape(len(d)-1, nodes, count)
                if component < 3:
                    view[:, :3] = local[:, None] * rotation[:, component, :][None, :, :, None]
                else:
                    view[:, component] = local
                length = np.sqrt(nodes / space.shape[1])
                scales[columns] = (spatial_sd[i] * temporal_sd[j] * length
                                   * np.repeat(temporal_scales[j], space.shape[1]))
                # Pool evidence for fine regional variation across the
                # principal widths, while leaving their estimates independent.
                category = 3 if component >= 3 and i >= 2 else component
                groups.setdefault((category, i, j), []).extend(range(offset, offset + count))
                offset += count
    groups = [np.asarray(group) for group in groups.values()]
    factor = basis * (scales / sigma)
    gram = factor.T @ data_normal @ factor
    gram = (gram + gram.T) * .5
    rhs = factor.T @ data_rhs / sigma
    variance = np.ones(dimension)
    identity = np.eye(dimension)
    for _ in range(9):
        precision = gram.copy()
        precision.flat[::dimension+1] += 1 / variance
        try:
            chol = cho_factor(precision, check_finite=False)
        except np.linalg.LinAlgError:
            floor = np.linalg.eigvalsh(precision)[0]
            precision.flat[::dimension+1] += max(1e-7, .01 - floor)
            chol = cho_factor(precision, check_finite=False)
        estimate = cho_solve(chol, rhs, check_finite=False)
        covariance = cho_solve(chol, identity, check_finite=False).diagonal()
        for group in groups:
            effective_dof = np.sum(1 - covariance[group] / variance[group])
            energy = np.dot(estimate[group], estimate[group])
            new = (energy + .11) / (max(effective_dof, 0.0) + .55)
            variance[group] = np.clip(np.sqrt(variance[group] * new), .018, 14.0)
    return (basis * ((sigma / scales)**2 / variance)) @ basis.T


def _huber(residual, limit):
    magnitude = np.abs(residual)
    clipped = np.clip(residual, -limit, limit)
    loss = np.dot(clipped.ravel(), (residual - 0.5 * clipped).ravel())
    weights = limit / np.maximum(magnitude, limit)
    return loss, weights


def _contaminated_gaussian(residual, sigma, axis=None):
    squared = (residual / sigma)**2
    narrow = .985 / np.sqrt(2 * np.pi)
    broad = .015 / (12 * np.pi)
    gaussian = narrow * np.exp(-.5 * squared)
    cauchy = broad / (1 + squared / 144)
    density = gaussian + cauchy
    loss = -sigma**2 * np.log(density / (narrow + broad)).sum(axis=axis)
    weights = (gaussian + 2 * cauchy / (144 + squared)) / density
    return loss, weights


class _CineFit:
    def __init__(self, case, lib):
        self.case = case
        self.lib = lib
        self.y = case['cine']
        self.valid = case['valid']
        self.t, *self.shape = self.y.shape
        self.nz, self.height, self.width = self.shape
        self.mix = case['mix']
        self.spacing = np.ascontiguousarray(case['spacing'])
        self.center = case['center']
        self.basis = np.ascontiguousarray(case['basis'])
        self.weights = np.ascontiguousarray(case['weights'])
        self.spatial = case['spatial']
        self.base_width = case['width']
        self.n, self.m = self.weights.shape
        self.block = 6 * self.m
        self.size = self.n + (self.t - 1) * self.block
        self.sigma = max(float(case['noise']), 1e-5)
        self.initial = np.zeros(self.size)
        peak = np.clip(case['peak'], 0.04, 1.0)
        self.initial[:self.n] = peak
        self.prior = np.zeros((self.size, self.size))
        self.prior[np.arange(self.n), np.arange(self.n)] = (self.sigma / np.maximum(0.12 * peak, .008))**2
        if self.t > 1:
            self.set_motion_prior(*_motion_prior(case))

        linearize = lib.cine_linearize
        linearize.argtypes = [ctypes.c_int] * 5 + [ctypes.c_void_p] * 8
        linearize.restype = None
        self.linearize = linearize
        self.ghosts = {}
        self.observed = [(t, z, np.flatnonzero(self.valid[t, z]))
                         for z in range(self.nz) for t in range(self.t)
                         if np.any(self.valid[t, z])]
        rows_by_slice = [[] for _ in range(self.nz)]
        for t, z, pixels in self.observed:
            times = tuple(np.flatnonzero(self.mix[z, t] > 1e-9))
            rows_by_slice[z].append((t, pixels, times))
        self.exposure_groups = []
        for z, rows in enumerate(rows_by_slice):
            groups = {}
            for t, pixels, times in rows:
                groups.setdefault(times, []).append((t, pixels))
            self.exposure_groups.extend((z, times, group) for times, group in groups.items())

    def set_motion_prior(self, displacement, width):
        for k in range(6):
            columns = self.n + k * self.m + np.arange(self.t - 1)[:, None] * self.block + np.arange(self.m)
            columns = columns.ravel()
            self.prior[np.ix_(columns, columns)] = self.sigma**2 * (displacement if k < 3 else width)

    def loss(self, residual, limit, fine):
        if fine:
            return _contaminated_gaussian(residual, self.sigma)
        return _huber(residual, limit)

    def unpack(self, parameters):
        controls = np.zeros((self.t, 6, self.m))
        controls[1:] = parameters[self.n:].reshape(-1, 6, self.m)
        return controls[:, :3].transpose(0, 2, 1), 1 + controls[:, 3:].transpose(0, 2, 1)

    def records(self, parameters):
        d, s = self.unpack(parameters)
        factor = self.weights @ s
        variance = (self.base_width * factor)**2
        inv_variance = 1 / variance
        records = np.empty((self.t, self.n, 16))
        records[..., :3] = self.center + self.weights @ d
        records[..., 3] = parameters[:self.n]
        records[..., 4:13] = ((self.basis * inv_variance[..., None, :])
                              @ self.basis.transpose(0, 2, 1)).reshape(self.t, self.n, 9)
        records[..., 13:] = 3.75 * np.sqrt((self.basis**2 @ variance[..., None])[..., 0])
        return records, factor, inv_variance

    def predict(self, parameters, derivatives=False):
        records, factor, inv_variance = self.records(parameters)
        if derivatives:
            volumes = np.zeros_like(self.y)
            jacobian = np.zeros((*self.y.shape, self.n + self.block), dtype=np.float32)
            for t in range(self.t):
                arrays = (self.spacing, records[t], self.weights, self.basis,
                          factor[t], inv_variance[t], volumes[t], jacobian[t])
                self.linearize(self.n, *self.shape, self.m,
                               *(arr.ctypes.data for arr in arrays))
        else:
            volumes = np.stack([render(self.lib, self.shape, self.spacing, frame)
                                for frame in records])
            jacobian = None
        mixed = np.einsum('ztk,kzxy->tzxy', self.mix, volumes, optimize=False)
        return mixed, jacobian

    def echo_candidates(self, plane, residual, mask):
        """Shortlist shifts by matched filtering on the valid part of a plane."""
        background_weight = mask / (1 + (plane / max(10*self.sigma, .12))**2)
        clipped = np.clip(residual, -9*self.sigma, 9*self.sigma)
        candidates = set()
        for axis in range(2):
            length = plane.shape[axis]
            if length < 2:
                continue
            weighted_residuals = np.stack((mask * clipped, background_weight * clipped))
            signal = np.fft.rfft(plane, axis=axis).conj()
            corr = (signal * np.fft.rfft(weighted_residuals, axis=axis+1)).sum(axis=2-axis)
            corr = np.fft.irfft(corr, n=length, axis=-1)
            power = np.fft.rfft(plane**2, axis=axis).conj()
            weighting = np.stack((mask, background_weight**2))
            norm = (power * np.fft.rfft(weighting, axis=axis+1)).sum(axis=2-axis)
            norm = np.fft.irfft(norm, n=length, axis=-1)
            score = corr / np.sqrt(np.maximum(norm, (2*self.sigma)**2))
            score[:, 0] = -np.inf
            for scores in score:
                for shift in np.argsort(scores)[-3:]:
                    if scores[shift] > 3.5 * self.sigma:
                        candidates.add((axis, int(shift)))
        return candidates

    def adjust_ghosts(self, mixed, limit, detect, fine=False):
        """Profile the gain of each plausible in-plane circular echo."""
        for t, z, pixels in self.observed:
            key = t, z
            plane = mixed[key]
            residual = self.y[key] - plane
            previous = self.ghosts.get(key)
            candidates = self.echo_candidates(plane, residual, self.valid[key]) if detect else set()
            if previous is not None:
                candidates.add(previous[:2])
            if not candidates:
                continue
            candidates = sorted(candidates)
            template = np.stack([np.roll(plane, shift, axis=axis).ravel()[pixels]
                                 for axis, shift in candidates])
            target = residual.ravel()[pixels]
            # A convex starting estimate lets the redescending loss recover
            # strong ghosts whose residuals initially sit outside its core.
            gain = np.zeros(len(candidates))
            for i in range(12):
                difference = target - gain[:, None] * template
                if fine and i >= 5:
                    weight = _contaminated_gaussian(difference, self.sigma)[1]
                else:
                    weight = limit / np.maximum(abs(difference), limit)
                weighted = weight * template
                updated = np.clip(np.sum(weighted * target, axis=1)
                                  / np.maximum(np.sum(weighted * template, axis=1), 1e-15),
                                  0, 1.)
                if i >= 5 and np.max(abs(updated - gain)) < 1e-6:
                    break
                gain = updated
            errors = target - gain[:, None] * template
            if fine:
                losses = _contaminated_gaussian(errors, self.sigma, axis=1)[0]
            else:
                bounded = np.clip(errors, -limit, limit)
                losses = np.sum(bounded * (errors - .5 * bounded), axis=1)
            baseline = self.loss(target, limit, fine)[0]
            penalties = np.full(len(gain), (18 if fine else 25) * self.sigma**2)
            if previous is not None:
                penalties[candidates.index(previous[:2])] *= .63
            selected = int(np.argmin(losses + penalties))
            if losses[selected] + penalties[selected] < baseline and gain[selected] > .008:
                self.ghosts[key] = (*candidates[selected], gain[selected])
            else:
                self.ghosts.pop(key, None)

    def residual(self, mixed):
        prediction = mixed.copy()
        for (t, z), (axis, shift, gain) in self.ghosts.items():
            prediction[t, z] += gain * np.roll(mixed[t, z], shift, axis=axis)
        return (self.y - prediction) * self.valid

    def normal_equations(self, jacobian, mixed, residual, weight):
        normal = self.prior.copy()
        rhs = np.zeros(self.size)
        triangle = np.triu_indices(self.size, 1)
        peak_indices = np.arange(self.n)
        all_controls = np.arange(self.block)
        width = self.width
        pixel_count = self.height * width
        dtype, syrk = (np.float64, dsyrk) if self.sigma < .007 else (np.float32, ssyrk)
        for z, used_times, rows in self.exposure_groups:
            frame_jac = jacobian[:, z].reshape(self.t, pixel_count, -1)
            support = np.any(frame_jac[list(used_times), :, :self.n] != 0, axis=0)
            peak_columns = peak_indices[support.any(axis=0)]
            support = support.any(axis=1)
            if not peak_columns.size:
                continue
            col_count = len(peak_columns)
            frame_columns = {t: col_count + i * self.block
                             for i, t in enumerate(t for t in used_times if t > 0)}
            columns = np.concatenate([peak_columns] + [
                self.n + (t - 1) * self.block + all_controls for t in frame_columns])
            left = 0
            design = np.zeros((sum(len(pixels) for _, pixels in rows), len(columns)),
                              dtype=dtype)
            targets = np.zeros(len(design), dtype=dtype)
            for t, pixels in rows:
                ghost = self.ghosts.get((t, z))
                if ghost is None:
                    pixels = pixels[support[pixels]]
                else:
                    axis, shift, gain = ghost
                    if axis == 0:
                        source = (pixels - shift * width) % pixel_count
                    else:
                        source = pixels - pixels % width + (pixels % width - shift) % width
                    selected = support[pixels] | support[source]
                    pixels, source = pixels[selected], source[selected]
                values = residual[t, z].ravel()[pixels]
                weights = weight[t, z].ravel()[pixels]
                right = left + len(pixels)
                panel = design[left:right]
                for k in used_times:
                    exposure = np.float32(self.mix[z, t, k])
                    derivatives = frame_jac[k, pixels]
                    if ghost is not None:
                        derivatives += np.float32(gain) * frame_jac[k, source]
                    panel[:, :col_count] += exposure * derivatives[:, peak_columns]
                    if k:
                        start = frame_columns[k]
                        panel[:, start:start+self.block] = exposure * derivatives[:, self.n:]
                root = np.sqrt(weights).astype(dtype)
                panel *= root[:, None]
                target = (values * root).astype(dtype)
                if ghost is not None:
                    nuisance = (mixed[t, z].ravel()[source] * root).astype(dtype)
                    norm = np.linalg.norm(nuisance)
                    if norm > 1e-9:
                        nuisance /= norm
                        panel -= nuisance[:, None] * (nuisance @ panel)
                        target -= nuisance * np.dot(nuisance, target)
                targets[left:right] = target
                left = right
            if left:
                design = design[:left]
                gram = syrk(1.0, design.T)
                normal[np.ix_(columns, columns)] += gram
                rhs[columns] += design.T @ targets[:left]
        normal[triangle[1], triangle[0]] = normal[triangle]
        return normal, rhs

    def determinants(self, parameters):
        d, _ = self.unpack(parameters)
        deformation = np.eye(3) + np.einsum('tmi,nmj->tnij', d, self.spatial)
        return np.linalg.det(deformation), deformation

    def guard(self, parameters, derivative=True):
        determinants, matrix = self.determinants(parameters)
        values = determinants[1:]
        excess = values - np.clip(values, .403, 1.597)
        if not derivative:
            return excess.ravel(), None
        active = np.nonzero(excess)
        jacobian = np.zeros((len(active[0]), self.size))
        for row, (t, n) in enumerate(zip(*active)):
            a, b, c = matrix[t + 1, n]
            cofactors = np.stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)))
            start = self.n + t * self.block
            jacobian[row, start:start+3*self.m] = (cofactors @ self.spatial[n].T).ravel()
        return excess[active], jacobian

    def bound(self, parameters):
        parameters[:self.n] = np.clip(parameters[:self.n], .04, 1.)
        controls = parameters[self.n:].reshape(-1, 6, self.m)
        controls[:, :3] = np.clip(controls[:, :3], -14., 14.)
        controls[:, 3:] = np.clip(controls[:, 3:], -.45, .60)
        return parameters

    def solve(self):
        parameters = self.initial.copy()
        damping = 5e-4
        for iteration in range(17):
            mixed, jacobian = self.predict(parameters, derivatives=True)
            limit = self.sigma * (6.0 if iteration < 2 else 4.0 if iteration < 4 else 3.0)
            fine = iteration >= 5
            if iteration >= 3:
                self.adjust_ghosts(mixed, limit, detect=iteration in (3, 5, 8, 11), fine=fine)
            residual = self.residual(mixed)
            data_loss, weight = self.loss(residual, limit, fine)
            deviation = parameters - self.initial
            prior_grad = self.prior @ deviation
            normal, rhs = self.normal_equations(jacobian, mixed, residual, weight)
            del jacobian
            if iteration in (5, 8) and self.t >= 5:
                d, s = self.unpack(parameters)
                data_normal = normal - self.prior
                peak_scale = np.maximum(.12 * self.initial[:self.n], .008)
                self.prior = _learn_prior(self.case, d, s-1, data_normal,
                                          rhs + data_normal @ deviation,
                                          peak_scale, self.sigma)
                normal = data_normal + self.prior
                prior_grad = self.prior @ deviation
                damping = min(damping, 5e-4)
            strength = 12.0
            excess, derivative = self.guard(parameters)
            loss = data_loss + 0.5 * (deviation @ prior_grad + strength * (excess @ excess))
            rhs -= prior_grad
            if excess.size:
                normal += strength * (derivative.T @ derivative)
                rhs -= strength * (derivative.T @ excess)
            diagonal = np.maximum(np.diag(normal), 1e-7)
            accepted = False
            for _ in range(5):
                damped = normal.copy()
                damped.flat[::self.size+1] += damping * diagonal
                try:
                    step = cho_solve(cho_factor(damped, check_finite=False), rhs, check_finite=False)
                except np.linalg.LinAlgError:
                    damping *= 10
                    continue
                for fraction in (1.0, .5, .25, .125):
                    trial = self.bound(parameters + fraction * step)
                    new_mixed, _ = self.predict(trial)
                    trial_residual = self.residual(new_mixed)
                    deviation = trial - self.initial
                    excess, _ = self.guard(trial, derivative=False)
                    new_loss = self.loss(trial_residual, limit, fine)[0] + 0.5 * (
                        deviation @ self.prior @ deviation + strength * (excess @ excess))
                    if new_loss < loss:
                        accepted = True
                        break
                if accepted:
                    damping = max(8e-7, damping * (.36 if fraction == 1.0 else 1.25))
                    break
                damping = min(1e4, damping * 8)
            if accepted:
                parameters = trial
            if iteration >= 11 and (not accepted or loss - new_loss < 2e-7 * (1 + loss)):
                break

        # The penalty makes violations small. Restore strict feasibility with
        # a minimum-change correction in the fitted displacement coordinates.
        for _ in range(10):
            excess, derivative = self.guard(parameters)
            if excess.size == 0 or np.max(abs(excess)) < .0025:
                break
            metric = normal.copy()
            metric.flat[::self.size+1] += .0001 * diagonal
            response = cho_solve(cho_factor(metric, check_finite=False), derivative.T, check_finite=False)
            multipliers = np.linalg.solve(derivative @ response + .0001 * np.eye(len(excess)), excess)
            parameters = self.bound(parameters - response @ multipliers)

        determinants, _ = self.determinants(parameters)
        for t in np.flatnonzero(np.any((determinants < .40) | (determinants > 1.60), axis=1)):
            start = self.n + (t - 1) * self.block
            block = parameters[start:start+3*self.m]
            original = block.copy()
            lower, upper = 0.0, 1.0
            for _ in range(28):
                middle = (lower + upper) * .5
                block[:] = original * middle
                j, _ = self.determinants(parameters)
                if np.all((j[t] >= .400001) & (j[t] <= 1.599999)):
                    lower = middle
                else:
                    upper = middle
            block[:] = original * lower
        d, s = self.unpack(parameters)
        return d.copy(), s.copy(), parameters[:self.n].copy()


def fit(case, lib):
    """Return ED-referenced displacement, width factors and element contrasts."""
    with threadpool_limits(limits=1, user_api='blas'):
        return _CineFit(case, lib).solve()
