"""Fixed-lag Gaussian smoothing with an explicit scanner signal model.

Each arrival fits up to three scanner frames. Once the oldest frame's output
is ready, its robust linearized readout becomes a Gaussian message for the
next window. This retains information about shared nuisance regressions and
the calibrated temporal processes without reopening earlier readouts.
"""

from itertools import product

import numpy as np
from numba import njit
from scipy.linalg import cholesky, cho_solve, eigh, solve_triangular
from scipy.linalg.blas import dsyrk
from scipy.sparse import csr_matrix, vstack


@njit
def readout(values, indices, locations, basis, gradient, coil, timing, coupling,
            current, previous, motion, off_resonance, receiver, pe, echo_scale,
            split, shape, derivatives):
    """Predict a masked echo and differentiate its clamped interpolant."""
    count = len(indices)
    modes = len(current)
    fields = len(off_resonance)
    coils = len(receiver)
    width = modes + 3 + fields + coils + len(previous)
    jac = np.empty((count, width if derivatives else 0))
    prediction = np.empty(count)
    psi = coupling @ motion + off_resonance
    lower = np.empty(3, np.int64)
    fraction = np.empty(3)
    inside = np.empty(3)
    image_gradient = np.empty(3)
    coefficients = np.empty(modes)
    # For dense readouts, form the two reference endpoint images once.
    dense = count * 4 >= len(values)
    current_image = np.empty(0)
    previous_image = np.empty(0)
    if dense:
        weights = np.empty(modes + 1)
        weights[0] = 1.0
        for k in range(modes):
            weights[k + 1] = current[k] * (echo_scale if k < split else 1.0)
        current_image = values @ weights
        if len(previous):
            for k in range(modes):
                weights[k + 1] = previous[k] * (echo_scale if k < split else 1.0)
            previous_image = values @ weights
    for row in range(count):
        v = indices[row]
        shift = 0.0
        jacobian = 1.0
        for r in range(fields):
            shift += pe * basis[v, r] * psi[r]
            jacobian += pe * gradient[v, r] * psi[r]
        if jacobian <= 0.0:
            prediction[row] = np.inf
            if derivatives:
                jac[row, :] = 0.0
            continue

        for axis in range(3):
            coord = locations[v, axis] + motion[axis]
            if axis == 1:
                coord += shift
            limit = shape[axis] - 1
            point = min(max(coord, 0.0), limit)
            lower[axis] = min(int(point), limit - 1)
            fraction[axis] = point - lower[axis]
            inside[axis] = 1.0 if 0 <= coord <= limit else 0.0

        lead = timing[v] if len(previous) else 0.0
        if not dense:
            for k in range(modes):
                coefficients[k] = current[k] * (1.0 - lead)
                if len(previous):
                    coefficients[k] += previous[k] * lead
                if k < split:
                    coefficients[k] *= echo_scale
        result = -values[v, 0] + 100.0 * np.log(jacobian)
        for j in range(coils):
            result += coil[v, j] * receiver[j]
        if derivatives:
            jac[row, :] = 0.0
            image_gradient[:] = 0.0
        for a in range(2):
            wx = fraction[0] if a else 1.0 - fraction[0]
            for b in range(2):
                wy = fraction[1] if b else 1.0 - fraction[1]
                for c in range(2):
                    wz = fraction[2] if c else 1.0 - fraction[2]
                    q = ((lower[0] + a) * shape[1] + lower[1] + b) * shape[2] + lower[2] + c
                    weight = wx * wy * wz
                    if dense:
                        voxel = current_image[q]
                        if len(previous):
                            voxel = (1.0 - lead) * voxel + lead * previous_image[q]
                    else:
                        voxel = values[q, 0]
                        for k in range(modes):
                            voxel += values[q, 1 + k] * coefficients[k]
                    result += weight * voxel
                    if derivatives:
                        for k in range(modes):
                            jac[row, k] += weight * values[q, 1 + k]
                        image_gradient[0] += (2 * a - 1) * wy * wz * voxel
                        image_gradient[1] += (2 * b - 1) * wx * wz * voxel
                        image_gradient[2] += (2 * c - 1) * wx * wy * voxel
        prediction[row] = result
        if derivatives:
            for k in range(modes):
                echo_map = jac[row, k] * (echo_scale if k < split else 1.0)
                jac[row, k] = echo_map * (1.0 - lead)
                if len(previous):
                    jac[row, width - modes + k] = echo_map * lead
            for axis in range(3):
                jac[row, modes + axis] = image_gradient[axis] * inside[axis]
            for r in range(fields):
                effect = pe * (basis[v, r] * image_gradient[1] * inside[1]
                               + 100.0 * gradient[v, r] / jacobian)
                jac[row, modes + 3 + r] = effect
                for axis in range(3):
                    jac[row, modes + axis] += effect * coupling[r, axis]
            for j in range(coils):
                jac[row, modes + 3 + fields + j] = coil[v, j]
    return prediction, jac


@njit
def mirror_lower(matrix):
    for j in range(matrix.shape[0]):
        for i in range(j):
            matrix[i, j] = matrix[j, i]


def temporal_covariance(distance, amplitude, timescale):
    covariance = np.exp(-0.5 * (distance / timescale) ** 2)
    covariance.flat[::len(distance) + 1] += 0.0001
    return amplitude ** 2 * covariance


class Prior:
    """Carry the Gaussian message from readouts that have left the lag window."""

    def __init__(self, model):
        self.model = model
        self.start = 0
        self.design_size = model.k * model.q
        self.receiver_size = 3 * model.j * model.p
        static = self.design_size + self.receiver_size + 3 * model.u
        # The horizon is fixed independently of the input clip's length.
        horizon = 48
        size = static + horizon * model.dynamic
        self.mean = np.zeros(size)
        self.cov = np.eye(size, order="F")
        lag = np.subtract.outer(np.arange(horizon), np.arange(horizon))
        distance = lag * model.packet["tr"]
        # Motion has no supplied covariance. The short-scale term allows
        # changes that a smooth trajectory alone would shrink too strongly.
        motion = (0.90 ** 2 * np.exp(-0.5 * (distance / 5.0) ** 2)
                  + 0.38 ** 2 * np.exp(-np.abs(distance) / 2.2))
        motion.flat[::horizon + 1] += 0.13 ** 2
        for i in range(model.dynamic):
            indices = i + model.dynamic * np.arange(horizon)
            if i < model.k:
                kernel = temporal_covariance(distance, model.packet["amp"][i],
                                             model.packet["tau"][i])
            elif i < model.k + 3:
                kernel = motion
            else:
                r = i - model.k - 3
                kernel = temporal_covariance(distance, model.packet["b0_amp"][r],
                                             model.packet["b0_tau"][r])
            self.cov[np.ix_(indices, indices)] = kernel

    def select(self, frame, coefficients_only=False):
        model = self.model
        rows, columns, values = [], [], []
        dynamic_start = (frame - self.start) * model.dynamic
        design_start = len(self.mean) - self.design_size - self.receiver_size - 3 * model.u
        receiver_start = design_start + self.design_size
        for k in range(model.k):
            rows.extend([k] * model.q)
            first = design_start + k * model.q
            columns.extend(range(first, first + model.q))
            values.extend(model.packet["design"][k, frame])
        dynamic_width = model.k if coefficients_only else model.dynamic
        rows.extend(range(dynamic_width))
        columns.extend(range(dynamic_start, dynamic_start + dynamic_width))
        values.extend([1.0] * dynamic_width)
        if not coefficients_only:
            for j in range(3 * model.j):
                rows.extend([model.dynamic + j] * model.p)
                first = receiver_start + j * model.p
                columns.extend(range(first, first + model.p))
                values.extend(model.packet["drift"][:, frame])
            for axis in range(3):
                rows.extend([model.width - 3 + axis] * model.u)
                first = len(self.mean) - (3 - axis) * model.u
                columns.extend(range(first, first + model.u))
                values.extend(model.packet["nav_drift"][:, frame])
        width = model.k if coefficients_only else model.width
        return csr_matrix((values, (rows, columns)), shape=(width, len(self.mean)))

    def project(self, selector):
        cross = selector @ self.cov
        covariance = selector @ cross.T
        return selector @ self.mean, (covariance + covariance.T) * 0.5, cross

    def assimilate(self, mean, covariance, cross, current, hessian, score, frame):
        # Convert the local, possibly rank-deficient normal equations to a
        # whitened observation, then condition the remaining latent variables.
        eigenvalues, eigenvectors = eigh(hessian, check_finite=False)
        keep = eigenvalues > max(1e-12, eigenvalues[-1] * 1e-13)
        if keep.any():
            root = np.sqrt(eigenvalues[keep])
            vectors = eigenvectors[:, keep].T
            measurement = root[:, None] * vectors
            innovation = vectors @ score / root + measurement @ (current - mean)
            innovation_cov = measurement @ covariance @ measurement.T
            innovation_cov.flat[::len(root) + 1] += 1.0
            factor = cholesky(innovation_cov, lower=True, check_finite=False)
            update = solve_triangular(factor, measurement @ cross, lower=True,
                                      check_finite=False)
            self.mean += update.T @ solve_triangular(factor, innovation, lower=True,
                                                     check_finite=False)
            self.cov = dsyrk(-1.0, update, beta=1.0, c=self.cov,
                             trans=1, lower=1, overwrite_c=1)
            # dsyrk only updates one triangle.
            mirror_lower(self.cov)
        if frame > self.start:
            drop = (frame - self.start) * self.model.dynamic
            self.mean = self.mean[drop:].copy()
            self.cov = self.cov[drop:, drop:].copy(order="F")
            self.start = frame


class Scanner:
    def __init__(self, packet):
        self.packet = packet
        self.shape = packet["anat"].shape
        self.k, _, self.q = packet["design"].shape
        self.r = len(packet["b0_amp"])
        self.j = len(packet["coil"])
        self.p, self.u = len(packet["drift"]), len(packet["nav_drift"])
        self.dynamic = self.k + 3 + self.r
        self.width = self.dynamic + 3 * self.j + 3
        self.columns = []
        for e in range(3):
            j = self.dynamic + e * self.j
            current = np.r_[0:self.dynamic, j:j + self.j]
            self.columns.append((current, np.r_[current, self.width:self.width + self.k]))
        self.split = int(packet["split"])
        self.locations = np.indices(self.shape).reshape(3, -1).T.copy(order="C")
        self.timing = packet["timing"][self.locations[:, 2]]
        self.basis = np.ascontiguousarray(packet["b0_basis"].reshape(self.r, -1).T)
        derivative = np.gradient(packet["b0_basis"], axis=2)
        self.gradient = np.ascontiguousarray(derivative.reshape(self.r, -1).T)
        self.coil = np.ascontiguousarray(packet["coil"].reshape(self.j, -1).T)
        self.coupling = np.ascontiguousarray(packet["b0_motion"])
        maps = packet["maps"].reshape(self.k, -1)
        self.values = np.ascontiguousarray(np.column_stack((packet["anat"].ravel(), maps.T)))
        self.echo_scale = packet["te"] / 30.0
        self.pe = packet["pe_scale"]
        self.sd = packet["sd"]

    def observe(self, y, frame):
        echoes = []
        for echo in y:
            flat = echo[..., frame].ravel()
            indices = np.flatnonzero(np.isfinite(flat))
            echoes.append((indices, flat[indices]))
        nav = self.packet["delta"][frame]
        # An exact repeated packet is a held reading.
        held = frame > 0 and np.array_equal(nav, self.packet["delta"][frame - 1])
        return echoes, None if held else nav

    def predictions(self, data, x, previous, derivatives):
        for e, (indices, observed) in enumerate(data):
            if len(indices) == 0:
                continue
            j = self.dynamic + e * self.j
            sample, jac = readout(
                self.values, indices, self.locations, self.basis, self.gradient,
                self.coil, self.timing, self.coupling, x[:self.k], previous,
                x[self.k:self.k + 3], x[self.k + 3:self.dynamic], x[j:j + self.j],
                self.pe[e], self.echo_scale[e], self.split, self.shape, derivatives)
            yield e, observed - sample, jac

    def initialize_geometry(self, x):
        motion = x[self.k:self.k + 3]
        off = x[self.k + 3:self.dynamic]
        motion[:] = np.clip(motion, -2.0, 2.0)
        induced = self.coupling @ motion
        shift = self.gradient @ (induced + off)
        fold = min(shift.min() * self.pe.max(), shift.max() * self.pe.min())
        if fold <= -1.0:
            off[:] = (induced + off) * (-0.95 / fold) - induced

    def valid_geometry(self, x):
        motion = x[self.k:self.k + 3]
        if np.max(np.abs(motion)) > 2.00000001:
            return False
        shift = self.gradient @ (self.coupling @ motion + x[self.k + 3:self.dynamic])
        return min(shift.min() * self.pe.max(), shift.max() * self.pe.min()) > -1.0

    def factors(self, data, x, previous, registering, derivatives=True, scales=None):
        echoes, nav = data
        predictions = list(self.predictions(echoes, x, previous, derivatives))
        if any(not np.isfinite(residual).all() for _, residual, _ in predictions):
            return np.inf, None, None, scales
        if scales is None:
            typical = np.ones(3)
            counts = np.zeros(3, dtype=int)
            for e, residual, _ in predictions:
                counts[e] = len(residual)
                typical[e] = (np.quantile(np.abs(residual), 0.62, overwrite_input=True)
                              / (0.878 * self.sd[e]))
            if predictions:
                best = min(max(1.0, typical[e]) for e, _, _ in predictions)
            else:
                best = 1.0
            # Use a wider loss while registering an incoming frame. When
            # echoes disagree, retain the ones consistent with nominal noise.
            inflation = np.maximum(1.0, typical * (0.60 if registering else 0.43))
            cutoff = max(1.45, min(3.0, 1.55 * best))
            reliability = np.minimum(1.0, (cutoff / np.maximum(typical, 1.0)) ** 2)
            if not registering:
                for e in np.flatnonzero((counts >= 80) & (typical > 1.45)):
                    consistent = (counts >= 24) & (typical < 1.25)
                    if consistent.any():
                        # A dense transient can otherwise outweigh a sparse
                        # clean echo despite a large per-voxel residual.
                        excess = typical[e] / max(best, 1.0) - 1.3
                        reliability[e] /= 1.0 + (excess / 0.36) ** 4
            scales = self.sd * inflation, reliability
        sigma, reliability = scales
        size = self.width + len(previous)
        score = np.zeros(size) if derivatives else None
        hessian = np.zeros((size, size)) if derivatives else None
        cost = 0.0
        for e, residual, jac in predictions:
            z = residual / sigma[e]
            if registering:
                squared = (z / 2.8) ** 2
                cost += 0.5 * reliability[e] * (2.8 ** 2) * np.log1p(squared).sum()
                relative_precision = 1.0 / (1.0 + squared)
            else:
                # A narrow Gaussian retains nominal readouts, while the
                # broad component limits the influence of isolated spikes.
                nominal = np.exp(-0.5 * z * z)
                artifact = 0.003 * np.exp(-0.005 * z * z)
                likelihood = nominal + artifact + 1e-300
                cost -= reliability[e] * np.log(likelihood).sum()
                relative_precision = (nominal + 0.01 * artifact) / likelihood
            if derivatives:
                weight = reliability[e] * relative_precision / sigma[e] ** 2
                cols = self.columns[e][bool(len(previous))]
                weighted = jac.T * weight
                hessian[np.ix_(cols, cols)] += weighted @ jac
                score[cols] += weighted @ residual
        if nav is not None:
            residual = nav - x[-3:] - x[self.k:self.k + 3]
            scale = self.packet["nav_sd"]
            if registering:
                z = residual / (3.6 * scale)
                cost += 0.5 * 3.6 ** 2 * np.log1p(z * z).sum()
                weight = 1.0 / (scale ** 2 * (1.0 + z * z))
            else:
                broad = np.maximum(0.9, 6.0 * scale)
                nominal = np.exp(-0.5 * (residual / scale) ** 2)
                glitch = 0.045 * scale / broad * np.exp(-0.5 * (residual / broad) ** 2)
                likelihood = nominal + glitch + 1e-300
                cost -= np.log(likelihood).sum()
                weight = (nominal / scale ** 2 + glitch / broad ** 2) / likelihood
            if derivatives:
                motion = self.k + np.arange(3)
                bias = self.width - 3 + np.arange(3)
                hessian[motion, motion] += weight
                hessian[bias, bias] += weight
                hessian[bias, motion] += weight
                hessian[motion, bias] += weight
                score[motion] += weight * residual
                score[bias] += weight * residual
        return cost, hessian, score, scales

    def start_frame(self, data, x, previous):
        echoes, nav = data
        self.initialize_geometry(x)
        count = sum(len(indices) for indices, _ in echoes)
        if count == 0:
            return
        motion = slice(self.k, self.k + 3)
        initial = x[motion].copy()
        subset = []
        for indices, values in echoes:
            stride = max(1, (len(indices) + 191) // 192)
            subset.append((indices[::stride], values[::stride]))

        def mismatch(state):
            ratios = []
            for e, residual, _ in self.predictions(subset, state, previous, False):
                if not np.isfinite(residual).all():
                    return np.inf
                ratios.append(np.mean(np.log1p((residual / (3.0 * self.sd[e])) ** 2)))
            ratios.sort()
            return np.mean(ratios[:2]) + 0.018 * np.sum((state[motion] - initial) ** 2)

        best = mismatch(x)
        reference = x.copy()
        candidate = x.copy()

        def try_motion(displacement):
            nonlocal best
            candidate[:] = reference
            candidate[motion] = displacement
            self.initialize_geometry(candidate)
            cost = mismatch(candidate)
            if cost < best:
                best = cost
                x[:] = candidate

        if nav is not None:
            indicated = np.clip(nav - x[-3:], -2.0, 2.0)
            if np.max(np.abs(indicated - initial)) >= 0.08:
                try_motion(indicated)
                try_motion(0.5 * (indicated + initial))
        if count >= 48 and best > 0.34:
            # Alternate basins matter most after a jerk or a held navigator.
            for axis in np.eye(3):
                center = x[motion].copy()
                try_motion(center + 0.60 * axis)
                try_motion(center - 0.60 * axis)
        if count >= 96 and best > 0.90:
            for displacement in product((-1.55, 0.0, 1.55), repeat=3):
                try_motion(displacement)


def fit_window(scanner, data, positions, mean, covariance, old):
    """Iteratively relinearize the readouts that can still affect this output."""
    size = len(mean)
    regularized = covariance.copy()
    regularized.flat[::size + 1] += 1e-10 * np.maximum(covariance.diagonal(), 0.01)
    lower = cholesky(regularized, lower=True, check_finite=False)
    point = mean.copy()
    if len(old):
        white_old = solve_triangular(lower[:len(old), :len(old)], old - mean[:len(old)],
                                     lower=True, check_finite=False)
        point += lower[:, :len(old)] @ white_old
    for frame, (indices, previous) in enumerate(positions):
        start = indices[0]
        state = point[start:start + scanner.width]
        if frame == len(positions) - 1:
            scanner.start_frame(data[frame], state, point[previous])
        else:
            scanner.initialize_geometry(state)
    white = solve_triangular(lower, point - mean, lower=True, check_finite=False)
    eye = np.eye(size)
    motion_rows = np.concatenate([indices[0] + scanner.k + np.arange(3)
                                  for indices, _ in positions])

    def evaluate(point, registering, derivatives=True, echo_scales=None):
        cost = 0.0
        hessian = np.zeros((size, size)) if derivatives else None
        score = np.zeros(size) if derivatives else None
        scales = []
        for t, (indices, previous) in enumerate(positions):
            x = point[indices[:scanner.width]]
            if not derivatives and not scanner.valid_geometry(x):
                return np.inf, None, None, None
            value, normal, gradient, scale = scanner.factors(
                data[t], x, point[previous], registering and t == len(positions) - 1,
                derivatives,
                None if echo_scales is None else echo_scales[t])
            cost += value
            scales.append(scale)
            if derivatives:
                hessian[np.ix_(indices, indices)] += normal
                score[indices] += gradient
        return cost, hessian, score, scales

    for iteration in range(8):
        registering = iteration < 2
        cost, hessian, score, scales = evaluate(point, registering)
        posterior_cost = cost + 0.5 * (white @ white)
        gradient = lower.T @ score - white
        precision = eye + lower.T @ hessian @ lower
        factor = cholesky(precision, lower=True, check_finite=False)
        step = cho_solve((factor, True), gradient, check_finite=False)
        displacement = lower @ step
        endpoint = point[motion_rows] + displacement[motion_rows]
        at_bound = np.abs(endpoint) > 2.0
        if at_bound.any():
            constraint = lower[motion_rows[at_bound]]
            excess = endpoint[at_bound] - np.clip(endpoint[at_bound], -2.0, 2.0)
            response = cho_solve((factor, True), constraint.T, check_finite=False)
            step -= response @ np.linalg.solve(constraint @ response, excess)
            displacement = lower @ step
        accepted = False
        for fraction in (1.0, 0.5, 0.25, 0.1, 0.025):
            candidate = point + fraction * displacement
            candidate[motion_rows] = np.clip(candidate[motion_rows], -2.0, 2.0)
            candidate_white = solve_triangular(lower, candidate - mean, lower=True,
                                               check_finite=False)
            trial, _, _, _ = evaluate(candidate, registering, False, scales)
            trial += 0.5 * (candidate_white @ candidate_white)
            if trial <= posterior_cost:
                point = candidate
                white = candidate_white
                accepted = True
                break
        if iteration >= 2 and (not accepted or posterior_cost - trial < 0.025):
            break
    indices, previous = positions[0]
    _, hessian, score, _ = scanner.factors(
        data[0], point[indices[:scanner.width]], point[previous], False)
    return point, hessian, score


def reconstruct_fields(y, packet):
    scanner = Scanner(packet)
    prior = Prior(scanner)
    frames = y.shape[-1]
    coefficients = np.empty((scanner.k, frames))
    observations = []
    last = np.empty(0)
    for arrival in range(frames):
        observations.append(scanner.observe(y, arrival))
        oldest = max(0, arrival - 2)
        prefix = scanner.k if oldest else 0
        selectors = [prior.select(oldest - 1, True)] if oldest else []
        positions = []
        for frame in range(oldest, arrival + 1):
            offset = prefix + (frame - oldest) * scanner.width
            current = np.arange(offset, offset + scanner.width)
            if frame == 0:
                previous = np.empty(0, dtype=int)
            elif frame == oldest:
                previous = np.arange(scanner.k)
            else:
                previous = np.arange(offset - scanner.width, offset - scanner.width + scanner.k)
            positions.append((np.r_[current, previous], previous))
            selectors.append(prior.select(frame))
        selector = vstack(selectors, format="csr")
        mean, covariance, cross = prior.project(selector)
        point, hessian, score = fit_window(scanner, observations, positions, mean,
                                           covariance, last)
        if arrival >= 2:
            indices = positions[0][0]
            coefficients[:, oldest] = point[indices[:scanner.k]]
            if arrival + 1 < frames:
                prior.assimilate(mean[indices], covariance[np.ix_(indices, indices)],
                                 cross[indices], point[indices], hessian, score, oldest)
                observations.pop(0)
                last = np.r_[point[indices[:scanner.k]], point[prefix + scanner.width:]]
        else:
            last = point
        if arrival + 1 == frames:
            for frame, (indices, _) in enumerate(positions[1:], oldest + 1):
                coefficients[:, frame] = point[indices[:scanner.k]]
    split = scanner.split
    # Framewise dot products keep the arithmetic identical under truncation.
    fields = np.empty((2, *scanner.shape, frames))
    bold_maps = scanner.values[:, 1:1 + split]
    other_maps = scanner.values[:, 1 + split:]
    for frame in range(frames):
        fields[0, ..., frame] = (bold_maps @ coefficients[:split, frame]).reshape(scanner.shape)
        fields[1, ..., frame] = (other_maps @ coefficients[split:, frame]).reshape(scanner.shape)
    return fields
