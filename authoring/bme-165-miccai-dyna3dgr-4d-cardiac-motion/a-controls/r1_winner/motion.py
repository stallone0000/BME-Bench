"""Material-coordinate inversion of the prepared short-axis cine."""
import ctypes

import numpy as np
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.linalg.blas import ssyrk
from scipy.optimize import minimize_scalar

from native import render


_SHAPE_AXES = np.array([[1 / np.sqrt(2), 1 / np.sqrt(6)],
                        [-1 / np.sqrt(2), 1 / np.sqrt(6)],
                        [0, -2 / np.sqrt(6)]])
_QUADRATIC = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def _orthogonal_bands(blocks):
    """Orthonormalize progressively higher-order designs in separate bands."""
    count = blocks[0][1].shape[0]
    basis = np.empty((count, 0))
    bands = []
    for order, block in blocks:
        if basis.shape[1] == count:
            break
        residual = block - basis @ (basis.T @ block)
        residual -= basis @ (basis.T @ residual)
        vectors, values, _ = np.linalg.svd(residual, full_matrices=False)
        vectors = vectors[:, values > 1e-8 * max(1, np.linalg.norm(block))]
        if vectors.shape[1]:
            bands.append((order, vectors))
            basis = np.concatenate((basis, vectors), axis=1)
    if basis.shape[1] < count:
        complement, _ = np.linalg.qr(basis, mode="complete")
        bands.append((blocks[-1][0] + 1, complement[:, basis.shape[1]:]))
    return bands


class _CineFit:
    def __init__(self, case, lib):
        self.case = case
        self.lib = lib
        self.time = case["time"]
        self.spacing = np.ascontiguousarray(case["spacing"])
        self.weights = case["weights"]
        self.spatial = case["spatial"]
        self.peak = case["peak"]
        self.observed = case["cine"]
        self.valid = case["valid"]
        self.frames, *self.grid = self.observed.shape
        self.slices, self.height, self.width = self.grid
        self.pixels = self.height * self.width
        self.voxels = self.slices * self.pixels
        self.elements, self.controls = self.weights.shape
        self.nd = 3 * self.controls
        self.ns = 2 * self.controls
        self.nmotion = self.frames - 1
        self.shape_start = self.nmotion * self.nd
        self.amp_start = self.shape_start + self.nmotion * self.ns
        self.gain_start = self.amp_start + self.elements
        self.size = self.gain_start + self.frames
        self.profile = case["profile"]
        self.profile32 = self.profile.astype(np.float32)
        self.mix = case["mix"].transpose(1, 0, 2)
        self.sensitivity = case["sensitivity"]
        self.noise = max(float(case["noise"]), 1e-5)
        self.recovery = np.exp(-np.diff(self.time)[:, None] / case["t1"])
        self.ghost_shift = np.zeros((self.frames, self.slices), dtype=int)
        self.ghost_candidates = [(axis, shift) for axis in (0, 1)
                                 for shift in range(6, 15)
                                 if shift < (self.height, self.width)[axis]]
        self.ghost_indices = self._ghost_indices()
        self.prior = self._prior()
        self.modes, self.mode_groups, self.mode_variance = self._motion_modes()
        self.interval_weights = np.arange(1, 4)[None, :, None, None, None] / 4

        self.linearize = lib.linearize
        double_array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        float_array = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
        self.linearize.argtypes = ([ctypes.c_int] * 5 + [double_array] * 2
                                   + [float_array] * 3)
        self.linearize.restype = None

    def _ghost_indices(self):
        grid = np.arange(self.pixels).reshape(self.height, self.width)
        rolls = [grid.ravel()]
        for axis, shift in self.ghost_candidates:
            rolls.append(np.roll(grid, shift, axis=axis).ravel())
        return np.array(rolls)

    def _prior(self):
        nodes = self.case["nodes"]
        span = np.ptp(nodes, axis=0)
        scale = np.maximum(0.34 * span, 0.27 * np.median(self.case["radius"]))
        delta = (nodes[:, None] - nodes[None, :]) / scale
        spatial = np.exp(-0.5 * np.sum(delta ** 2, axis=-1))
        separation = self.time[:, None] - self.time[None, :]
        temporal = np.exp(-1.8 * np.sin(np.pi * separation) ** 2)
        temporal = 0.92 * temporal + 0.08 * np.eye(self.frames)
        temporal = temporal[1:, 1:] - np.outer(temporal[1:, 0], temporal[1:, 0])
        common = np.kron(temporal, spatial)
        prior = np.zeros((self.size, self.size))
        for start, stop, dim, sigma, floor in (
            (0, self.shape_start, 3, 3.5, 0.18),
            (self.shape_start, self.amp_start, 2, 0.13, 0.012),
        ):
            covariance = sigma ** 2 * common + floor ** 2 * np.eye(len(common))
            prior[start:stop, start:stop] = np.kron(
                np.linalg.inv(covariance), np.eye(dim))
        index = np.arange(self.amp_start, self.gain_start)
        prior[index, index] = 1 / 0.12 ** 2
        index = np.arange(self.gain_start, self.size)
        prior[index, index] = 1 / 0.25 ** 2
        return prior

    def _motion_modes(self):
        # Low-order position fields cover translation, shortening and twist.
        # Their orthogonal complements give the fit access to local motion.
        nodes = self.case["nodes"]
        location = nodes - np.mean(nodes, axis=0)
        location /= np.maximum(np.ptp(nodes, axis=0), 1e-6) / 2
        z, x, y = location.T
        spatial = _orthogonal_bands([
            (0, np.column_stack((np.ones(self.controls), x, y))),
            (1, z[:, None]),
            (1, np.column_stack((x * x, x * y, y * y))),
            (2, np.column_stack((z * x, z * y, z * z))),
            (2, np.column_stack((x ** 3, x * x * y, x * y * y, y ** 3))),
            (3, np.column_stack((z * x * x, z * x * y, z * y * y,
                                 z * z * x, z * z * y, z ** 3))),
        ])
        phase = 2 * np.pi * self.time[1:]
        temporal = _orthogonal_bands([
            (order - 1, np.column_stack((np.sin(order * phase), 1 - np.cos(order * phase))))
            for order in range(1, 4)
        ])
        modes = np.eye(self.size)
        groups = []
        for start, dim, floor, typical, ceiling in (
            (0, 3, 0.021, 3.5, 35.0),
            (self.shape_start, 2, 0.0013, 0.13, 1.0),
        ):
            row = start
            count = dim * self.nmotion * self.controls
            for time_order, time_band in temporal:
                for space_order, space_band in spatial:
                    block = np.kron(np.kron(time_band, space_band), np.eye(dim))
                    end = row + block.shape[1]
                    modes[start:start + count, row:end] = block
                    reference = typical * 0.32 ** time_order * 0.51 ** space_order
                    groups.append((slice(row, end), floor ** 2, reference ** 2, ceiling ** 2))
                    row = end
        covariance = cho_solve(cho_factor(self.prior, check_finite=False),
                               modes, check_finite=False)
        variance = np.sum(modes * covariance, axis=0)
        for group, _, _, _ in groups:
            variance[group] = np.mean(variance[group])
        return modes, groups, variance

    def adapt_prior(self, hessian, gradient, parameters):
        """Estimate motion-band variances from the local marginal likelihood."""
        modes, variance = self.modes, self.mode_variance
        curvature = (modes.T @ hessian @ modes) / self.noise ** 2
        right = modes.T @ (hessian @ parameters - gradient) / self.noise ** 2
        identity = np.eye(self.size)
        for _ in range(4):
            posterior = curvature.copy()
            posterior.flat[::self.size + 1] += 1 / variance
            try:
                covariance = cho_solve(cho_factor(posterior, check_finite=False),
                                       identity, check_finite=False)
            except LinAlgError:
                break
            mean = covariance @ right
            updated = variance.copy()
            for group, floor, reference, ceiling in self.mode_groups:
                marginal = covariance[group, group]
                precision = np.linalg.solve(marginal, np.eye(len(marginal)))
                q = variance[group.start]
                information = precision - np.eye(len(marginal)) / q
                values, axes = np.linalg.eigh(information)
                values = np.maximum(values, 0)
                signal = (axes.T @ (precision @ mean[group])) ** 2

                def evidence(log_q):
                    candidate = np.exp(log_q)
                    denominator = 1 + candidate * values
                    return (np.sum(np.log(denominator) - candidate * signal / denominator)
                            + 2 * np.log1p(candidate / reference))

                bounds = np.linspace(np.log(floor), np.log(ceiling), 15)
                best = int(np.argmin([evidence(point) for point in bounds]))
                low, high = bounds[max(0, best - 1)], bounds[min(len(bounds) - 1, best + 1)]
                result = minimize_scalar(evidence, bounds=(low, high), method="bounded",
                                         options={"xatol": 0.025})
                updated[group] = np.sqrt(q * np.exp(result.x))
            variance[:] = updated
        self.prior = (modes / variance) @ modes.T

    def unpack(self, parameters):
        d = np.zeros((self.frames, self.controls, 3))
        log_shape = np.zeros((self.frames, self.controls, 3))
        d[1:] = parameters[:self.shape_start].reshape(self.nmotion, self.controls, 3)
        shape_coords = parameters[self.shape_start:self.amp_start]
        log_shape[1:] = shape_coords.reshape(self.nmotion, self.controls, 2) @ _SHAPE_AXES.T
        amplitude = self.peak * np.exp(parameters[self.amp_start:self.gain_start])
        return d, log_shape, amplitude

    def project(self, parameters):
        np.clip(parameters[:self.shape_start], -14, 14, out=parameters[:self.shape_start])
        shape = parameters[self.shape_start:self.amp_start].reshape(-1, 2)
        components = shape @ _SHAPE_AXES.T
        ratio = np.maximum(components.max(axis=1) / np.log(1.60 - 1e-14),
                           components.min(axis=1) / np.log(0.55 + 1e-14))
        shape /= np.maximum(1, ratio)[:, None]
        np.clip(parameters[self.amp_start:self.gain_start],
                np.log(0.04 / self.peak), np.log(1 / self.peak),
                out=parameters[self.amp_start:self.gain_start])
        np.clip(parameters[self.gain_start:], -0.20, 0.20,
                out=parameters[self.gain_start:])
        return parameters

    def geometry(self, parameters):
        d, log_shape, a = self.unpack(parameters)
        c = self.case["center"] + self.weights @ d
        g = np.eye(3) + np.einsum("kmi,nmj->knij", d, self.spatial)
        j = np.linalg.det(g)
        return c, g, j, log_shape, a

    def intermediate_geometry(self, g):
        fractions = self.interval_weights
        return g[:-1, None] * (1 - fractions) + g[1:, None] * fractions

    def determinants(self, g, j):
        return np.concatenate((j.ravel(),
                               np.linalg.det(self.intermediate_geometry(g)).ravel()))

    def preparation(self, centers, derivatives):
        tag = self.case["tag"]
        phase = np.einsum("ki,kni->kn", tag[:, :3], centers[:-1]) + tag[:, 3, None]
        retain = 1 - tag[:, 4, None] * (1 + np.cos(phase))
        fraction = np.ones((self.frames, self.elements))
        history = [None] * self.frames
        for k in range(self.nmotion):
            decay = self.recovery[k]
            fraction[k + 1] = 1 - (1 - retain[k] * fraction[k]) * decay
            if derivatives and k > 0:
                # Differentiate the longitudinal state, then convert to a
                # fractional signal change when multiplying by element images.
                slope = decay * fraction[k] * tag[k, 4] * np.sin(phase[k])
                phase_chain = (self.weights[:, :, None] * tag[k, :3]).reshape(
                    self.elements, self.nd)
                history[k + 1] = np.empty((self.elements, k * self.nd))
                if k > 1:
                    history[k + 1][:, :-self.nd] = (
                        (decay * retain[k])[:, None] * history[k])
                history[k + 1][:, -self.nd:] = slope[:, None] * phase_chain
        if derivatives:
            for k in range(2, self.frames):
                history[k] = (history[k] / fraction[k, :, None]).astype(np.float32)
        return fraction, history

    def _chain(self, inverse_g, inverse_l, precision):
        width = self.nd + self.ns
        chain = np.zeros((self.elements, 10, width), dtype=np.float32)
        spatial = self.spatial @ inverse_g
        chain[:, 0, :self.nd] = -spatial.reshape(self.elements, self.nd)
        chain[:, 1:4, :self.nd] = (
            self.weights[:, None, :, None] * precision[:, :, None, :]
        ).reshape(self.elements, 3, self.nd)
        for q, (i, j) in enumerate(_QUADRATIC, start=4):
            displacement = spatial[:, :, j, None] * precision[:, i, None, :]
            local_shape = inverse_l[:, :, i] * inverse_l[:, :, j]
            if i != j:
                displacement += spatial[:, :, i, None] * precision[:, j, None, :]
                local_shape *= 2
            chain[:, q, :self.nd] = displacement.reshape(self.elements, self.nd)
            chain[:, q, self.nd:] = (
                self.weights[:, :, None] * (local_shape @ _SHAPE_AXES)[:, None, :]
            ).reshape(self.elements, self.ns)
        return chain

    def evaluate(self, parameters, geometry=None, derivatives=False):
        c, g, j, log_shape, a = self.geometry(parameters) if geometry is None else geometry
        widths = self.case["width"] * np.exp(self.weights @ log_shape)
        l = (g @ self.case["basis"]) * widths[:, :, None, :]
        inverse_l = np.linalg.inv(l)
        precision = inverse_l.swapaxes(-1, -2) @ inverse_l
        support = 3.75 * np.sqrt(np.sum(l ** 2, axis=-1))
        fraction, history = self.preparation(c, derivatives)
        records = np.ascontiguousarray(np.concatenate(
            (c, (fraction * a / j)[..., None],
             precision.reshape(self.frames, self.elements, 9), support), axis=-1))
        latent = np.empty((self.frames, self.slices, self.pixels))
        derivatives_by_time = []
        for k, record in enumerate(records):
            latent[k] = render(self.lib, self.grid, self.spacing, record).reshape(
                self.slices, self.pixels)
            if not derivatives:
                continue
            chain = self._chain(np.linalg.inv(g[k]), inverse_l[k], precision[k]) if k else (
                np.empty(0, dtype=np.float32))
            count = self.nd + self.ns if k else 0
            element = np.zeros((self.voxels, self.elements), dtype=np.float32)
            local = np.zeros((self.voxels, count), dtype=np.float32)
            self.linearize(self.elements, *self.grid, count, self.spacing, record,
                           chain, element, local)
            element = (self.profile32[k] @ element.reshape(self.slices, -1)).reshape(
                self.voxels, self.elements)
            if count:
                local = (self.profile32[k] @ local.reshape(self.slices, -1)).reshape(
                    self.voxels, count)
            memory = element @ history[k] if k > 1 else None
            derivatives_by_time.append((element, local, memory))
        slice_mixed = self.profile @ latent
        gain = np.exp(parameters[self.gain_start:, None] * self.sensitivity)
        signal = gain[:, :, None] * np.einsum("tzk,kzp->tzp", self.mix, slice_mixed)
        return signal, gain, derivatives_by_time

    def find_ghosts(self, signal, tau, early):
        if not self.ghost_candidates:
            return
        data = self.observed.reshape(signal.shape)
        valid = self.valid.reshape(signal.shape)
        for t, z in np.ndindex(signal.shape[:2]):
            base = signal[t, z]
            residual = data[t, z] - base
            if not np.any(valid[t, z]):
                self.ghost_shift[t, z] = 0
                continue
            templates = base[self.ghost_indices[1:]]
            if early:
                use = valid[t, z] & (np.abs(residual) < max(0.24, 5 * tau))
                use_weight = use / (1 + (base / max(0.08, np.max(base) * 0.13)) ** 2)
                robust = np.clip(residual, -max(0.16, 4 * tau), max(0.16, 4 * tau))
                dot = templates @ (use_weight * robust)
                norm = (templates ** 2) @ use_weight
                estimate = dot / np.maximum(norm, 1e-16)
                scale = np.clip(estimate, 0.15, 0.25)
                improvement = scale * (2 * dot - scale * norm)
            else:
                limit = max(0.28, 4 * tau)
                scale = np.full(len(templates), 0.20)
                for _ in range(3):
                    magnitude = np.abs(residual - scale[:, None] * templates)
                    weight = valid[t, z] * (magnitude < limit) / np.maximum(tau, magnitude)
                    weighted = weight * templates
                    norm = np.sum(weighted * templates, axis=1)
                    estimate = np.sum(weighted * residual, axis=1) / np.maximum(norm, 1e-16)
                    scale = np.clip(estimate, 0.15, 0.25)
                original = np.minimum(np.abs(residual), limit)
                corrected = np.minimum(np.abs(residual - scale[:, None] * templates), limit)
                original = original ** 2 - np.maximum(original - tau, 0) ** 2
                corrected = corrected ** 2 - np.maximum(corrected - tau, 0) ** 2
                improvement = (original - corrected) @ valid[t, z]
            improvement[estimate < (0.105 if early else 0.085)] = -np.inf
            best = int(np.argmax(improvement))
            snr = (8 if early else 5) * self.noise
            self.ghost_shift[t, z] = best + 1 if improvement[best] > snr ** 2 else 0

    def residual(self, signal, tau):
        """Profile each detected ghost scale with a robust one-variable fit."""
        raw = signal - self.observed.reshape(signal.shape)
        valid = self.valid.reshape(signal.shape)
        rolled = np.zeros_like(signal)
        scale = np.zeros(signal.shape[:2])
        limit = max(0.28, 4 * tau)
        for t, z in zip(*np.nonzero(self.ghost_shift)):
            template = signal[t, z, self.ghost_indices[self.ghost_shift[t, z]]]
            rolled[t, z] = template
            r = raw[t, z]
            coefficient = 0.20
            for _ in range(3):
                magnitude = np.abs(r + coefficient * template)
                weight = valid[t, z] * (magnitude < limit) / np.maximum(tau, magnitude)
                wt = weight * template
                coefficient = np.clip(-(wt @ r) / max(wt @ template, 1e-20), 0.15, 0.25)
            scale[t, z] = coefficient
        predicted = signal + scale[:, :, None] * rolled
        residual = predicted - self.observed.reshape(signal.shape)
        magnitude = np.abs(residual)
        weight = valid * (magnitude < limit) * tau / np.maximum(tau, magnitude)
        bounded = np.minimum(magnitude, limit)
        loss = np.sum(valid * np.where(bounded < tau, 0.5 * bounded ** 2,
                                       tau * (bounded - 0.5 * tau)))
        return loss, residual, weight, predicted, rolled, scale

    def normal(self, state, gain, latent):
        _, residual, weight, predicted, rolled, scale = state
        hessian = np.zeros((self.size, self.size), dtype=np.float64)
        gradient = np.zeros(self.size)
        for t in range(self.frames):
            source = predicted[t].ravel()
            active = np.flatnonzero((weight[t].ravel() > 0) &
                                    (source > max(0.00011, 0.0008 * source.max())))
            if not len(active):
                continue
            z, pixel = np.divmod(active, self.pixels)
            ghost = self.ghost_shift[t, z]
            echo_scale = scale[t, z].astype(np.float32)
            echo = ghost != 0
            echo_from = z[echo] * self.pixels + self.ghost_indices[ghost[echo], pixel[echo]]
            echo_scale = echo_scale[echo, None]
            jac = np.zeros((len(active), self.size), dtype=np.float32)
            for k, (element, local, memory) in enumerate(latent):
                coefficient = (gain[t, z] * self.mix[t, z, k]).astype(np.float32)
                if not np.any(coefficient):
                    continue

                def acquire(block):
                    result = block[active]
                    if len(echo_from):
                        result[echo] += echo_scale * block[echo_from]
                    result *= coefficient[:, None]
                    return result

                jac[:, self.amp_start:self.gain_start] += acquire(element)
                if k:
                    dstart = (k - 1) * self.nd
                    sstart = self.shape_start + (k - 1) * self.ns
                    geometry = acquire(local)
                    jac[:, dstart:dstart + self.nd] = geometry[:, :self.nd]
                    jac[:, sstart:sstart + self.ns] = geometry[:, self.nd:]
                    if memory is not None:
                        jac[:, :dstart] += acquire(memory)
            jac[:, self.gain_start + t] = source[active] * self.sensitivity[z]
            root_weight = np.sqrt(weight[t].ravel()[active]).astype(np.float32)
            jac *= root_weight[:, None]
            right = root_weight * residual[t].ravel()[active].astype(np.float32)
            if len(echo_from):
                rolls = root_weight * rolled[t].ravel()[active]
                edges = np.searchsorted(z, np.arange(self.slices + 1))
                for plane in np.flatnonzero(self.ghost_shift[t]):
                    if not 0.15001 < scale[t, plane] < 0.24999:
                        continue
                    rows = slice(edges[plane], edges[plane + 1])
                    template = rolls[rows]
                    norm = template @ template
                    if norm > 1e-12:
                        jac[rows] -= template[:, None] * ((template @ jac[rows]) / norm)
                        right[rows] -= template * ((template @ right[rows]) / norm)
            hessian += ssyrk(1, jac.T, lower=1)
            gradient += jac.T @ right
        hessian += np.tril(hessian, -1).T
        return hessian, gradient

    def constraint(self, geometry, linearize=False):
        _, g, j, _, _ = geometry
        intermediate = self.intermediate_geometry(g).reshape(-1, self.elements, 3, 3)
        determinant = np.concatenate((j, np.linalg.det(intermediate)))
        error = determinant - np.clip(determinant, 0.401, 1.599)
        loss = 0.5 * np.sum(error ** 2)
        if not linearize:
            return loss
        index, element = np.nonzero(error)
        jac = np.zeros((len(index), self.size))
        if len(index):
            samples = np.concatenate((g, intermediate))
            current = samples[index, element]
            cofactor = np.stack((np.cross(current[:, 1], current[:, 2]),
                                 np.cross(current[:, 2], current[:, 0]),
                                 np.cross(current[:, 0], current[:, 1])), axis=1)
            local = np.einsum("aij,amj->ami", cofactor, self.spatial[element]).reshape(-1, self.nd)
            for n, sample in enumerate(index):
                if sample < self.frames:
                    if sample:
                        start = (sample - 1) * self.nd
                        jac[n, start:start + self.nd] = local[n]
                else:
                    frame, substep = divmod(sample - self.frames, 3)
                    part = (substep + 1) / 4
                    start = frame * self.nd
                    jac[n, start:start + self.nd] = part * local[n]
                    if frame:
                        jac[n, start - self.nd:start] = (1 - part) * local[n]
        return loss, jac, error[index, element]

    def solve(self):
        parameters = self.project(np.zeros(self.size))
        # Damping is scaled in the units of each parameter's Jacobian column.
        damping = 0.015
        penalty = 25.0
        settled = 0
        for iteration in range(17):
            if iteration < 2:
                tau = max(0.13, 7 * self.noise)
                prior_scale = 12.0
            elif iteration < 5:
                tau = max(0.072, 5 * self.noise)
                prior_scale = 3.0
            else:
                tau = max(0.036, 4.8 * self.noise)
                prior_scale = 1.0
            geometry = self.geometry(parameters)
            signal, gain, latent = self.evaluate(parameters, geometry, derivatives=True)
            if iteration in (2, 3, 5, 7, 10, 13, 15):
                before = self.ghost_shift.copy()
                self.find_ghosts(signal, tau, early=iteration < 5)
                if not np.array_equal(before, self.ghost_shift):
                    settled = 0
            state = self.residual(signal, tau)
            hessian, gradient = self.normal(state, gain, latent)
            del latent
            if iteration in (6, 9) and self.mode_groups:
                self.adapt_prior(hessian, gradient, parameters)
                settled = 0
            regularizer = (self.noise ** 2 * prior_scale) * self.prior
            prior_gradient = regularizer @ parameters
            constraint_loss, constraint_jac, errors = self.constraint(geometry, linearize=True)
            if iteration >= 9 and constraint_loss > 1e-9:
                penalty = min(1e6, penalty * 4)
            gradient += prior_gradient + penalty * (constraint_jac.T @ errors)
            hessian += regularizer + penalty * (constraint_jac.T @ constraint_jac)
            loss = state[0] + 0.5 * parameters @ prior_gradient + penalty * constraint_loss
            diagonal = np.diag(hessian).copy()
            accepted = False
            for _ in range(5):
                try:
                    matrix = hessian.copy()
                    matrix.flat[::self.size + 1] += damping * np.maximum(diagonal, 1e-5)
                    step = cho_solve(cho_factor(matrix, check_finite=False),
                                     -gradient, check_finite=False)
                except LinAlgError:
                    damping *= 8
                    continue
                for fraction in (1, 0.5, 0.25, 0.125):
                    trial = self.project(parameters + fraction * step)
                    trial_geometry = self.geometry(trial)
                    determinant = self.determinants(trial_geometry[1], trial_geometry[2])
                    if determinant.min() < 0.25 or determinant.max() > 1.85:
                        continue
                    trial_signal, _, _ = self.evaluate(trial, trial_geometry)
                    trial_loss = (self.residual(trial_signal, tau)[0]
                                  + 0.5 * trial @ (regularizer @ trial)
                                  + penalty * self.constraint(trial_geometry))
                    if trial_loss < loss:
                        change = trial - parameters
                        parameters = trial
                        displacement_change = self.weights @ change[:self.shape_start].reshape(
                            self.nmotion, self.controls, 3)
                        shape_change = self.weights @ change[self.shape_start:self.amp_start].reshape(
                            self.nmotion, self.controls, 2)
                        if self.nmotion:
                            motion_size = np.sqrt(np.mean(displacement_change ** 2))
                            shape_size = np.sqrt(np.mean(shape_change ** 2))
                        else:
                            motion_size = shape_size = 0
                        rest_size = np.sqrt(np.mean(change[self.amp_start:] ** 2))
                        small_step = (motion_size < 0.0007 and shape_size < 0.0002
                                      and rest_size < 0.0005 and loss - trial_loss < 0.0001)
                        settled = settled + 1 if small_step else 0
                        damping = max(2e-7, damping * (0.27 if fraction == 1 else 0.85))
                        accepted = True
                        break
                if accepted:
                    break
                damping = max(1e-6, 6 * damping)
            if not accepted:
                settled += 1
                damping = min(damping, 0.02)
            if iteration >= 10 and settled >= 2 and constraint_loss < 1e-9:
                break

        d, log_shape, a = self.unpack(parameters)
        _, g, j, _, _ = self.geometry(parameters)
        determinant = self.determinants(g, j)
        if determinant.min() < 0.40 or determinant.max() > 1.60:
            lower, upper = 0.0, 1.0
            for _ in range(42):
                middle = (lower + upper) / 2
                candidate = np.eye(3) + middle * (g - np.eye(3))
                determinant = self.determinants(candidate, np.linalg.det(candidate))
                if determinant.min() >= 0.40000000001 and determinant.max() <= 1.59999999999:
                    lower = middle
                else:
                    upper = middle
            d *= lower
        return d, np.exp(log_shape), np.clip(a, 0.04, 1)


def fit(case, lib):
    """Return absolute material motion, isochoric shape, and equilibrium peaks."""
    return _CineFit(case, lib).solve()
