"""Joint inversion of the paired optical measurements in detector counts."""

import numpy as np
from numba import njit
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import median_filter
from threadpoolctl import threadpool_limits


def monitor_fit(optics):
    modes = optics["modes"]
    frame = np.linalg.svd(modes, full_matrices=False)[0]
    readings = np.log(optics["witness"])
    noise = max(float(optics["ref"]), 1e-6)
    initial = np.median(readings, axis=0) @ frame
    fitted = initial.copy()
    for _ in range(7):
        residual = readings - (fitted @ frame.T)[None]
        # Test both broadband shifts and isolated corrupt bands. A strip
        # rejected in one column can still contribute in the next column.
        trimmed = np.clip(residual, -4 * noise, 4 * noise)
        strip = np.sum((trimmed @ frame) ** 2, axis=-1) / noise**2
        strip_weight = 1 / np.maximum(1, strip / 24)**2
        weight = strip_weight[..., None] / np.maximum(1, np.abs(residual) / (2.6 * noise))
        normal = np.einsum("xk,ki,kj->xij", weight.sum(axis=0), frame, frame)
        rhs = np.sum(weight * readings, axis=0) @ frame
        fitted = np.linalg.solve(normal, rhs[..., None])[..., 0]
    return fitted @ frame.T, frame, normal


@njit(cache=True)
def spatial_forward(source, kernel, columns):
    result = np.empty_like(source)
    for n in range(2):
        for x in range(source.shape[1]):
            for y in range(source.shape[2]):
                for k in range(source.shape[3]):
                    value = 0.
                    for j in range(5):
                        value += kernel[n, x, j, k] * source[n, columns[x, j], y, k]
                    result[n, x, y, k] = value
    return result


@njit(cache=True)
def spatial_transpose(error, kernel, columns):
    result = np.zeros_like(error)
    for n in range(2):
        for x in range(error.shape[1]):
            for j in range(5):
                dest = columns[x, j]
                for y in range(error.shape[2]):
                    for k in range(error.shape[3]):
                        result[n, dest, y, k] += kernel[n, x, j, k] * error[n, x, y, k]
    return result


@njit(cache=True)
def memory(values, retention, turn, transpose):
    result = np.empty_like(values)
    width = values.shape[1]
    state = np.zeros(values.shape[2:])
    for sweep in range(2):
        n = 1 - sweep if transpose else sweep
        if sweep == 1:
            state *= turn
        for i in range(width):
            x = width - 1 - i if n != transpose else i
            for y in range(values.shape[2]):
                for k in range(values.shape[3]):
                    r = retention[k]
                    value = values[n, x, y, k]
                    if transpose:
                        current = value + state[y, k]
                        result[n, x, y, k] = (1 - r) * current
                        state[y, k] = r * current
                    else:
                        current = (1 - r) * value + r * state[y, k]
                        result[n, x, y, k] = current
                        state[y, k] = current
    return result


@njit(cache=True)
def warp_transpose(error, low, high, fraction):
    result = np.zeros_like(error)
    for x in range(error.shape[0]):
        for y in range(error.shape[1]):
            for k in range(error.shape[2]):
                result[x, low[x, y], k] += (1 - fraction[x, y]) * error[x, y, k]
                result[x, high[x, y], k] += fraction[x, y] * error[x, y, k]
    return result


def second(value, axis):
    v = np.swapaxes(value, axis, 0)
    return np.swapaxes((v[:-2] - v[1:-1]) + (v[2:] - v[1:-1]), 0, axis)


def add_second_transpose(dest, value, axis):
    dest = np.swapaxes(dest, axis, 0)
    value = np.swapaxes(value, axis, 0)
    dest[:-2] += value
    dest[1:-1] -= 2 * value
    dest[2:] += value


def huber(value, limit):
    magnitude = np.abs(value)
    return np.sum(np.where(magnitude < limit, .5 * value**2, limit * (magnitude - .5 * limit)))


class PairedFit:
    """Store detector cubes as sweep, column, row, band for the scan operators."""

    def __init__(self, path, fixed_gain):
        optics = path.optics
        self.w = w = path.raw.shape[1]
        self.h = h = path.raw.shape[0] // 2
        self.shape = (w, h, 6)
        self.size = w * h * 6
        self.x = np.arange(w)[:, None]
        self.y = np.arange(h)[None]
        self.raw = np.ascontiguousarray(path.raw.reshape(2, h, w, -1).swapaxes(1, 2), dtype=float)
        self.dark = path.calibration.dark_image.reshape(2, h, 1, -1).swapaxes(1, 2)
        self.white = np.ascontiguousarray(
            path.calibration.white_image.reshape(2, h, w, -1).swapaxes(1, 2), dtype=float
        )
        self.data = self.raw - self.dark
        self.inv_noise = 1 / np.sqrt(optics["sd"]**2 + 1 / 12)
        self.usable = (self.raw > 0) & (self.raw < 1023)
        self.kernel = np.stack((optics["psf"], optics["back_psf"]))
        self.columns = np.clip(self.x + np.arange(-2, 3), 0, w - 1)
        self.r = optics["retention"]
        self.turn = float(optics["turn"])
        self.track = optics["track"]
        self.track_sd = max(.015, float(optics["track_sd"]))
        self.log_gain, monitor_frame, monitor_normal = monitor_fit(optics)
        mode = optics["modes"][:, 4].copy()
        mode /= max(np.linalg.norm(mode), 1e-12)
        # Work in an orthogonal frame with the unobserved monitor bias
        # first. The remaining four coordinates retain monitor precision.
        coords = monitor_frame.T @ mode
        _, _, orthogonal = np.linalg.svd(coords[None], full_matrices=True)
        frame = monitor_frame @ orthogonal.T
        frame[:, 0] = mode
        self.gain_modes = frame.T * np.sqrt(len(mode))
        monitor_precision = orthogonal @ monitor_normal @ orthogonal.T
        self.monitor_factor = np.linalg.cholesky(monitor_precision[:, 1:, 1:]) * (
            np.sqrt(len(mode)) / max(float(optics["ref"]), 1e-6)
        )
        if fixed_gain is not None:
            self.log_gain = np.log(fixed_gain)
            self.gain_modes[:] = 0
        self.vector_size = self.size + self.w * 6

        basis = optics["basis"]
        u, singular, vt = np.linalg.svd(basis, full_matrices=False)
        self.frame = u * np.sqrt(len(basis))
        self.physical = (vt.T * (np.sqrt(len(basis)) / np.maximum(singular, 1e-9))).T
        # Absorb the tissue-aligned part of a gain change in the optical
        # coordinates. This leaves the joint fit sensitive to the spectral
        # component the tissue cannot mimic and to the calibrated mixing.
        self.bias_tissue = self.gain_modes @ self.frame / len(basis)
        self.bias_physical = self.bias_tissue @ self.physical
        self.exchange = basis[:, 3] - basis[:, 2]
        self.times = optics["times"]
        # Fit the load at the column's mean exposure time to reduce its
        # covariance with the transfer rate. Convert to endpoints at output.
        self.center = self.times.mean(axis=0)
        dt = self.times - self.center
        self.exchange_scale = 1 / max(
            np.sqrt(np.mean(self.exchange**2)) * np.sqrt(np.mean(dt**2)), .005
        )
        self.design = np.empty((2, w, 6, len(basis)))
        self.design[..., :5, :] = self.frame.T
        self.design[..., 5, :] = dt[..., None] * self.exchange * self.exchange_scale

        # In tissue coordinates the scattering prior acts on scattering
        # after subtracting the approximate vessel contribution.
        self.prior_map = np.zeros((6, 6))
        self.prior_map[:5, :5] = self.physical
        self.prior_map[:, 3] += self.prior_map[:, 2]
        self.prior_map[:, 1] -= .25 * self.prior_map[:, 3]
        self.prior_map[5, 5] = self.exchange_scale
        self.prior_sd = np.array([.018, .016, .023, .034, .023, .012])
        self.prior_map /= self.prior_sd
        self.bias_prior = np.pad(self.bias_physical, ((0, 0), (0, 1)))
        self.bias_prior[:, 3] += self.bias_prior[:, 2]
        self.bias_prior[:, 1] -= .25 * self.bias_prior[:, 3]
        self.bias_prior /= self.prior_sd

    def split(self, vector):
        return vector[:self.size].reshape(self.shape), vector[self.size:-self.w].reshape(self.w, 5), vector[-self.w:]

    def warp_index(self, motion):
        row = self.y + motion[:, None]
        low = np.floor(row).astype(np.intp)
        return np.clip(low, 0, self.h - 1), np.clip(low + 1, 0, self.h - 1), row - low

    def evaluate(self, vector):
        tissue, bias, motion = self.split(vector)
        low, high, frac = self.warp_index(motion)
        frac = frac[..., None]
        optical = tissue[None] @ self.design
        optical -= (bias @ (self.bias_tissue @ self.frame.T))[None, :, None, :]
        reflectance = np.exp(np.clip(-optical, -8, 3))
        native_back = reflectance[1]
        slope = native_back[self.x, high] - native_back[self.x, low]
        moved = np.copy(reflectance)
        moved[1] = native_back[self.x, low] + frac * slope
        scale = self.white * np.exp(self.log_gain - bias @ self.gain_modes)[None, :, None, :]
        instant = scale * spatial_forward(moved, self.kernel, self.columns)
        predicted = memory(instant, self.r, self.turn, False)
        return predicted, (low, high, frac, reflectance, slope, scale, instant)

    def residual(self, predicted):
        error = predicted - self.data
        # End codes carry no reliable count residual because of clipping
        # and forced saturation. Interior impulses are handled in the fit.
        return np.where(self.usable, error * self.inv_noise, 0.)

    def initial(self):
        base = self.white * np.exp(self.log_gain)[None, :, None, :]
        counts = self.data.copy()
        # Replace defects only for the provisional inverse used to start
        # the fit. The count-domain objective uses the supplied samples.
        local = median_filter(counts, size=(1, 1, 1, 5))
        local_bad = ~self.usable | (np.abs(counts - local) * self.inv_noise > 22)
        counts[local_bad] = local[local_bad]
        previous = np.zeros_like(counts)
        previous[0, 1:] = counts[0, :-1]
        previous[1, :-1] = counts[1, 1:]
        previous[1, -1] = self.turn * counts[0, -1]
        blurred = np.clip((counts - self.r * previous) / (1 - self.r) / base, .06, 1.25)
        optical = -np.log(blurred)
        model = optical @ self.frame / self.frame.shape[0]
        # Reject isolated faults remaining after the detector inverse.
        for _ in range(3):
            error = optical - model @ self.frame.T
            model += np.clip(error, -.035, .035) @ self.frame / self.frame.shape[0]

        motion = self.initial_motion(model)
        low, high, fraction = self.warp_index(-motion)
        reverse = model[1, self.x, low] + fraction[..., None] * (
            model[1, self.x, high] - model[1, self.x, low]
        )
        difference = reverse - model[0]
        direction = self.exchange @ self.frame / self.frame.shape[0]
        duration = self.times[1] - self.times[0]
        transfer = (difference @ direction) / (
            max(direction @ direction, 1e-10) * np.maximum(duration[:, None], .06)
        )
        transfer = median_filter(np.clip(transfer, 0, .35), size=3)
        start = np.zeros(self.vector_size)
        tissue, _, shift = self.split(start)
        tissue[..., :5] = (model[0] + reverse) / 2
        tissue[..., 5] = transfer / self.exchange_scale
        shift[:] = motion
        return start

    def initial_motion(self, images):
        direction = self.exchange @ self.frame
        direction /= max(np.linalg.norm(direction), 1e-12)
        stable = images - (images @ direction)[..., None] * direction
        stable = median_filter(stable, size=(1, 3, 1, 1))
        track = self.track
        limit = min(self.h - 2, max(3., np.max(np.abs(track)) + 1.))
        grid = np.linspace(-limit, limit, int(np.ceil(limit * 8)) + 1)
        cost = np.empty((self.w, len(grid)))
        for i, shift in enumerate(grid):
            low, high, frac = self.warp_index(np.full(self.w, shift))
            warped = stable[0, self.x, low] + frac[..., None] * (
                stable[0, self.x, high] - stable[0, self.x, low]
            )
            dist = np.mean(np.minimum((warped - stable[1])**2, .025**2), axis=(1, 2))
            # A broad tracker prior permits contiguous biased readings to
            # lose to consistent image evidence.
            cost[:, i] = dist / .0045**2 + .23 * np.log1p(((shift - track) / self.track_sd)**2)
        transition = np.minimum(((grid[:, None] - grid) / .6)**2, 3.) * .35
        history = []
        running = cost[0]
        for column in cost[1:]:
            candidates = running[:, None] + transition
            history.append(candidates.argmin(axis=0))
            running = column + candidates.min(axis=0)
        index = running.argmin()
        motion = [grid[index]]
        for parents in reversed(history):
            index = parents[index]
            motion.append(grid[index])
        return np.array(motion[::-1])

    def derivatives(self, state, weight):
        low, high, frac, reflectance, slope, scale, instant = state
        bias_optical = self.bias_tissue @ self.frame.T
        bias_receiving = -instant
        whitener = weight * self.inv_noise

        def forward(vector):
            tissue, bias, motion = self.split(vector)
            spectra = -(tissue[None] @ self.design)
            spectra += (bias @ bias_optical)[None, :, None, :]
            spectra *= reflectance
            back = spectra[1]
            spectra[1] = (
                back[self.x, low] * (1 - frac) + back[self.x, high] * frac
                + motion[:, None, None] * slope
            )
            signal = scale * spatial_forward(spectra, self.kernel, self.columns)
            signal += (bias @ self.gain_modes)[None, :, None, :] * bias_receiving
            return whitener * memory(signal, self.r, self.turn, False)

        def transpose(error):
            signal = memory(whitener * error, self.r, self.turn, True)
            result = np.empty(self.vector_size)
            tissue, bias, motion = self.split(result)
            bias[:] = np.sum(signal * bias_receiving, axis=(0, 2)) @ self.gain_modes.T
            spectra = spatial_transpose(signal * scale, self.kernel, self.columns)
            motion[:] = np.sum(spectra[1] * slope, axis=(1, 2))
            spectra[1] = warp_transpose(spectra[1], low, high, frac[..., 0])
            spectra *= reflectance
            bias += np.sum(spectra, axis=(0, 2)) @ bias_optical.T
            tissue[:] = -np.sum(spectra @ self.design.swapaxes(-1, -2), axis=0)
            return result

        return forward, transpose

    def prior(self, vector, increment=False):
        tissue, bias, motion = self.split(vector)
        maps = tissue @ self.prior_map - (bias @ self.bias_prior)[:, None, :]
        tracking_error = motion if increment else motion - self.track
        return [second(maps, 0), second(maps, 1), second(bias[:, 0], 0) / .008,
                bias[:, 0] / .12, second(motion, 0) / .42,
                (bias[:, None, 1:] @ self.monitor_factor)[:, 0],
                tracking_error / self.track_sd]

    def prior_transpose(self, residuals):
        result = np.zeros(self.vector_size)
        tissue, bias, motion = self.split(result)
        horizontal, vertical, bias_bend, bias_level, motion_bend, monitor, tracker = residuals
        maps = np.zeros_like(tissue)
        add_second_transpose(maps, horizontal, 0)
        add_second_transpose(maps, vertical, 1)
        tissue[:] = maps @ self.prior_map.T
        bias[:] = -maps.sum(axis=1) @ self.bias_prior.T
        bias[:, 0] += bias_level / .12
        bias[:, 1:] += (self.monitor_factor @ monitor[..., None])[..., 0]
        add_second_transpose(bias[:, 0], bias_bend / .008, 0)
        motion[:] = tracker / self.track_sd
        add_second_transpose(motion, motion_bend / .42, 0)
        return result

    def preconditioner(self, state, weight, bias_factor):
        low, high, frac, reflectance, slope, scale, _ = state
        # Build per-site normal blocks from the direct optical paths.
        direct = (scale * (1 - self.r) * self.inv_noise * weight)**2
        energy = spatial_transpose(direct, self.kernel**2, self.columns)
        sensor_back = energy[1].copy()
        zeros = np.zeros_like(frac[..., 0])
        energy[1] = warp_transpose(sensor_back * (1 - frac)**2, low, low, zeros)
        energy[1] += warp_transpose(sensor_back * frac**2, high, high, zeros)
        weighted = self.design[:, :, None] * (energy * reflectance**2)[..., None, :]
        normal = np.sum(weighted @ self.design[:, :, None].swapaxes(-1, -2), axis=0)
        normal += 8 * (self.prior_map @ self.prior_map.T) + np.eye(6) * 25
        inverse = np.linalg.inv(normal)
        motion_diag = np.sum(sensor_back * slope**2, axis=(1, 2)) + 6 / .42**2 + 1 / self.track_sd**2

        def apply(vector):
            result = np.empty_like(vector)
            tissue, bias, motion = self.split(vector)
            out_tissue, out_bias, out_motion = self.split(result)
            out_tissue[:] = (inverse @ tissue[..., None])[..., 0]
            out_bias[:] = cho_solve(bias_factor, bias.ravel(), check_finite=False).reshape(self.w, 5)
            out_motion[:] = motion / motion_diag
            return result

        return apply

    def gain_preconditioner(self, state, weight):
        # A strip-averaged Jacobian preserves cancellation of the source
        # and receiving terms for slowly changing, tissue-aligned bias.
        low, high, frac, reflectance, _, scale, instant = state
        moved = reflectance.mean(axis=2)
        back = reflectance[1]
        moved[1] = np.mean(back[self.x, low] * (1 - frac) + back[self.x, high] * frac, axis=1)
        receiving = scale.mean(axis=2)
        aligned_modes = self.bias_tissue @ self.frame.T
        derivative = np.zeros((2, self.w, self.w, 5, len(self.inv_noise)))
        axis = self.x[:, 0]
        for tap in range(5):
            source = self.columns[:, tap]
            contribution = receiving * self.kernel[:, :, tap] * moved[:, source]
            derivative[:, axis, source] += contribution[:, :, None, :] * aligned_modes
        derivative[:, axis, axis] -= instant.mean(axis=2)[:, :, None, :] * self.gain_modes
        propagated = memory(derivative.reshape(2, self.w, self.w * 5, -1), self.r, self.turn, False)
        propagated *= (np.sqrt(np.sum(weight**2, axis=2)) * self.inv_noise)[:, :, None, :]
        matrix = np.ascontiguousarray(propagated.transpose(0, 1, 3, 2)).reshape(-1, self.w * 5)
        normal = matrix.T @ matrix
        bend = second(np.eye(self.w), 0)
        bend_prior = self.h * (self.bias_prior @ self.bias_prior.T)
        bend_prior[0, 0] += 1 / .008**2
        normal += np.kron(bend.T @ bend, bend_prior)
        blocks = normal.reshape(self.w, 5, self.w, 5)
        blocks[axis, 0, axis, 0] += 1 / .12**2
        blocks[axis, 1:, axis, 1:] += self.monitor_factor @ self.monitor_factor.swapaxes(-1, -2)
        normal.flat[::normal.shape[0] + 1] += 2.
        return cho_factor(normal, check_finite=False)

    def solve(self):
        vector = self.initial()
        prior_limits = (2.1, 2.1, 2.5, 3., 2., 5., 2.)
        predicted, state = self.evaluate(vector)
        error, prior = self.residual(predicted), self.prior(vector)
        for iteration in range(9):
            cutoff = 9. if iteration < 2 else 5.
            robust = np.minimum(1., cutoff / np.maximum(np.abs(error), 1e-12))
            # Very large residuals after the initial fit are most likely
            # impulses. Suppress them more strongly than ordinary tails.
            if iteration >= 2:
                robust *= np.minimum(1., 13. / np.maximum(np.abs(error), 1e-12))**2
            weight = np.sqrt(robust) * self.usable
            prior_weights = [np.minimum(1., limit / np.maximum(np.abs(value), 1e-12))
                             for value, limit in zip(prior, prior_limits)]
            forward, transpose = self.derivatives(state, weight)
            if iteration in (0, 2, 5):
                bias_factor = self.gain_preconditioner(state, weight)
            apply = self.preconditioner(state, weight, bias_factor)
            rhs = -transpose(weight * error) - self.prior_transpose(
                [w * e for w, e in zip(prior_weights, prior)]
            )

            def normal(step):
                delta = self.prior(step, increment=True)
                return transpose(forward(step)) + self.prior_transpose(
                    [w * e for w, e in zip(prior_weights, delta)]
                ) + 2. * step

            step = conjugate_gradient(normal, apply, rhs, 44 if iteration < 3 else 32)
            _, bias_step, motion_step = self.split(step)
            scale = min(1., .23 / max(np.max(np.abs(bias_step)), 1e-12),
                        1.4 / max(np.max(np.abs(motion_step)), 1e-12))

            def objective(residual, regularization):
                # Freeze the impulse weights during the line search.
                return .5 * np.sum((weight * residual)**2) + sum(
                    huber(e, lim) for e, lim in zip(regularization, prior_limits)
                )

            start_value = objective(error, prior)
            for _ in range(7):
                candidate = vector + scale * step
                signal, candidate_state = self.evaluate(candidate)
                candidate_error, candidate_prior = self.residual(signal), self.prior(candidate)
                if objective(candidate_error, candidate_prior) <= start_value:
                    vector, state = candidate, candidate_state
                    error, prior = candidate_error, candidate_prior
                    break
                scale *= .5
        return self.outputs(vector)

    def outputs(self, vector):
        tissue, bias, _ = self.split(vector)
        gain = np.exp(np.clip(self.log_gain - bias @ self.gain_modes, np.log(.4), np.log(2.5)))
        middle = (tissue[..., :5] - (bias @ self.bias_tissue)[:, None, :]) @ self.physical
        total = np.clip(middle[..., 2] + middle[..., 3], np.nextafter(.1, 1.), 1.)
        transfer = np.clip(tissue[..., 5] * self.exchange_scale, 0., total)
        oxygen0 = np.clip(middle[..., 2] + self.center[:, None] * transfer, transfer, total)
        a = np.clip(middle, 0., 1.)
        e = a.copy()
        for image, oxygen in ((a, oxygen0), (e, oxygen0 - transfer)):
            image[..., 2] = oxygen
            image[..., 3] = total - oxygen
        return np.clip(gain, .4, 2.5), np.concatenate((a.swapaxes(0, 1), e.swapaxes(0, 1)))


def conjugate_gradient(operator, precondition, rhs, iterations):
    step = np.zeros_like(rhs)
    residual = rhs.copy()
    direction = precondition(residual)
    energy = residual @ direction
    tolerance = max(energy * 2e-7, 1e-18)
    for _ in range(iterations):
        if energy <= tolerance:
            break
        action = operator(direction)
        alpha = energy / max(direction @ action, 1e-30)
        step += alpha * direction
        residual -= alpha * action
        update = precondition(residual)
        next_energy = residual @ update
        direction = update + (next_energy / energy) * direction
        energy = next_energy
    return step


def reconstruct(path, fixed_gain=None):
    with threadpool_limits(limits=2, user_api="blas"):
        return PairedFit(path, fixed_gain).solve()
