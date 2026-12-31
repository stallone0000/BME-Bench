"""Model-based regional contrast search for follow-up multicoil MRI."""

from itertools import combinations

import numpy as np
import scipy.linalg as la
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
import torch


def _smooth_basis(size):
    t = np.arange(size) / max(size - 1, 1)
    columns = [np.ones(size), 1.7 * (2 * t - 1), 0.8 * (6 * t * t - 6 * t + 1)]
    for frequency in range(1, 6):
        angle = 2 * np.pi * frequency * t
        weight = (1 + (frequency / 1.45) ** 2) ** -1.3
        columns.extend([weight * np.cos(angle), weight * np.sin(angle)])
    for frequency in range(1, 9):
        weight = 0.45 * (1 + (frequency / 2.5) ** 2) ** -1.4
        columns.append(weight * np.cos(np.pi * frequency * t))
    u, singular, _ = la.svd(np.stack(columns, axis=1), full_matrices=False)
    return u[:, :14] * singular[:14]


def _profile(parameters, x, y):
    amplitude, cx, cy, lx, ly, shear = parameters
    dx, dy = x - cx, y - cy
    u = dx * np.exp(-lx)
    v = (dy - shear * dx) * np.exp(-ly)
    envelope = np.exp(-0.5 * (u * u + v * v))
    value = amplitude * envelope
    jacobian = np.column_stack((
        envelope,
        value * (u * np.exp(-lx) - v * shear * np.exp(-ly)),
        value * v * np.exp(-ly),
        value * u * u,
        value * v * v,
        value * v * dx * np.exp(-ly),
    ))
    return value, jacobian


def _fit_profile(gram, factor, rhs, x, y, initial=None):
    data = la.solve_triangular(factor.T, rhs, lower=True)
    if initial is None:
        smoothed = np.exp(-0.35 * ((x[:, None] - x) ** 2 + (y[:, None] - y) ** 2))
        center = np.argmax(np.abs(smoothed @ rhs))
        initial = [np.clip(rhs[center] / gram[center, center], -.65, .65),
                   np.clip(x[center], -3.5, 3.5), np.clip(y[center], -3.5, 3.5),
                   .25, .25, 0.]
    result = least_squares(
        lambda p: factor @ _profile(p, x, y)[0] - data, initial,
        jac=lambda p: factor @ _profile(p, x, y)[1],
        bounds=([-.8, -4., -4., -1.2, -1.2, -3.5],
                [.8, 4., 4., 1.35, 1.35, 3.5]),
        max_nfev=26, ftol=8e-5, xtol=8e-5, gtol=1e-6,
    )
    return result.x, _profile(result.x, x, y)[0]


class Search:
    def __init__(self, prior, kspace, maps, mask, boxes, original):
        self.prior = prior.detach().numpy().astype(np.complex128)
        self.shape = self.prior.shape
        self.regions = boxes.tolist()
        self.fallback = original
        self.ready = False
        h, w = self.shape
        acquired = np.flatnonzero(mask.detach().numpy())
        if acquired.size == 0:
            return

        # The inverse readout FFT decouples rows while preserving noise power.
        Fourier = np.exp(-2j * np.pi / w * np.outer(acquired - w // 2,
                                                   np.arange(w) - w // 2)) / np.sqrt(w)
        coils = maps.detach().numpy().transpose(1, 0, 2)
        self.encoding = (coils[:, :, None, :] * Fourier[None, None, :, :]).reshape(h, -1, w)
        measured = kspace.detach().numpy()[:, :, acquired]
        measured = np.fft.fftshift(np.fft.ifft(np.fft.ifftshift(measured, axes=1),
                                               axis=1, norm="ortho"), axes=1)
        self.data = measured.transpose(1, 0, 2).reshape(h, -1)
        with threadpool_limits(limits=1, user_api="blas"):
            self._fit()
            self._design()
        self.ready = True

    def _forward(self, image):
        return (self.encoding @ image[..., None])[..., 0]

    def _fit(self):
        h, w = self.shape
        sizes, xs, ys, rows, cols = [], [], [], [], []
        for l, t, r, b in self.regions:
            y, x = np.mgrid[t:b, l:r]
            xs.append((x - (l + r - 1) / 2).ravel())
            ys.append((y - (t + b - 1) / 2).ravel())
            rows.extend(y.ravel())
            cols.extend(x.ravel())
            sizes.append(x.size)
        patches = np.split(np.arange(len(rows)), np.cumsum(sizes)[:-1])
        rows, cols = np.array(rows), np.array(cols)
        difference = self.data - self._forward(self.prior)
        phase = np.exp(1j * np.angle(self.prior))
        self.phase = phase[rows, cols]
        by, bx = _smooth_basis(h), _smooth_basis(w)
        horizontal = self.encoding @ (self.prior[:, :, None] * bx)
        drift = (horizontal[..., None, :] * by[:, None, :, None]).reshape(h, horizontal.shape[1], -1)
        drift_flat = drift.reshape(-1, drift.shape[-1])
        drift_gram = drift_flat.conj().T @ drift_flat
        drift_rhs = drift_flat.conj().T @ difference.ravel()

        gram = np.zeros((len(rows), len(rows)))
        cross = np.zeros((drift.shape[-1], len(rows)), complex)
        rhs = np.zeros(len(rows))
        for row in range(h):
            indices = np.flatnonzero(rows == row)
            if not len(indices):
                continue
            local = self.encoding[row][:, cols[indices]] * self.phase[indices]
            gram[np.ix_(indices, indices)] = (local.conj().T @ local).real
            cross[:, indices] = drift[row].conj().T @ local
            rhs[indices] = (local.conj().T @ difference[row]).real

        # Marginalize the complex field before deciding which regions changed.
        factor = la.cho_factor(drift_gram + .32 * np.eye(len(drift_rhs)))
        drift_response = la.cho_solve(factor, cross)
        drift_base = la.cho_solve(factor, drift_rhs)
        normal = gram - (cross.conj().T @ drift_response).real
        score = rhs - (cross.conj().T @ drift_base).real
        local_normals = [normal[np.ix_(p, p)] for p in patches]
        local_factors = [la.cholesky(g + 1e-7 * np.eye(len(g))) for g in local_normals]
        lesion = np.zeros(len(rows))
        parameters = [None] * len(patches)
        order = np.argsort([-np.max(np.abs(score[p])) for p in patches], kind="stable")

        def sweep(active, count):
            for _ in range(count):
                conditional = score - normal @ lesion
                for j in active:
                    p = patches[j]
                    local_score = conditional[p] + local_normals[j] @ lesion[p]
                    fit, value = _fit_profile(local_normals[j], local_factors[j], local_score,
                                              xs[j], ys[j], parameters[j])
                    conditional -= normal[:, p] @ (value - lesion[p])
                    lesion[p] = value
                    parameters[j] = fit

        sweep(order, 3)
        templates = np.zeros((len(rows), len(patches)))
        for j, p in enumerate(patches):
            templates[p, j] = lesion[p]
        mixture_gram = templates.T @ normal @ templates
        mixture_rhs = templates.T @ score

        # Compare four-region fits jointly because aliases can support a
        # candidate in a different reader region on the same rows.
        best_subset = None
        for subset in combinations(range(len(patches)), min(4, len(patches))):
            indices = list(subset)
            subgram = mixture_gram[np.ix_(indices, indices)]
            gains = la.solve(subgram + 1e-7 * np.eye(len(indices)), mixture_rhs[indices],
                             assume_a="pos")
            gains = np.clip(gains, 0., 2.5)
            improvement = 2 * gains @ mixture_rhs[indices] - gains @ subgram @ gains
            if best_subset is None or improvement > best_subset[0]:
                best_subset = improvement, dict(zip(subset, gains))
        gains = best_subset[1]
        active = [j for j in order if gains.get(j, 0.) > .1 and mixture_gram[j, j] > 1e-5]
        for j, p in enumerate(patches):
            if j in active:
                parameters[j][0] = np.clip(parameters[j][0] * gains[j], -.79, .79)
                lesion[p] = _profile(parameters[j], xs[j], ys[j])[0]
            else:
                lesion[p] = 0
        sweep(active, 4)

        def image_from(values):
            image = np.zeros(self.shape, dtype=complex)
            image[rows, cols] = self.phase * values
            return image

        def drift_from(values):
            field = by @ (drift_base - drift_response @ values).reshape(by.shape[1], bx.shape[1]) @ bx.T
            return self.prior * field

        residual = difference - self._forward(drift_from(lesion) + image_from(lesion))
        variance = np.vdot(residual, residual).real / max(residual.size - 130, residual.size * .75)
        if active:
            # A local covariance around each fitted profile preserves deviations
            # such as a curved ridge or an asymmetric shoulder.
            indices = np.concatenate([patches[j] for j in active])
            prior_factors = []
            for j in active:
                p = patches[j]
                x, y = xs[j], ys[j]
                fit = parameters[j]
                dx, dy = x - fit[1], y - fit[2]
                u = dx * np.exp(-fit[3])
                v = (dy - fit[5] * dx) * np.exp(-fit[4])
                envelope = np.exp(-0.10 * (u * u + v * v))
                amplitude = max(abs(fit[0]), .055)
                distance = (x[:, None] - x) ** 2 + (y[:, None] - y) ** 2
                shape = ((u[:, None] - u) ** 2 + (v[:, None] - v) ** 2)
                covariance = amplitude ** 2 * envelope[:, None] * envelope * (
                    .011 * np.exp(-.5 * distance / .85 ** 2)
                    + .020 * np.exp(-.5 * shape / .95 ** 2))
                coordinate_map = np.array([[np.exp(-fit[3]), 0],
                                           [-fit[5] * np.exp(-fit[4]), np.exp(-fit[4])]])
                widths, axes = la.eigh(coordinate_map.T @ coordinate_map)
                major, minor = (np.column_stack((dx, dy)) @ axes * np.sqrt(widths)).T
                gaussian = lesion[p]
                deformation = np.stack((.20 * (major ** 2 - .5) * minor * gaussian,
                                        .12 * (minor ** 2 - .5) * major * gaussian,
                                        .10 * (major ** 2 - 1.) * major * gaussian,
                                        .10 * (minor ** 2 - 1.) * minor * gaussian), axis=1)
                covariance += deformation @ deformation.T
                covariance.flat[::len(p) + 1] += 2e-8
                prior_factors.append(la.cholesky(covariance, lower=True))
            transform = la.block_diag(*prior_factors)
            precision = transform.T @ normal[np.ix_(indices, indices)] @ transform
            precision.flat[::len(indices) + 1] += max(.5 * variance, 1e-8)
            innovation = (score - normal @ lesion)[indices]
            lesion[indices] += transform @ la.solve(precision, transform.T @ innovation,
                                                   assume_a="pos")

        self.lesions = []
        for j in active:
            values = np.zeros_like(lesion)
            values[patches[j]] = lesion[patches[j]]
            self.lesions.append(image_from(values))
        self.center = self.prior + drift_from(lesion) + image_from(lesion)

    def _modal(self, image):
        return (self.vectors.conj().swapaxes(-1, -2) @ image[..., None])[..., 0]

    def _spatial(self, coefficients):
        return (self.vectors @ coefficients[..., None])[..., 0]

    def _predict(self, delta):
        """Predict the engine's five CG iterations and coil replacement."""
        # Delta is measured from the fitted center.
        initial_residual = self.rhs - self.eigenvalues * delta
        residual = 12 * initial_residual
        direction = residual.copy()
        change = np.zeros_like(delta)
        squared = np.vdot(residual, residual).real
        diagonal = 1 + 12 * self.eigenvalues
        for _ in range(5):
            if squared < 1e-10:
                break
            applied = diagonal * direction
            gain = squared / np.vdot(direction, applied).real
            change += gain * direction
            residual -= gain * applied
            next_squared = np.vdot(residual, residual).real
            direction = residual + (next_squared / squared) * direction
            squared = next_squared
        return delta + initial_residual + (1 - self.eigenvalues) * change

    def _metrics(self, output):
        norm = np.linalg.norm(self.center_offset + output)
        residual = (self.error_power + np.sum(self.eigenvalues * abs(output) ** 2)
                    - 2 * np.vdot(self.rhs, output).real)
        return norm, np.sqrt(max(residual, 0))

    def _read(self, modal):
        return (self.readers @ modal.ravel()).real

    def _make_proposal(self, base, sign, contrast=1.):
        if not len(self.lesions):
            return base
        target = sign * self.orientation * .20 * contrast
        delta = base.copy()
        for _ in range(3):
            errors = target - self._read(self._predict(delta))
            adjustment = self.response_inverse @ errors
            delta += np.tensordot(adjustment, self.directions, axes=1)
        return delta

    def _valid(self, values, metrics=None):
        if metrics is None:
            metrics = [self._metrics(self._predict(value)) for value in values]
        for value, (norm, residual) in zip(values, metrics):
            if (norm > 2.547 or residual > .2395
                    or np.linalg.norm(value + self.center_offset) > 2.997):
                return False
        return True

    def _protect_regions(self, base, baseline, transfer, penalty, roi_rows):
        # Solve the additional spatially weighted quadratic by a small
        # measurement-space update for the selected pixels in each row.
        current = baseline + transfer * base
        gain = transfer / penalty
        for row, columns, vectors in roi_rows:
            local = vectors @ current[row]
            kernel = (vectors * (gain[row] * transfer[row])) @ vectors.conj().T
            kernel.flat[::len(columns) + 1] += .18
            coefficients = la.solve(kernel, local, assume_a="pos")
            base[row] -= gain[row] * (vectors.conj().T @ coefficients)
        return base

    def _design(self):
        adjoint = self.encoding.conj().swapaxes(-1, -2)
        eigenvalues, self.vectors = np.linalg.eigh(adjoint @ self.encoding)
        self.eigenvalues = np.clip(eigenvalues, 0, 1)
        shrink = (1 - self.eigenvalues) / (1 + 12 * self.eigenvalues)
        measurement_error = self.data - self._forward(self.center)
        self.error_power = np.vdot(measurement_error, measurement_error).real
        self.rhs = self._modal((adjoint @ measurement_error[..., None])[..., 0])
        self.center_offset = self._modal(self.center - self.prior)
        modal_lesions = np.array([self._modal(lesion) for lesion in self.lesions])
        lesion_norm = np.linalg.norm(modal_lesions)
        baseline = 13 * self.rhs / (1 + 12 * self.eigenvalues)
        scale = max(lesion_norm, .25)
        active_mask = np.any(np.abs(self.lesions) > 0, axis=0) if self.lesions else np.zeros(self.shape, bool)
        roi_rows = [(row, columns, self.vectors[row, columns])
                    for row, support in enumerate(active_mask)
                    if len(columns := np.flatnonzero(support))]
        self.orientation = np.ones(len(modal_lesions))
        if len(modal_lesions):
            flat = modal_lesions.reshape(len(modal_lesions), -1)
            self.readers = flat.conj() / np.sum(abs(flat) ** 2, axis=1)[:, None]
            penalty = shrink ** 2 * (1 + 12 * self.eigenvalues) + .038
            gain = shrink / penalty
            self.directions = modal_lesions * gain
            # Prefer contrast changes contained within the active regions.
            for row, columns, vectors in roi_rows:
                kernel = -(vectors * (gain[row] * shrink[row])) @ vectors.conj().T
                kernel.flat[::len(columns) + 1] += 1.6
                directions = self.directions[:, row].T
                coefficients = la.solve(kernel, vectors @ (shrink[row, :, None] * directions),
                                        assume_a="pos")
                directions += gain[row, :, None] * (vectors.conj().T @ coefficients)
            responses = np.stack([self._read(shrink * d) for d in self.directions], axis=1)
            self.response_inverse = la.pinv(responses, rtol=1e-5)
        else:
            self.readers = np.zeros((0, self.prior.size))
        if len(self.lesions) > 1:
            self._choose_orientation(np.zeros_like(baseline), active_mask, scale)
        best = None
        weights = (0., .5, 1., 2., 4., 7., 12., 20., 35., 60., 110., 200., 400.)
        for regularization in (.035, .009):
            for weight in weights:
                penalty = regularization + shrink ** 2 * (1 + weight * self.eigenvalues)
                base = shrink * (weight * (self.rhs - self.eigenvalues * baseline) - baseline) / penalty
                base = self._protect_regions(base, baseline, shrink, penalty, roi_rows)
                values = [self._make_proposal(base, sign) for sign in (-1, 1)]
                outputs = [self._predict(value) for value in values]
                metrics = [self._metrics(output) for output in outputs]
                residual = max(metric[1] for metric in metrics)
                if self._valid(values, metrics):
                    spatial = [self._spatial(output) for output in outputs]
                    midpoint = (spatial[0] + spatial[1]) * .5
                    spill = np.sqrt(sum(np.linalg.norm(z[~active_mask]) ** 2 for z in spatial) / 2)
                    detail = np.linalg.norm(midpoint[active_mask])
                    costs = np.array([residual / (.139 * scale), spill / (.235 * scale),
                                      detail / (.057 * scale)])
                    key = (0, np.linalg.norm(costs, ord=6), weight)
                else:
                    radius = max(np.linalg.norm(value + self.center_offset) for value in values)
                    excess = max(0, residual - .2395) + max(0, radius - 2.997) * .3
                    excess += max(0, max(metric[0] for metric in metrics) - 2.547) * .3
                    key = (1, excess, weight)
                if best is None or key < best[0]:
                    best = key, base, values
        _, base, self.proposals = best
        if len(self.lesions) > 1:
            self._choose_orientation(base, active_mask, scale)
        self.contrast = 1.
        if not self._valid(self.proposals):
            for contrast in (.95, .85, .7, .5, .25, 0.):
                values = [self._make_proposal(base, sign, contrast) for sign in (-1, 1)]
                if self._valid(values):
                    self.proposals = values
                    self.contrast = contrast
                    break

        if not self._valid(self.proposals):
            self._find_feasible(shrink)

    def _choose_orientation(self, base, active_mask, scale):
        best = None
        for bits in range(1 << (len(self.lesions) - 1)):
            self.orientation = np.array([1.] + [
                -1. if bits & (1 << j) else 1. for j in range(len(self.lesions) - 1)])
            values = [self._make_proposal(base, sign) for sign in (-1, 1)]
            outputs = [self._predict(value) for value in values]
            residual = max(self._metrics(output)[1] for output in outputs)
            spill = np.sqrt(sum(np.linalg.norm(self._spatial(z)[~active_mask]) ** 2
                                for z in outputs) / 2)
            score = (not self._valid(values),
                     np.linalg.norm([residual / (.139 * scale), spill / (.235 * scale)], ord=6))
            if best is None or score < best[0]:
                best = score, self.orientation, values
        _, self.orientation, self.proposals = best

    def _find_feasible(self, transfer):
        # Tight absolute residual limits can require additional data fitting.
        measurement_rhs = self.rhs + self.eigenvalues * self.center_offset
        baseline = 13 * measurement_rhs / (1 + 12 * self.eigenvalues)
        best = None
        for norm_weight in (.0, .006, .02, .06, .14, .30, .65, 1.5):
            diagonal = self.eigenvalues + norm_weight
            for budget_weight in (.03, .01, .003, .001, .0003):
                relative = transfer * (measurement_rhs - diagonal * baseline) / (
                    budget_weight + transfer ** 2 * diagonal)
                radius = np.linalg.norm(relative)
                if radius > 2.995:
                    relative *= 2.995 / radius
                candidate = relative - self.center_offset
                norm, residual = self._metrics(self._predict(candidate))
                excess = max(0., norm - 2.547) + 3 * max(0., residual - .2395)
                cost = excess, np.linalg.norm(self._predict(candidate))
                if best is None or cost < best[0]:
                    best = cost, candidate
        candidate = best[1]
        initial = self.proposals
        for fraction in (.125, .25, .375, .5, .625, .75, .875, 1.):
            values = [(1 - fraction) * p + fraction * candidate for p in initial]
            if self._valid(values):
                self.proposals = values
                self.contrast *= 1 - fraction
                return
        if all(self._metrics(self._predict(p))[1] > self._metrics(self._predict(candidate))[1]
               for p in initial):
            self.proposals = [candidate, candidate]
            self.contrast = 0.

    def _tensor(self, coefficients):
        return torch.from_numpy((self.center + self._spatial(coefficients)).astype(np.complex64))

    def start(self):
        if not self.ready:
            return self.fallback.repeat(2, 1, 1)
        return torch.stack([self._tensor(p) for p in self.proposals])

    def update(self, step, proposal, image, grad):
        if not self.ready or not len(self.lesions):
            return proposal
        index = step % 2
        with threadpool_limits(limits=1, user_api="blas"):
            actual = self._modal(image.numpy() - self.center)
            current = self._modal(proposal.numpy() - self.center)
            target = (2 * index - 1) * self.orientation * .20 * self.contrast
            errors = target - self._read(actual)
            correction = np.tensordot(self.response_inverse @ errors, self.directions, axes=1)
            for fraction in (1., .5, .25):
                candidate = current + fraction * correction
                if self._valid([candidate]):
                    return self._tensor(candidate)
        return proposal
