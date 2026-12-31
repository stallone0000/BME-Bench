"""Joint threshold fitting for the offline initiation model."""
import numpy as np
from scipy.linalg import helmert, solve


def _bounded_sum(values, low, high, total):
    """Project onto the intersection of a box and a sum constraint."""
    if np.all((values >= low) & (values <= high)):
        return values
    left, right = np.min(values - high), np.max(values - low)
    for _ in range(40):
        middle = (left + right) * 0.5
        if np.clip(values - middle, low, high).sum() > total:
            left = middle
        else:
            right = middle
    return np.clip(values - (left + right) * 0.5, low, high)


class ThresholdFit:
    def __init__(self, study, bank=None, offsets=None, peak=None):
        # Sweep-major order keeps the fibers sharing an offset contiguous.
        measured = np.asarray(study["measured"]).transpose(0, 2, 1)
        self.valid = np.isfinite(measured) & (measured > 0)
        self.observed = np.log(np.where(self.valid, measured, 1.0))
        self.epochs, self.sweeps, self.fibers = measured.shape
        self.pivot = float(np.median(study["width"]))
        self.width_term = self.pivot / np.asarray(study["width"]) - 1
        self.b_low = 15 / (15 + self.pivot)
        self.b_high = 1200 / (1200 + self.pivot)
        self.mix = np.full((self.epochs, 4), 0.25)
        self.gain = np.ones((self.epochs, 20))
        self.bank = bank
        self.offsets = offsets
        self.pattern = np.asarray(study["pattern"])
        self.study = study
        self.mix_basis = helmert(4).T.copy()
        self.gain_basis = helmert(20).T.copy()
        self.field_size = 22 if bank is not None else 0
        if bank is not None:
            self.vertices = np.arange(len(bank))[:, None]
            self.vertex_fiber = np.repeat(np.arange(self.fibers), np.diff(offsets))
            self.log_peak = None
        else:
            self.log_peak = np.log(np.maximum(peak.transpose(0, 2, 1), 1e-6))

    def response(self, mix, gain, a, b, jacobian=False):
        if self.bank is None:
            log_peak = self.log_peak
            field_jac = None
        else:
            log_peak = np.empty_like(self.observed)
            field_jac = [] if jacobian else None
            for e, pattern in enumerate(self.pattern):
                effective = np.einsum("pbc,b->pc", self.bank, mix[e])
                current = pattern * gain[e]
                local = effective @ current.T
                magnitude = np.abs(local)
                peak = np.maximum.reduceat(magnitude, self.offsets[:-1], axis=0)
                log_peak[e] = np.log(np.maximum(peak.T, 1e-6))
                if jacobian:
                    maxima = magnitude == peak[self.vertex_fiber]
                    vertex = np.minimum.reduceat(
                        np.where(maxima, self.vertices, len(local)),
                        self.offsets[:-1], axis=0,
                    ).T
                    sweep, fiber = np.nonzero(self.valid[e])
                    selected = vertex[sweep, fiber]
                    drive = local[selected, sweep]
                    scale = np.divide(-1.0, drive, out=np.zeros_like(drive),
                                      where=np.abs(drive) > 1e-6)
                    mix_diff = np.einsum("ibc,ic->ib", self.bank[selected], current[sweep])
                    gain_diff = effective[selected] * pattern[sweep]
                    jac = np.zeros((self.sweeps, self.fibers, self.field_size))
                    jac[sweep, fiber] = scale[:, None] * np.column_stack(
                        (mix_diff @ self.mix_basis, gain_diff @ self.gain_basis)
                    )
                    field_jac.append(jac)
        width = self.width_term[..., None]
        prediction = a + np.log1p(width * b) - log_peak
        return prediction, field_jac

    @staticmethod
    def profile(residual, weight):
        """Fit free sweep offsets subject to zero sum in each complete epoch."""
        mass = weight.sum(axis=2)
        inverse = np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > 0)
        mean = (weight * residual).sum(axis=2) * inverse
        denominator = inverse.sum(axis=1, keepdims=True)
        correction = np.divide(mean.sum(axis=1, keepdims=True), denominator,
                               out=np.zeros_like(denominator), where=denominator > 0)
        offset = mean - inverse * correction
        return residual - offset[..., None]

    def normal_equations(self, field_jac, b, residual, weight):
        """Form the Gauss–Newton system after eliminating the sweep offsets."""
        field = self.field_size
        field_end = self.epochs * field
        size = field_end + 2 * self.fibers
        normal = np.zeros((size, size))
        rhs = np.zeros(size)
        fibers = np.arange(self.fibers)
        a_idx = field_end + fibers
        b_idx = a_idx + self.fibers
        slope = self.width_term[..., None] / (1 + self.width_term[..., None] * b)
        for e, w in enumerate(weight):
            weighted_residual = w * residual[e]
            ws = w * slope[e]
            base = w.sum(axis=0)
            cross = ws.sum(axis=0)
            normal[a_idx, a_idx] += base
            normal[a_idx, b_idx] += cross
            normal[b_idx, a_idx] += cross
            normal[b_idx, b_idx] += (ws * slope[e]).sum(axis=0)
            rhs[a_idx] += weighted_residual.sum(axis=0)
            rhs[b_idx] += (weighted_residual * slope[e]).sum(axis=0)
            idx = np.r_[np.arange(e * field, (e + 1) * field), a_idx, b_idx]
            sweep_design = np.column_stack((w, ws))
            if field:
                jac = field_jac[e]
                weighted = w[..., None] * jac
                flat = jac.reshape(-1, field)
                epoch_slice = slice(e * field, (e + 1) * field)
                normal[epoch_slice, epoch_slice] = flat.T @ weighted.reshape(-1, field)
                aw = weighted.sum(axis=0)
                bw = (weighted * slope[e, ..., None]).sum(axis=0)
                cross_field = np.concatenate((aw, bw), axis=0)
                normal[epoch_slice, field_end:] += cross_field.T
                normal[field_end:, epoch_slice] += cross_field
                rhs[epoch_slice] = flat.T @ weighted_residual.ravel()
                sweep_design = np.column_stack((weighted.sum(axis=1), sweep_design))
            mass = w.sum(axis=1)
            inverse = np.divide(1.0, mass, out=np.zeros_like(mass), where=mass > 0)
            scaled = inverse[:, None] * sweep_design
            correction = sweep_design.T @ scaled
            if inverse.sum() > 0:
                mean_design = scaled.sum(axis=0)
                correction -= np.outer(mean_design, mean_design) / inverse.sum()
            normal[np.ix_(idx, idx)] -= correction
        return normal, rhs

    def candidate(self, a, b, step, fraction):
        field_end = self.epochs * self.field_size
        mix, gain = self.mix, self.gain
        if field_end:
            field_step = step[:field_end].reshape(self.epochs, self.field_size)
            mix = self.mix + fraction * (field_step[:, :3] @ self.mix_basis.T)
            gain = self.gain + fraction * (field_step[:, 3:] @ self.gain_basis.T)
            mix = np.stack([_bounded_sum(row, 0.0, 1.0, 1.0) for row in mix])
            gain = np.stack([_bounded_sum(row, 0.2, 3.5, 20.0) for row in gain])
        b = np.clip(b + fraction * step[field_end + self.fibers:], self.b_low, self.b_high)
        a = a + fraction * step[field_end:field_end + self.fibers]
        a = np.clip(a, np.log(0.5) - np.log1p(-b), np.log(180.0) - np.log1p(-b))
        return mix, gain, a, b

    def epoch_scores(self, a, b, sigma):
        prediction, _ = self.response(self.mix, self.gain, a, b)
        raw = self.observed - prediction
        weight = self.valid.astype(float)
        for _ in range(5):
            residual = self.profile(raw, weight)
            weight = self.valid * np.minimum(1, 1.8 * sigma / np.maximum(np.abs(residual), 1e-12))
        absolute = np.abs(self.profile(raw, weight))
        scores = (np.minimum(absolute, 2.5 * sigma)**2 * self.valid).sum(axis=(1, 2))
        return scores / np.maximum(1, self.valid.sum(axis=(1, 2)))

    def retry_epoch(self, rho, tau, sigma):
        """Retry the weakest epoch from alternate mixtures with fixed fibers."""
        b = tau / (tau + self.pivot)
        a = np.log(rho) - np.log1p(-b)
        scores = self.epoch_scores(a, b, sigma)
        e = int(np.argmax(scores))
        if scores[e] < 1.05 * np.median(scores) or scores[e] < sigma**2:
            return False
        data = {key: self.study[key][e:e + 1] for key in ("pattern", "width", "measured")}
        trial = ThresholdFit(data, bank=self.bank, offsets=self.offsets)
        local_b = tau / (tau + trial.pivot)
        local_a = np.log(rho) - np.log1p(-local_b)
        best = scores[e]
        best_mix, best_gain = self.mix[e].copy(), self.gain[e].copy()
        for bank_index in np.argsort(self.mix[e])[:-1]:
            start = np.full(4, 0.085)
            start[bank_index] = 0.745
            trial.mix[0] = start
            trial.gain[0] = self.gain[e]
            trial.fit(initial=(rho, tau), fixed_fibers=True)
            score = trial.epoch_scores(local_a, local_b, sigma)[0]
            if score < best:
                best = score
                best_mix, best_gain = trial.mix[0].copy(), trial.gain[0].copy()
        if best < scores[e] * 0.98:
            self.mix[e], self.gain[e] = best_mix, best_gain
            return True
        return False

    def fit(self, initial=None, fixed_fibers=False):
        if initial is None:
            b = np.full(self.fibers, 140 / (140 + self.pivot))
            a = np.zeros(self.fibers)
            pred, _ = self.response(self.mix, self.gain, a, b)
            for f in range(self.fibers):
                keep = self.valid[:, :, f]
                if keep.any():
                    a[f] = np.median((self.observed[:, :, f] - pred[:, :, f])[keep])
        else:
            rho, tau = initial
            b = tau / (tau + self.pivot)
            a = np.log(rho) - np.log1p(-b)

        weight = self.valid.astype(float)
        sigma = None
        # Broad Huber weights establish the field before classifying spike errors.
        if initial is None:
            warmup = (0.30, 0.26, 0.22, 0.18, 0.14, 0.11, 0.09, 0.07, 0.05)
            iterations = 20
        elif fixed_fibers:
            warmup = (0.15, 0.11, 0.08, 0.065, 0.05)
            iterations = 9
        else:
            warmup = ()
            iterations = 10
        iterations += len(warmup)
        contamination = np.full((2, self.fibers), 0.08)
        count = self.valid.sum(axis=(0, 1))
        for iteration in range(iterations):
            prediction, jac = self.response(self.mix, self.gain, a, b, jacobian=True)
            raw = self.observed - prediction
            if iteration < len(warmup):
                log_peak = a + np.log1p(self.width_term[..., None] * b) - prediction
                relative = log_peak - np.median(log_peak, axis=1, keepdims=True)
                reliability = np.exp(np.minimum(relative + 0.15, 0))
                reliability **= max(0, 2 - iteration / 5)
            for _ in range(3):
                residual = self.profile(raw, weight)
                if iteration < len(warmup):
                    weight = (self.valid * reliability) * np.minimum(
                        1, warmup[iteration] / np.maximum(np.abs(residual), 1e-12)
                    )
                else:
                    if sigma is None:
                        deviations = np.abs(residual[self.valid])
                        sigma = np.clip(np.median(deviations) / 0.6745, 0.009, 0.20) if deviations.size else 0.03
                    ordinary = (1 - contamination.sum(axis=0)) * np.exp(
                        -0.5 * (residual / sigma)**2
                    ) / sigma
                    positive = contamination[0] * np.exp(-0.5 * ((residual - 0.30) / 0.27)**2) / 0.27
                    negative = contamination[1] * np.exp(-0.5 * ((residual + 0.30) / 0.27)**2) / 0.27
                    mixture = np.maximum(ordinary + positive + negative, 1e-100)
                    weight = self.valid * np.maximum(ordinary / mixture, 1e-8)
                    signed = np.stack((positive, negative)) / mixture
                    pooled = (np.sum(signed * self.valid, axis=(1, 2, 3)) + 2) / (count.sum() + 24)
                    contamination = ((signed * self.valid).sum(axis=(1, 2)) + 30 * pooled[:, None])
                    contamination /= count + 30
                    contamination *= np.minimum(1, 0.48 / np.maximum(contamination.sum(axis=0), 1e-10))
                    if weight.sum():
                        sigma = np.clip(np.sqrt(np.sum(weight * residual**2) / weight.sum()) * 1.015,
                                        0.008, 0.20)
            # The Gaussian posterior weights isolate the ordinary readings
            # for the field and strength-duration update.
            residual = self.profile(raw, weight)
            normal, rhs = self.normal_equations(jac, b, residual, weight)
            diagonal = np.diag(normal).clip(min=1)
            damping = 0.001 if iteration < len(warmup) else 0.00003
            normal.flat[::len(normal) + 1] += damping * diagonal
            free = self.field_size * self.epochs if fixed_fibers else len(rhs)
            step = np.zeros_like(rhs)
            step[:free] = solve(normal[:free, :free], rhs[:free], assume_a="pos", check_finite=False)
            objective = np.sum(weight * residual**2)
            improvement = 0.0
            for fraction in (1.0, 0.5, 0.25, 0.125, 0.0625):
                candidate = self.candidate(a, b, step, fraction)
                trial, _ = self.response(*candidate)
                error = self.profile(self.observed - trial, weight)
                improvement = objective - np.sum(weight * error**2)
                if improvement > 0:
                    self.mix, self.gain, a, b = candidate
                    break
            if iteration >= len(warmup) + 8 and improvement < 1e-8 * (1 + objective):
                break
        rho = np.clip(np.exp(a + np.log1p(-b)), 0.5, 180)
        tau = np.clip(self.pivot * b / (1 - b), 15, 1200)
        if initial is None and self.field_size and self.epochs > 1:
            if self.retry_epoch(rho, tau, sigma):
                return self.fit(initial=(rho, tau))
        return rho, tau
