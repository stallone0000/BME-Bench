"""Gaussian source conditioning and robust backup fitting for one recording."""

import math

import torch


class RecordingPrior:
    """Centered sensor and source model conditioned on exact visible samples."""

    def __init__(self, raw, lost, field, spectrum, envelope, floor):
        self.n = raw.shape[2]
        self.t = self.n * 200
        self.field = field - field.mean(dim=0)
        self.spectrum = spectrum
        self.envelope = envelope
        self.noise = floor[0].item()
        self.raw = raw.reshape(19, self.n, 200)
        self.missing = lost.reshape(19, self.n, 1)
        self.count = self.missing.sum(dim=0)
        self.offset = -self.raw.sum(dim=0) / self.count
        self.k = field.shape[1]

        # The precision of the visible sensor noise includes the common
        # reference. Its missing block has the opposite observed sum.
        visible = (~self.missing).squeeze(-1).T.double()
        gains = self.field.double()
        gram = torch.einsum("nc,ci,cj->nij", visible, gains, gains)
        totals = visible @ gains
        gram += totals.unsqueeze(-1) * totals.unsqueeze(-2) / self.count.squeeze(-1)[:, None, None]

        # Approximate the source precision in a patchwise cosine basis.
        # This is only an optimizer metric. The objective uses the full
        # circular spectrum and the envelope at every sample.
        samples = torch.arange(200, dtype=torch.float64) + 0.5
        bins = torch.arange(200, dtype=torch.float64)
        self.cosine = (torch.cos(math.pi / 200 * bins[:, None] * samples) * math.sqrt(2 / 200)).float()
        self.cosine[0] /= math.sqrt(2)
        freq = bins * self.n / 2
        low = freq.long()
        frac = (freq - low).float()
        response = (1 - frac) * spectrum[:, low].square() + frac * spectrum[:, low + 1].square()
        scales = envelope.reshape(self.k, self.n, 200).square().mean(dim=-1).sqrt().T
        scales = scales[:, None, :] * response.sqrt().T / self.noise
        precision = gram[:, None] * scales.unsqueeze(-1) * scales.unsqueeze(-2)
        precision.diagonal(dim1=-2, dim2=-1).add_(1)
        self.metric = torch.cholesky_inverse(torch.linalg.cholesky(precision)).float()

    def synthesize(self, q):
        filtered = torch.fft.irfft(torch.fft.rfft(q) * self.spectrum, n=self.t)
        return (self.field @ (self.envelope * filtered)).reshape(19, self.n, 200)

    def transpose(self, values):
        mixed = self.envelope * (self.field.T @ values.reshape(19, self.t))
        return torch.fft.irfft(torch.fft.rfft(mixed) * self.spectrum, n=self.t)

    def visible_precision(self, values):
        visible = values.masked_fill(self.missing, 0)
        return (visible + visible.sum(dim=0) / self.count).masked_fill(self.missing, 0)

    def normal(self, q):
        return q + self.transpose(self.visible_precision(self.synthesize(q) / self.noise)) / self.noise

    def precondition(self, q):
        transformed = q.reshape(self.k, self.n, 200).permute(1, 2, 0)
        transformed = self.cosine @ transformed
        transformed = (self.metric @ transformed.unsqueeze(-1)).squeeze(-1)
        return (self.cosine.T @ transformed).permute(2, 0, 1).reshape(self.k, self.t)

    def initial_sources(self):
        rhs = self.transpose(self.visible_precision(self.raw / self.noise)) / self.noise
        q = torch.zeros_like(rhs)
        residual = rhs.clone()
        preconditioned = self.precondition(residual)
        direction = preconditioned.clone()
        norm = (residual * preconditioned).sum()
        target = max(norm.item() * 1e-12, 1e-10)
        for _ in range(350):
            if norm.item() <= target:
                break
            product = self.normal(direction)
            step = norm / (direction * product).sum()
            q.add_(direction * step)
            residual.sub_(product * step)
            preconditioned = self.precondition(residual)
            new_norm = (residual * preconditioned).sum()
            direction = preconditioned + (new_norm / norm) * direction
            norm = new_norm
        return q

    def missing_contrast(self, values):
        values = values.masked_fill(~self.missing, 0)
        return (values - values.sum(dim=0) / self.count).masked_fill(~self.missing, 0)

    def complete(self, sources, sensor):
        values = self.missing_contrast(sources + self.noise * sensor) + self.offset
        return torch.where(self.missing, values, self.raw).unsqueeze(0)

    def bounded(self, restored):
        missing = restored[0].masked_fill(~self.missing, 0)
        if missing.abs().max() > 1:
            # Euclidean projection onto the box with the required missing sum.
            lo = (missing - 1).amin(dim=0)
            hi = (missing + 1).amax(dim=0)
            for _ in range(28):
                shift = (lo + hi) / 2
                trial = (missing - shift).clamp(-1, 1).masked_fill(~self.missing, 0)
                above = trial.sum(dim=0) > self.offset * self.count
                lo = torch.where(above, shift, lo)
                hi = torch.where(above, hi, shift)
            missing = (missing - (lo + hi) / 2).clamp(-1, 1)
        return torch.where(self.missing, missing, self.raw).unsqueeze(0)


def minimize(objective, x, precondition, evaluations):
    """Limited-memory BFGS with a fixed positive definite base metric."""
    value, backward = objective(x)
    gradient = backward()
    history = []
    metric_scale = 1.
    initial_step = 1.
    evaluations -= 1
    while evaluations > 0:
        direction = gradient
        coefficients = []
        for displacement, change, inverse_curvature in reversed(history):
            alpha = inverse_curvature * torch.dot(displacement, direction)
            coefficients.append(alpha)
            direction = direction - alpha * change
        direction = metric_scale * precondition(direction)
        for (displacement, change, inverse_curvature), alpha in zip(history, reversed(coefficients)):
            beta = inverse_curvature * torch.dot(change, direction)
            direction = direction + (alpha - beta) * displacement

        descent = torch.dot(gradient, direction).item()
        if descent < 1e-7:
            break
        step = initial_step
        for _ in range(min(20, evaluations)):
            evaluations -= 1
            candidate = x - step * direction
            new_value, backward = objective(candidate)
            if new_value <= value - 1e-4 * step * descent:
                break
            step *= 0.5
        else:
            break
        new_gradient = backward()
        displacement = candidate - x
        change = new_gradient - gradient
        curvature = torch.dot(displacement, change).item()
        if curvature > 1e-10:
            metric_curvature = torch.dot(change, precondition(change)).item()
            metric_scale = min(1., max(1e-8, curvature / max(metric_curvature, 1e-30)))
            history.append((displacement, change, 1 / curvature))
            if len(history) > 14:
                history.pop(0)
        initial_step = min(1., step * 1.5)
        x, value, gradient = candidate, new_value, new_gradient
    return x


@torch.inference_mode(False)
@torch.no_grad()
def recover(model, raw, lost, field, spectrum, envelope, floor, packet, sigma):
    if (lost.sum(dim=1) == 1).all():
        restored = torch.where(lost.unsqueeze(-1), -raw.sum(dim=1, keepdim=True).clamp(-1, 1), raw)
        return restored, model(restored)[..., :16].contiguous()

    prior = RecordingPrior(raw, lost, field, spectrum, envelope, floor)
    origin = prior.initial_sources()
    anchored = prior.synthesize(origin)
    residual = prior.transpose(prior.visible_precision((anchored - prior.raw) / prior.noise)) / prior.noise + origin
    source_size = origin.numel()
    x = raw.new_zeros(source_size + raw.numel())

    def unpack(vector):
        return vector[:source_size].view_as(origin), vector[source_size:].view_as(prior.raw)

    def precondition(vector):
        q, z = unpack(vector)
        return torch.cat((prior.precondition(q).flatten(), z.flatten()))

    def waveform(vector):
        q, z = unpack(vector)
        return prior.complete(anchored + prior.synthesize(q), z)

    initial_error = (model(waveform(x))[..., :16] - packet).abs()
    scale = max(sigma, initial_error.median().item() / 0.67449)

    # Longer records cost more per pass. Keep a fixed upper bound on the
    # number of patch positions evaluated, including backtracking trials.
    evaluations = min(450, 2400 // prior.n + 40)
    stages = []
    if scale > 1.4 * sigma:
        stages.append((scale, evaluations // 7))
    if scale > 3 * sigma:
        stages.append((0.45 * scale, evaluations // 5))
    stages.append((sigma, evaluations - sum(budget for _, budget in stages)))
    for noise, budget in stages:
        def objective(vector):
            q, z = unpack(vector)
            signal = prior.synthesize(q)
            observed = signal / prior.noise
            precision = prior.visible_precision(observed)
            regularization = 0.5 * (q.square().sum() + z.square().sum()
                                    + (observed * precision).sum()) + (q * residual).sum()
            with torch.enable_grad():
                restored = prior.complete(anchored + signal, z).requires_grad_()
                error = (model(restored)[..., :16].double() - packet) / noise
                # A quadratic center with bounded influence on large errors.
                loss = (8 * torch.log1p(error.square() / 16)).sum()

            def backward():
                gradient, = torch.autograd.grad(loss, restored)
                contrast = prior.missing_contrast(gradient[0])
                dq = q + residual + prior.transpose(precision) / prior.noise + prior.transpose(contrast)
                dz = z + prior.noise * contrast
                return torch.cat((dq.flatten(), dz.flatten()))

            return (regularization + loss).item(), backward

        x = minimize(objective, x, precondition, budget)

    restored = prior.bounded(waveform(x))
    return restored, model(restored)[..., :16].contiguous()
