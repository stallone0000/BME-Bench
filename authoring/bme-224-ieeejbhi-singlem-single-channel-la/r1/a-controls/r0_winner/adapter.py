import numpy as np
import torch
from model import Config, EEGEncoder


class Adapter:
    def __init__(self):
        self.device = torch.device("cuda")
        config = Config()
        config.mask_prob = 0.
        self.token_len = config.token_len
        self.max_seq_len = config.max_seq_len
        model = EEGEncoder(config)
        weights = torch.from_numpy(np.fromfile("weights.bin", dtype="<f4"))
        with torch.no_grad():
            offset = 0
            for param in model.state_dict().values():
                n = param.numel()
                param.copy_(weights[offset:offset+n].view_as(param))
                offset += n
            assert offset == weights.numel()
        self.model = model.to(self.device).eval().requires_grad_(False)

    def _tokenize(self, x: np.ndarray) -> np.ndarray:
        """Convert ``[trials, channels, samples]`` into overlapping tokens."""
        if x.ndim != 3:
            raise ValueError(
                f"EEG input must have shape [trials, channels, samples], got {x.shape}"
            )
        if x.shape[-1] < self.token_len:
            raise ValueError(
                f"EEG input has {x.shape[-1]} samples; at least {self.token_len} are required"
            )
        starts = range(0, x.shape[-1] - self.token_len + 1, 96)
        tokens = np.stack(
            [x[:, :, start:start + self.token_len] for start in starts],
            axis=2,
        )
        if tokens.shape[2] > self.max_seq_len:
            raise ValueError(
                f"EEG input produces {tokens.shape[2]} tokens; maximum is {self.max_seq_len}"
            )
        return tokens

    def extract(self, x: np.ndarray, batch_size: int) -> np.ndarray:
        """Return frozen features shaped ``[trials, channels, tokens, 16]``."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        if not np.isfinite(x).all():
            raise ValueError("EEG input contains non-finite values")
        tokens = self._tokenize(x.astype(np.float32, copy=False))
        channel_features = []
        with torch.no_grad():
            for ch in range(tokens.shape[1]):
                parts = []
                ch_tokens = tokens[:, ch, :, :]
                for i in range(0, len(ch_tokens), batch_size):
                    batch = ch_tokens[i:i + batch_size]
                    xb = torch.from_numpy(np.ascontiguousarray(batch)).to(self.device)
                    feats, _, _ = self.model(xb)
                    parts.append(feats.cpu().numpy())
                channel_features.append(np.concatenate(parts, axis=0))
        return np.transpose(np.stack(channel_features, axis=0), (1, 0, 2, 3)).astype(np.float32, copy=False)

    def pack(self, x):
        """Fit one shared sparse cosine packet to each offline trace."""
        length = x.shape[-1]
        samples = torch.arange(length, device=x.device, dtype=torch.float64)
        angles = (torch.pi / length) * samples[:, None] * (samples[None, :] + 0.5)
        basis = torch.cos(angles) * (2 / length)**0.5
        basis[0] *= 0.5**0.5
        return torch.cat([
            _fit_packet(self.model, rows, basis)
            for rows in x.split(8)
        ])


_PACKET_SLOTS = 164
_CODE_SCALE = 128
_MIN_AMPLITUDE = -32768 / _CODE_SCALE
_MAX_AMPLITUDE = 32767 / _CODE_SCALE


@torch.no_grad()
def _fit_packet(model, x, basis):
    target = model.receive(x)
    coefficients = x.double() @ basis.T
    power, order = coefficients.square().sort(dim=-1, descending=True)
    floor = power[:, _PACKET_SLOTS:].sum(dim=-1, keepdim=True).clamp_min(1e-24)
    indices = order[:, :_PACKET_SLOTS]
    scale = floor.sqrt()
    target = target.flatten(1).double()
    jacobian = _probe(model, x, basis.expand(x.shape[0], -1, -1), target, 0.55, central=True)
    jacobian *= scale[:, :, None] * (1000 / 128**0.5)
    gram = jacobian @ jacobian.mT
    encodable = coefficients.clamp(_MIN_AMPLITUDE, _MAX_AMPLITUDE)
    fixed = encodable != coefficients
    clipped = torch.where(fixed, encodable, 0)
    relative = (coefficients - clipped) / scale
    clipping_cost = torch.where(fixed, relative.square(), 0).sum(dim=1, keepdim=True)
    excess_threshold = torch.maximum(torch.full_like(floor, 0.47), clipping_cost + 0.25)
    baseline_indices = indices.clone()
    for weight, rounds in ((8, 55), (48, 35)):
        metric = weight * gram
        metric.diagonal(dim1=-2, dim2=-1).add_(1)
        indices, amps = _select(metric, metric @ relative[:, :, None], indices, fixed, rounds)

    # The full residual also bounds its energy in the fast frequency band.
    def score(packet):
        y = packet @ basis
        features = model.receive(y.float()).flatten(1).double()
        excess = ((packet - coefficients).square().sum(dim=1, keepdim=True) / floor - 1).clamp_min(0)
        error = (features - target).reshape(-1, 2, 64).square().mean(2) * 1e6
        return y, features, excess, error

    def merit(wave, feature):
        return (wave + 8 * (wave - excess_threshold).clamp_min(0).square()
                + 28 * feature.mean(dim=1, keepdim=True)
                + 8 * feature.amax(dim=1, keepdim=True))

    amplitudes = amps * scale + clipped.gather(1, indices)
    amplitudes = _refine(model, x, target, floor, coefficients.gather(1, indices),
                         basis[indices], amplitudes, excess_threshold)
    packet = torch.zeros_like(coefficients).scatter_(1, indices, amplitudes)
    best_indices = indices
    for stage in range(2):
        y, features, excess, error = score(packet)
        hard = ((excess > 0.49) | (error.amax(1, keepdim=True) > 0.115**2)).flatten()
        if not hard.any():
            break

        # Relinearize after reconstruction, where clipping and nonlinear feature
        # changes are already reflected in the residual.
        current = packet[hard]
        step_scale = scale[hard]
        factor = (1000 / 128**0.5)
        response = _probe(model, y[hard], basis.expand(current.shape[0], -1, -1),
                          features[hard], 0.45, central=True)
        response *= step_scale[:, :, None] * factor
        error_vector = (features[hard] - target[hard]) * factor
        normalized = current / step_scale
        weight = (38 / (1 + 8 * (excess[hard] - excess_threshold[hard]).clamp_min(0))).clamp_min(10)
        metric = weight[:, :, None] * (response @ response.mT)
        metric.diagonal(dim1=-2, dim2=-1).add_(1)
        intercept = response.mT @ normalized[:, :, None] - error_vector[:, :, None]
        rhs = (coefficients[hard] / step_scale)[:, :, None]
        rhs = rhs + weight[:, :, None] * (response @ intercept)
        rhs = rhs - metric @ (clipped[hard] / step_scale)[:, :, None]

        support = best_indices[hard]
        if stage == 1:
            # A second initialization offers different exchanges when the first
            # support has reached a local minimum.
            importance = relative[hard].square() * metric.diagonal(dim1=-2, dim2=-1).sqrt()
            importance.masked_fill_(fixed[hard], float("inf"))
            support = importance.topk(_PACKET_SLOTS, dim=1).indices
        support, amplitudes = _select(metric, rhs, support, fixed[hard], 65)
        amplitudes = amplitudes * step_scale + clipped[hard].gather(1, support)
        atoms = basis[support]
        amplitudes = _refine(model, x[hard], target[hard], floor[hard],
                             coefficients[hard].gather(1, support), atoms, amplitudes, excess_threshold[hard])
        candidate = packet.clone()
        candidate[hard] = torch.zeros_like(current).scatter_(1, support, amplitudes)
        _, _, candidate_excess, candidate_error = score(candidate)

        better = merit(candidate_excess, candidate_error) < merit(excess, error)
        packet = torch.where(better, candidate, packet)
        best_indices[hard] = torch.where(better[hard], support, best_indices[hard])
    baseline_codes = _bounded_codes(coefficients.gather(1, baseline_indices), basis[baseline_indices])
    baseline = torch.zeros_like(packet).scatter_(1, baseline_indices, baseline_codes / _CODE_SCALE)
    _, _, wave, feature = score(packet)
    _, _, baseline_wave, baseline_feature = score(baseline)
    best = torch.where(merit(baseline_wave, baseline_feature) < merit(wave, feature), baseline, packet)
    return (best * _CODE_SCALE).to(torch.int16)


def _probe(model, x, atoms, features, delta, central=False):
    """Estimate receiver derivatives along the cosine atoms by finite differences."""
    def read(shift):
        probes = (x[:, None, :] + shift * atoms).flatten(0, 1).float()
        return torch.cat([
            model.receive(part).flatten(1) for part in probes.split(512)
        ]).reshape(x.shape[0], atoms.shape[1], -1).double()

    if central:
        return (read(delta) - read(-delta)) / (2 * delta)
    return (read(delta) - features[:, None, :]) / delta


def _select(metric, rhs, indices, fixed, rounds):
    """Refit a quadratic model and find the best single support exchange."""
    width = indices.shape[1]
    size = metric.shape[1]
    for iteration in range(rounds + 1):
        free = ~fixed.gather(1, indices)
        cross = metric.gather(2, indices[:, None, :].expand(-1, size, -1)) * free[:, None, :]
        block = cross.gather(1, indices[:, :, None].expand(-1, -1, width))
        block = block * free[:, :, None] + torch.diag_embed((~free).to(metric.dtype))
        inverse = torch.cholesky_inverse(torch.linalg.cholesky_ex(block).L)
        amps = (inverse @ rhs.gather(1, indices[:, :, None])).squeeze(-1) * free
        if iteration == rounds:
            break

        residual = (cross @ amps[:, :, None] - rhs).squeeze(-1)
        effects = cross @ inverse
        diagonal = inverse.diagonal(dim1=-2, dim2=-1)
        schur = (metric.diagonal(dim1=-2, dim2=-1) - (effects * cross).sum(2)).clamp_min(1e-9)

        # The Schur complement accounts for refitting the other retained atoms.
        deletion = amps.square() / diagonal
        gradient = residual[:, :, None] - effects * (amps / diagonal)[:, None, :]
        curvature = schur[:, :, None] + effects.square() / diagonal[:, None, :]
        change = deletion[:, None, :] - gradient.square() / curvature
        change.masked_fill_(~free[:, None, :] | fixed[:, :, None], float("inf"))
        change.scatter_(1, indices[:, :, None].expand(-1, -1, width), float("inf"))
        best, location = change.flatten(1).min(dim=1, keepdim=True)
        if (best >= -1e-8).all():
            break
        slot = location % width
        indices.scatter_(1, slot, torch.where(best < -1e-8, location // width, indices.gather(1, slot)))
    return indices, amps


def _refine(model, x, target, floor, selected, atoms, amps, excess_threshold):
    """Polish the selected amplitudes against the nonlinear receiver."""
    amps = amps.clamp(_MIN_AMPLITUDE, _MAX_AMPLITUDE)
    scale = floor.sqrt()
    identity = torch.eye(amps.shape[1], device=x.device, dtype=torch.float64)
    feature_weight = 28 * 1e6 / 128
    damping = torch.full_like(floor, 0.05)

    def evaluate(c):
        y = (c[:, None, :] @ atoms).squeeze(1)
        features = model.receive(y.float()).flatten(1).double()
        error = features - target
        excess = (y - x).square().sum(dim=1, keepdim=True) / floor - 1
        overflow = y - y.clamp(-99.94, 99.94)
        loss = (excess + 8 * (excess - excess_threshold).clamp_min(0).square()
                + feature_weight * error.square().sum(dim=1, keepdim=True)
                + 80 * overflow.square().sum(dim=1, keepdim=True) / floor)
        return y, features, error, excess, overflow, loss

    for _ in range(7):
        y, features, error, excess, overflow, loss = evaluate(amps)
        jac = _probe(model, y, atoms, features, 0.45) * scale[:, :, None]
        physical_weight = 1 + 16 * (excess - excess_threshold).clamp_min(0)
        diff = (amps - selected) / scale
        violations = (y.abs() > 99.94).double()
        hessian = feature_weight * (jac @ jac.mT) + physical_weight[:, :, None] * identity
        hessian += 80 * ((atoms * violations[:, None, :]) @ atoms.mT)
        gradient = (feature_weight * (jac @ error[:, :, None]).squeeze(-1)
                    + physical_weight * diff
                    + 80 * (atoms @ overflow[:, :, None]).squeeze(-1) / scale)
        lower_active = (amps <= _MIN_AMPLITUDE) & (gradient > 0)
        upper_active = (amps >= _MAX_AMPLITUDE) & (gradient < 0)
        free = ~(lower_active | upper_active)
        hessian = hessian * free[:, :, None] * free[:, None, :] + torch.diag_embed((~free).double())
        gradient = gradient * free
        accepted = torch.zeros_like(loss, dtype=torch.bool)
        for _ in range(5):
            step = torch.linalg.solve_ex(hessian + damping[:, :, None] * identity, -gradient).result
            trial = (amps + scale * step).clamp(_MIN_AMPLITUDE, _MAX_AMPLITUDE)
            better = evaluate(trial)[-1] < loss
            amps = torch.where(better & ~accepted, trial, amps)
            accepted |= better
            damping = torch.where(accepted, damping, damping * 5)
            if accepted.all():
                break
        damping = torch.where(accepted, damping * 0.4, damping).clamp(1e-3, 1e8)
    return _bounded_codes(amps, atoms) / _CODE_SCALE


def _bounded_codes(amps, atoms):
    amps = amps.clamp(_MIN_AMPLITUDE, _MAX_AMPLITUDE)
    limit = 99.999999
    for _ in range(12):
        codes = (amps * _CODE_SCALE).round()
        decoded = (codes[:, None, :] @ atoms).squeeze(1) / _CODE_SCALE
        peak, sample = decoded.abs().max(dim=1, keepdim=True)
        if (peak <= limit).all():
            return codes

        # Correct the worst sample in the retained cosine subspace.
        direction = atoms.gather(2, sample[:, :, None].expand(-1, amps.shape[1], -1)).squeeze(-1)
        direction = direction * decoded.gather(1, sample).sign()
        lower_active = (amps <= _MIN_AMPLITUDE) & (direction > 0)
        upper_active = (amps >= _MAX_AMPLITUDE) & (direction < 0)
        direction = direction.masked_fill(lower_active | upper_active, 0)
        correction = torch.where(peak > limit, peak - limit + 0.025, 0)
        amps = (amps - correction * direction /
                direction.square().sum(dim=1, keepdim=True).clamp_min(1e-12)).clamp(_MIN_AMPLITUDE, _MAX_AMPLITUDE)

    # The rounding margin gives a bound even when several peaks interact.
    margin = atoms.abs().sum(dim=1).amax(dim=1, keepdim=True) / (2 * _CODE_SCALE)
    peak = (amps[:, None, :] @ atoms).squeeze(1).abs().amax(dim=-1, keepdim=True)
    return (amps * (_CODE_SCALE * (limit - margin) / peak.clamp_min(1)).clamp_max(_CODE_SCALE)).round()
