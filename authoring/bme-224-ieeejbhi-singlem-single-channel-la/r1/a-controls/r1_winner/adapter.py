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
        """Encode each trace into at most 164 quantized cosine coefficients."""
        from scipy.fft import dct
        from scipy.signal import butter, sosfreqz
        from threadpoolctl import threadpool_limits

        with threadpool_limits(limits=2), torch.inference_mode(False), torch.no_grad():
            traces = x.cpu().numpy().astype(np.float64)
            frequencies = np.linspace(0, 64, 513)
            conditioning = butter(4, [0.5, 50], btype="bandpass", fs=128, output="sos")
            _, response = sosfreqz(conditioning, worN=frequencies, fs=128)
            bands = np.abs(response) ** 2  # Forward-backward amplitude response.
            for row in traces:
                _remove_offsets(row, frequencies, bands)

            size = traces.shape[1]
            basis = dct(np.eye(size), type=2, norm="ortho", axis=-1).T
            # Gram matrix for the rectangular-window low-band metric.
            low = np.fft.rfft(basis, norm="ortho", axis=-1)[:, :48]
            low_gram = low[:, :1].real @ low[:, :1].real.T
            low_gram += 2 * (low[:, 1:].real @ low[:, 1:].real.T
                             + low[:, 1:].imag @ low[:, 1:].imag.T)
            low_gram = torch.as_tensor(low_gram, dtype=torch.float32, device=x.device)
            basis = torch.as_tensor(basis, dtype=torch.float32, device=x.device)
            coefficients = torch.as_tensor(
                dct(traces, norm="ortho"), dtype=torch.float32, device=x.device
            )
            target = torch.as_tensor(traces, dtype=torch.float32, device=x.device)
            packets = [
                _fit_packet(self.model, part, coefs, basis, low_gram)
                for part, coefs in zip(target.split(32), coefficients.split(32))
            ]
            return torch.cat(packets)


def _remove_offsets(row, frequencies, bands):
    """Match paired edges in a band where the acquisition filter suppresses EEG."""
    from scipy.ndimage import median_filter
    from scipy.signal import firwin2

    scale = np.median(np.abs(np.diff(row, n=2))) * 1.6
    readout_noise = 0.035
    radius = 48
    ramp = np.clip((frequencies - 20) / 12, 0, 1)
    whiten = ramp * readout_noise / np.hypot(readout_noise, scale * bands)
    split = np.clip((frequencies - 56) / 3, 0, 1) * (np.pi / 2)
    responses = (whiten * np.cos(split), whiten * np.sin(split))
    starts = np.arange(28, row.size - 28)
    lengths = np.arange(1, 25)
    ends = lengths[:, None] + starts
    valid = ends <= row.size - 28
    interval_min = np.minimum.accumulate(row[starts + np.arange(24)[:, None]], axis=0)
    interval_max = np.maximum.accumulate(row[starts + np.arange(24)[:, None]], axis=0)
    lower_code = np.maximum(-3, np.ceil((interval_max - 100.00002) / 16))
    upper_code = np.minimum(3, np.floor((interval_min + 100.00002) / 16))
    valid &= lower_code <= upper_code
    energy = np.zeros(ends.shape)
    filters = []
    padded = np.pad(row, radius, mode="reflect")
    for response in responses:
        taps = firwin2(2 * radius + 1, frequencies, response, fs=128)
        filtered = np.convolve(padded, taps, mode="valid")
        local_noise = 1.55 * median_filter(np.abs(filtered), size=67, mode="nearest")
        sigma = np.maximum(0.033, local_noise)
        weight = sigma ** -2
        # Reflected fault templates can enter the outer 20 filter outputs.
        weight[:21] = weight[-21:] = 0
        templates = [np.convolve(taps, np.ones(length)) for length in lengths]
        for i, template in enumerate(templates):
            energy[i] += np.correlate(
                np.pad(weight, (radius, radius + lengths[-1] - 1)),
                template ** 2, mode="valid",
            )[starts]
        filters.append((taps, filtered, weight, templates))
    runs = []

    def choose(allowed):
        edges = sum(np.convolve(filtered * weight, taps, mode="same")
                    for taps, filtered, weight, _ in filters)
        integral = np.r_[0.0, np.cumsum(edges)]
        correlation = integral[ends] - integral[starts]
        amplitude = 16 * np.clip(np.rint(correlation / (16 * energy)), lower_code, upper_code)
        score = 2 * correlation * amplitude - energy * amplitude ** 2
        score[~allowed | (score < 0.60 * energy * amplitude ** 2)] = -np.inf
        i, j = np.unravel_index(score.argmax(), score.shape)
        return (i, starts[j], amplitude[i, j]), score[i, j]

    def apply(run, sign):
        index, start, amplitude = run
        left = start - radius
        for _, filtered, _, templates in filters:
            template = templates[index]
            right = left + template.size
            filtered[max(left, 0):min(right, row.size)] += (
                sign * amplitude * template[max(-left, 0):template.size - max(right - row.size, 0)]
            )

    def allowed_runs():
        allowed = valid.copy()
        for index, start, _ in runs:
            end = start + lengths[index]
            allowed &= (ends <= start - 28) | (starts >= end + 28)
        return allowed

    for _ in range(2):
        while len(runs) < 6:
            run, score = choose(allowed_runs())
            if score < 18:
                break
            runs.append(run)
            apply(run, -1)

        # Revisit each pair of edges after removing the other detected offsets.
        for original in tuple(runs):
            runs.remove(original)
            apply(original, 1)
            run, score = choose(allowed_runs())
            if score >= 18:
                apply(run, -1)
                runs.append(run)
    for index, start, amplitude in runs:
        row[start:start + lengths[index]] -= amplitude


def _feature_jacobian(model, signal, basis):
    """Differentiate both clients' coordinates from one encoder evaluation."""
    with torch.enable_grad():
        signal = signal.detach().requires_grad_(True)
        output = model.receive(signal).flatten(1)
        gradients = []
        cotangents = torch.eye(output.shape[1], dtype=output.dtype, device=output.device)
        groups = cotangents.split(8)
        for i, group in enumerate(groups):
            gradient, = torch.autograd.grad(
                output, signal, group[:, None, :].expand(-1, signal.shape[0], -1),
                retain_graph=i + 1 < len(groups), is_grads_batched=True,
            )
            gradients.append(gradient)
    jacobian = torch.cat(gradients).transpose(0, 1)
    return output.detach(), jacobian @ basis.transpose(0, 1)


def _prune(inverse, values, capacity):
    """Remove coefficients by their cost after refitting all retained amplitudes."""
    batch, size = values.shape
    rows = torch.arange(batch, device=values.device)
    mask = torch.ones_like(values, dtype=torch.bool)
    for _ in range(size - capacity):
        variance = inverse.diagonal(dim1=1, dim2=2).clamp_min(1e-10)
        cost = (values.square() / variance).masked_fill(~mask, torch.inf)
        index = cost.argmin(1)
        # Conditioning on a zero coefficient gives a rank-one downdate.
        column = inverse[rows, :, index]
        pivot = variance[rows, index]
        direction = column / pivot[:, None]
        values = values - direction * values[rows, index, None]
        inverse.baddbmm_(direction.unsqueeze(2), column.unsqueeze(1), alpha=-1)
        mask[rows, index] = False
    return mask.int().topk(capacity, dim=1).indices, values


def _fit_packet(model, target, coefs, basis, low_gram):
    floor = coefs.square().sort(dim=1).values[:, :300].sum(1).clamp_min(0.002)
    desired, derivatives = _feature_jacobian(model, target, basis)
    best = torch.full_like(floor, torch.inf)
    packet = torch.zeros_like(coefs, dtype=torch.int16)

    # Compare waveform and feature trade-offs after quantization. A fit with
    # headroom on every metric can skip the remaining searches. With all
    # searches enabled, the initial target and fits total 332 views per row.
    settings = (
        (0.055, 8.0, 1.25, 11),
        (0.025, 5.0, 0.75, 8),
        (0.040, 6.5, 0.95, 9),
        (0.165, 15.0, 2.7, 11),
        (0.037, 6.5, 1.25, 7),
    )
    remaining = torch.arange(target.shape[0], device=target.device)
    for option, (feature_weight, low_weight, local_weight, iterations) in enumerate(settings):
        if remaining.numel() == 0:
            break
        candidate = _fit_support(
            model, target[remaining], coefs[remaining], basis, low_gram,
            floor[remaining], desired[remaining], derivatives[remaining],
            feature_weight, low_weight, local_weight, iterations,
            packet[remaining] if option == len(settings) - 1 else None,
        )
        wave = (candidate.float() / 128) @ basis
        error = wave - target[remaining]
        spectrum = torch.fft.rfft(error, norm="ortho").abs().square()
        waveform = error.square().sum(1) / floor[remaining]
        slow = (spectrum[:, 0] + 2 * spectrum[:, 1:48].sum(1)) / floor[remaining]
        fast = 2 * spectrum[:, 48:182].sum(1) / floor[remaining]
        local = (464 / 32) * error.square().unfold(1, 32, 1).sum(2).amax(1) / floor[remaining]
        differences = model.receive(wave) - desired[remaining].reshape(-1, 2, 4, 16)
        feature = differences.square().mean((2, 3))
        cost = waveform + 0.025 * local + 0.025 * fast
        cost += 1.45 * (slow / 0.102 ** 2 - 1.0).clamp_min(0)
        cost += 0.75 * (feature / 0.000104 ** 2 - 1.0).clamp_min(0).sum(1)
        cost += 0.75 * (local - 1.77 ** 2).clamp_min(0)
        cost += 0.8 * (fast - 1.38 ** 2).clamp_min(0)
        better = cost < best[remaining]
        packet[remaining] = torch.where(better[:, None], candidate, packet[remaining])
        best[remaining] = torch.minimum(best[remaining], cost)
        done = ((waveform <= 1 + 0.52 ** 2) & (slow <= 0.09 ** 2) & (fast <= 1.30 ** 2)
                & (local <= 1.65 ** 2) & (feature.amax(1) <= 0.000092 ** 2))
        remaining = remaining[~done]
    return packet


def _fit_support(model, target, coefs, basis, low_gram, floor, desired, derivatives,
                 feature_weight, low_weight, local_strength, iterations, fixed_packet):
    size = coefs.shape[1]
    capacity = 164
    feature_scale = (floor * (feature_weight / (128 * 0.00011 ** 2))).sqrt()[:, None]
    eye = torch.eye(size, device=target.device)
    physical = eye + low_weight * low_gram

    def product(matrix, vector):
        return torch.bmm(matrix, vector.unsqueeze(2)).squeeze(2)

    def features(signal):
        return model.receive(signal.contiguous()).flatten(1)

    if fixed_packet is None:
        jacobian = (derivatives * feature_scale[:, :, None]).double()
        hessian = physical.double() + jacobian.transpose(1, 2) @ jacobian
        inverse = torch.linalg.solve_ex(hessian, eye.double().expand(coefs.shape[0], -1, -1))
        inverse = inverse.result.float()
        selected, initial = _prune(inverse, coefs, capacity)
        del inverse, hessian
        values = initial.gather(1, selected).clamp(-256, 255.9921875)
    else:
        selected = (fixed_packet != 0).int().topk(capacity, dim=1).indices
        values = fixed_packet.gather(1, selected).float() / 128

    def reconstruct(values):
        return torch.bmm(values.unsqueeze(1), basis[selected]).squeeze(1)

    local_weight = torch.zeros_like(target)
    window_kernel = torch.ones((1, 1, 32), device=target.device)
    low_rhs = coefs + low_weight * (coefs @ low_gram)
    for iteration in range(iterations):
        signal = reconstruct(values)
        error = signal - target
        refresh = iteration in ((0, 4, 7) if iterations == 11 else (0, 4))
        if refresh:
            output, derivatives = _feature_jacobian(model, signal, basis)
            full_jacobian = (derivatives * feature_scale[:, :, None]).double()
        else:
            output = updated_output
        if fixed_packet is not None:
            # Adjust the feature penalty toward the allowable error for each client.
            client_mse = (output - desired).reshape(-1, 2, 64).square().mean(2)
            factor = (client_mse / 0.000101 ** 2).clamp(0.35, 3.5).pow(0.35)
            factor = factor.repeat_interleave(64, dim=1)
            feature_scale = feature_scale * factor
            if refresh:
                jacobian = full_jacobian.gather(2, selected[:, None, :].expand(-1, desired.shape[1], -1))
            jacobian = jacobian * factor[:, :, None]
        residual = (output - desired) * feature_scale

        local = error.square().unfold(1, 32, 1).sum(2)
        windows = torch.softmax(local / (floor / 44)[:, None], dim=1)
        weights = local_strength * torch.nn.functional.conv_transpose1d(
            windows[:, None], window_kernel
        ).squeeze(1)
        local_weight = 0.65 * local_weight + 0.35 * weights

        def cost(wave, rep):
            err = wave - target
            coefficients = err @ basis.T
            loss = err.square().sum(1) + low_weight * ((coefficients @ low_gram) * coefficients).sum(1)
            loss += (err.square() * local_weight).sum(1)
            return loss + ((rep - desired) * feature_scale).square().sum(1)

        if refresh and fixed_packet is None:
            weighted_basis = basis * local_weight[:, None, :]
            matrix = (eye + low_weight * low_gram + weighted_basis @ basis.T).double()
            matrix += full_jacobian.transpose(1, 2) @ full_jacobian
            rhs = low_rhs + product(weighted_basis, target)
            current = torch.zeros_like(coefs).scatter(1, selected, values)
            rhs = rhs + product(full_jacobian.transpose(1, 2),
                                product(full_jacobian, current.double()) - residual.double())
            candidate_indices, candidate = _exchange(matrix, rhs, selected, 10)
            candidate = candidate.float().clamp(-256, 255.9921875)
            wave = torch.bmm(candidate.unsqueeze(1), basis[candidate_indices]).squeeze(1)
            rep = features(wave)
            better = cost(wave, rep) < cost(signal, output)
            selected = torch.where(better[:, None], candidate_indices, selected)
            values = torch.where(better[:, None], candidate, values)
            signal = torch.where(better[:, None], wave, signal)
            output = torch.where(better[:, None], rep, output)
            residual = (output - desired) * feature_scale
            jacobian = full_jacobian.gather(2, selected[:, None, :].expand(-1, desired.shape[1], -1))

        atoms = basis[selected]
        low_matrix = low_gram[selected[:, :, None], selected[:, None, :]]
        physical = torch.eye(capacity, device=target.device) + low_weight * low_matrix
        base_rhs = low_rhs.gather(1, selected)
        weighted_atoms = atoms * local_weight[:, None, :]
        hessian = physical.double() + (weighted_atoms @ atoms.transpose(1, 2)).double()
        gradient = product(hessian, values.double()) - (base_rhs + product(weighted_atoms, target))
        jt = jacobian.transpose(1, 2)
        hessian = hessian + jt @ jacobian
        gradient = gradient + product(jt, residual.double())
        direction = torch.linalg.solve_ex(hessian, -gradient).result.float()
        proposal = (values + direction).clamp(-256, 255.9921875)

        best = cost(signal, output)
        update = values
        updated_output = output
        for fraction in (1., 0.5, 0.25):
            candidate = values.lerp(proposal, fraction)
            wave = reconstruct(candidate)
            candidate_output = features(wave)
            candidate_cost = cost(wave, candidate_output)
            better = candidate_cost < best
            update = torch.where(better[:, None], candidate, update)
            updated_output = torch.where(better[:, None], candidate_output, updated_output)
            best = torch.minimum(best, candidate_cost)
        # Keep the local Jacobian consistent with the measured feature change.
        delta = (update - values).double()
        fitted = (updated_output - output) * feature_scale
        mismatch = fitted - product(jacobian, delta)
        jacobian = jacobian + mismatch[:, :, None] * (
            delta / delta.square().sum(1, keepdim=True).clamp_min(1e-10)
        )[:, None, :]
        values = update

    quantized = (values * 128).round().clamp(-32768, 32767)
    decoded = torch.bmm((quantized.double() / 128).unsqueeze(1), basis[selected].double())
    maximum = decoded.abs().squeeze(1).amax(1, keepdim=True)
    # Leave headroom for changes in cancellation when the codes are truncated.
    scale = 99.8 / maximum.clamp_min(99.8)
    quantized = torch.where(maximum > 99.999, (quantized * scale).trunc(), quantized)
    return torch.zeros_like(coefs, dtype=torch.int16).scatter(1, selected, quantized.to(torch.int16))


def _exchange(matrix, rhs, selected, count):
    """Refit after dropping weak slots and adding back the best conditional gains."""
    batch, size = rhs.shape
    rows = torch.arange(batch, device=rhs.device)
    row_grid = rows[:, None, None]

    def submatrix(indices):
        return matrix[row_grid, indices[:, :, None], indices[:, None, :]]

    system = submatrix(selected)
    inverse = torch.linalg.inv_ex(system).inverse
    current = (inverse @ rhs.gather(1, selected).unsqueeze(2)).squeeze(2)
    retained, _ = _prune(inverse, current, selected.shape[1] - count)
    retained = selected.gather(1, retained)
    columns = matrix.gather(2, retained[:, None, :].expand(-1, size, -1))
    reduced_rhs = rhs.gather(1, retained).unsqueeze(2)
    fitted = torch.linalg.solve_ex(
        submatrix(retained), torch.cat((reduced_rhs, columns.transpose(1, 2)), dim=2)
    ).result
    gradient = (columns @ fitted[:, :, :1]).squeeze(2) - rhs
    conditional = matrix - columns @ fitted[:, :, 1:]
    occupied = torch.zeros_like(rhs, dtype=torch.bool).scatter_(1, retained, True)
    added = []
    for _ in range(count):
        variance = conditional.diagonal(dim1=1, dim2=2).clamp_min(1e-10)
        benefit = (gradient.square() / variance).masked_fill(occupied, -torch.inf)
        index = benefit.argmax(1)
        column = conditional[rows, :, index]
        direction = column / variance[rows, index, None]
        gradient = gradient - direction * gradient[rows, index, None]
        conditional.baddbmm_(direction.unsqueeze(2), column.unsqueeze(1), alpha=-1)
        occupied[rows, index] = True
        added.append(index)
    indices = torch.cat((retained, torch.stack(added, dim=1)), dim=1)
    values = torch.linalg.solve_ex(submatrix(indices), rhs.gather(1, indices)).result
    return indices, values
