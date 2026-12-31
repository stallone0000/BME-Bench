from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GaussianInferenceLayer(nn.Module):
    """Diagonal Gaussian inference with either static or content-aware transition."""

    def __init__(
        self,
        d_model: int,
        *,
        transition: Literal["identity", "content_aware"] = "identity",
        num_transition_components: int = 16,
        transition_hidden: Optional[int] = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.transition = str(transition)
        self.num_transition_components = int(num_transition_components)
        self.eps = float(eps)

        self.obs_log_precision = nn.Sequential(nn.LayerNorm(self.d_model), nn.Linear(self.d_model, self.d_model))
        # Start with high observation precision so inference behaves close to identity initially.
        obs_last = self.obs_log_precision[-1]
        if isinstance(obs_last, nn.Linear):
            nn.init.zeros_(obs_last.weight)
            nn.init.constant_(obs_last.bias, 4.0)

        self.prior_mean = nn.Parameter(torch.zeros(self.d_model))
        self.prior_log_precision = nn.Parameter(torch.full((self.d_model,), -4.0))

        self.transition_bank: Optional[nn.Parameter] = None
        self.transition_diag_logits: Optional[nn.Parameter] = None
        self.filter_generator: Optional[nn.Module] = None
        if self.transition == "content_aware":
            if self.num_transition_components <= 0:
                raise ValueError("num_transition_components must be > 0 for content_aware transition.")
            bank = torch.eye(self.d_model).unsqueeze(0).repeat(self.num_transition_components, 1, 1)
            self.transition_bank = nn.Parameter(bank)
            self.transition_diag_logits = nn.Parameter(torch.zeros(self.num_transition_components, self.d_model))

            hidden_dim = int(transition_hidden or self.d_model * 2)
            self.filter_generator = nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, self.num_transition_components),
            )
            fg_last = self.filter_generator[-1]
            if isinstance(fg_last, nn.Linear):
                nn.init.zeros_(fg_last.weight)
                nn.init.zeros_(fg_last.bias)
        elif self.transition != "identity":
            raise ValueError(f"Unsupported transition={self.transition!r}")

    def _predict(self, mean_prev: torch.Tensor, log_precision_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.transition == "identity":
            return mean_prev, log_precision_prev
        if self.transition_bank is None or self.transition_diag_logits is None or self.filter_generator is None:
            raise RuntimeError("content_aware transition is not initialized correctly.")

        weights = torch.softmax(self.filter_generator(mean_prev), dim=-1)  # (B,N)
        transition = torch.einsum("bn,nij->bij", weights, self.transition_bank)  # (B,D,D)
        mean_pred = torch.einsum("bij,bj->bi", transition, mean_prev)  # (B,D)

        diag_scale_bank = F.softplus(self.transition_diag_logits) + 1e-3  # (N,D), positive
        diag_scale = torch.einsum("bn,nd->bd", weights, diag_scale_bank).clamp_min(self.eps)  # (B,D)
        log_precision_pred = log_precision_prev + torch.log(diag_scale)
        return mean_pred, log_precision_pred

    def forward(
        self,
        z_seq: torch.Tensor,
        *,
        remove_mean: Optional[torch.Tensor] = None,
        remove_log_precision: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if z_seq.dim() != 3:
            raise ValueError(f"GaussianInferenceLayer expects z_seq (B,S,D), got {tuple(z_seq.shape)}")
        if z_seq.size(-1) != self.d_model:
            raise ValueError(f"Expected z_seq last dim {self.d_model}, got {z_seq.size(-1)}")
        if remove_mean is not None and remove_mean.shape != z_seq.shape:
            raise ValueError(f"remove_mean shape mismatch: expected {tuple(z_seq.shape)}, got {tuple(remove_mean.shape)}")
        if remove_log_precision is not None and remove_log_precision.shape != z_seq.shape:
            raise ValueError(
                "remove_log_precision shape mismatch: "
                f"expected {tuple(z_seq.shape)}, got {tuple(remove_log_precision.shape)}"
            )

        bsz, steps, _ = z_seq.shape
        device_type = "cuda" if z_seq.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            z = z_seq.float()
            obs_log_precision = self.sensor_precision if hasattr(self, "sensor_precision") else self.obs_log_precision(z).float()  # (B,S,D)
            z_obs = z if remove_mean is None else z - remove_mean.float()

            if remove_log_precision is not None:
                obs_precision = torch.exp(obs_log_precision)
                remove_precision = torch.exp(remove_log_precision.float()).clamp_min(self.eps)
                # Harmonic-mean fusion for counterpart uncertainty.
                obs_precision = (obs_precision * remove_precision) / (obs_precision + remove_precision + self.eps)
                obs_log_precision = torch.log(obs_precision + self.eps)

            mean_prev = self.initial if hasattr(self, "initial") else self.prior_mean.float().unsqueeze(0).expand(bsz, -1)
            log_precision_prev = self.prior_log_precision.float().unsqueeze(0).expand(bsz, -1)

            post_means = []
            post_logs = []
            pred_means = []
            pred_logs = []

            for t in range(steps):
                mean_pred, log_precision_pred = self._predict(mean_prev, log_precision_prev)  # (B,D), (B,D)
                pred_means.append(mean_pred.unsqueeze(1))
                pred_logs.append(log_precision_pred.unsqueeze(1))

                gate_logits = torch.stack([obs_log_precision[:, t, :], log_precision_pred], dim=-1)  # (B,D,2)
                gains = torch.softmax(gate_logits, dim=-1)
                gain_obs = gains[..., 0]
                gain_prev = gains[..., 1]

                mean_post = gain_obs * z_obs[:, t, :] + gain_prev * mean_pred
                log_precision_post = torch.logsumexp(gate_logits, dim=-1)

                post_means.append(mean_post.unsqueeze(1))
                post_logs.append(log_precision_post.unsqueeze(1))
                mean_prev = mean_post
                log_precision_prev = log_precision_post

            posterior_mean = torch.cat(post_means, dim=1)
            posterior_log_precision = torch.cat(post_logs, dim=1)
            predict_mean = torch.cat(pred_means, dim=1)
            predict_log_precision = torch.cat(pred_logs, dim=1)

        return {
            "posterior_mean": posterior_mean.to(dtype=z_seq.dtype),
            "posterior_log_precision": posterior_log_precision.to(dtype=z_seq.dtype),
            "predict_mean": predict_mean.to(dtype=z_seq.dtype),
            "predict_log_precision": predict_log_precision.to(dtype=z_seq.dtype),
            "obs_log_precision": obs_log_precision.to(dtype=z_seq.dtype),
        }


class GaussianBranchDisentangler(nn.Module):
    """Four-layer Gaussian disentangler: static -> dynamic -> static -> dynamic."""

    def __init__(
        self,
        d_model: int,
        *,
        num_transition_components: int = 16,
        transition_hidden: Optional[int] = None,
        remove_gate_init: float = -2.0,
    ) -> None:
        super().__init__()
        self.window_norm = nn.Identity()
        self.layer1_static = GaussianInferenceLayer(d_model, transition="identity")
        self.layer2_dynamic = GaussianInferenceLayer(
            d_model,
            transition="content_aware",
            num_transition_components=num_transition_components,
            transition_hidden=transition_hidden,
        )
        self.layer3_static = GaussianInferenceLayer(d_model, transition="identity")
        self.layer4_dynamic = GaussianInferenceLayer(
            d_model,
            transition="content_aware",
            num_transition_components=num_transition_components,
            transition_hidden=transition_hidden,
        )
        self.remove_gate_12_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))
        self.remove_gate_23_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))
        self.remove_gate_34_logit = nn.Parameter(torch.tensor(float(remove_gate_init)))

    def forward(self, feats: torch.Tensor) -> Dict[str, torch.Tensor]:
        if feats.dim() != 4:
            raise ValueError(f"GaussianBranchDisentangler expects feats (B,C,S,D), got {tuple(feats.shape)}")
        mixed_windows = feats.mean(dim=1)  # (B,S,D)
        z_seq = self.window_norm(mixed_windows)

        layer1 = self.layer1_static(z_seq)

        gate12 = torch.sigmoid(self.remove_gate_12_logit)
        log_gate12 = torch.log(gate12.clamp_min(1e-6))
        layer2 = self.layer2_dynamic(
            z_seq,
            remove_mean=gate12 * layer1["predict_mean"],
            remove_log_precision=layer1["predict_log_precision"] + log_gate12,
        )

        gate23 = torch.sigmoid(self.remove_gate_23_logit)
        log_gate23 = torch.log(gate23.clamp_min(1e-6))
        layer3 = self.layer3_static(
            z_seq,
            remove_mean=gate23 * layer2["predict_mean"],
            remove_log_precision=layer2["predict_log_precision"] + log_gate23,
        )

        gate34 = torch.sigmoid(self.remove_gate_34_logit)
        log_gate34 = torch.log(gate34.clamp_min(1e-6))
        layer4 = self.layer4_dynamic(
            z_seq,
            remove_mean=gate34 * layer3["predict_mean"],
            remove_log_precision=layer3["predict_log_precision"] + log_gate34,
        )

        dynamic_windows = layer4["posterior_mean"]
        static_windows = layer3["posterior_mean"]

        return {
            "mixed_windows": mixed_windows,
            "dynamic_windows": dynamic_windows,
            "static_windows": static_windows,
            "layer1_mean": layer1["posterior_mean"],
            "layer2_mean": layer2["posterior_mean"],
            "layer3_mean": layer3["posterior_mean"],
            "layer4_mean": layer4["posterior_mean"],
            "remove_gate_12": gate12.to(dtype=feats.dtype),
            "remove_gate_23": gate23.to(dtype=feats.dtype),
            "remove_gate_34": gate34.to(dtype=feats.dtype),
        }


    @torch.no_grad()
    def decode(self, grid, prior, logp):
        """Fixed deployment path, CPU float32."""
        for layer in (self.layer1_static, self.layer3_static):
            layer.initial = prior
            layer.prior_log_precision.fill_(8.0)
            layer.sensor_precision = logp
        for layer in (self.layer2_dynamic, self.layer4_dynamic):
            layer.sensor_precision = logp
            layer.transition_bank[0].mul_(0.9)
            layer.transition_diag_logits[0].fill_(-2.6)
            layer.transition_diag_logits[1].fill_(-1.65)
            # Larger excursions are more persistent.
            gate = layer.filter_generator
            gate[0] = nn.Identity()
            gate[1].weight.copy_(torch.cat([torch.eye(6), -torch.eye(6)]))
            gate[1].bias.zero_()
            gate[-1].weight[1].fill_(1.5)
            gate[-1].bias[1].fill_(-1.0)
        result = self(grid)
        s = result["static_windows"].mean(1)
        c = result["dynamic_windows"] * torch.exp(-0.5 * s[:, None])
        return c, s

    # BEGIN EDITABLE
    @staticmethod
    def prepare(eeg, maps, calibration):
        import numpy as np
        from threadpoolctl import threadpool_limits

        cal_eeg, cal_maps, clean_c, clean_s = calibration
        with threadpool_limits(limits=1, user_api="blas"):
            cal_amp, cal_var, _ = _measure_bands(cal_eeg, cal_maps)
            amp, var, floor = _measure_bands(eeg, maps)
            response = _band_response(cal_amp, cal_var, clean_c, clean_s)
            subject, changes, variance = _recover_profile(
                amp, var, floor, response, clean_c, clean_s
            )
            grid, prior, logp = _deployment_observations(subject, changes, variance)
        return tuple(np.asarray(value, dtype=np.float32) for value in (grid, prior, logp))


def _matching(weights, edges):
    """Maximum-weight disjoint set of the supported grid edges."""
    order = sorted((i for i, value in enumerate(weights) if value > 0),
                   key=lambda i: -weights[i])
    masks = [(1 << a) | (1 << b) for a, b in edges]
    best_score, best_set = 0., ()

    def visit(index, used, score, chosen):
        nonlocal best_score, best_set
        if score > best_score:
            best_score, best_set = score, chosen
        slots = 6 - len(chosen)
        if slots == 0:
            return
        eligible = [(j, order[j]) for j in range(index, len(order)) if not used & masks[order[j]]]
        if score + sum(weights[i] for _, i in eligible[:slots]) <= best_score:
            return
        for j, i in eligible:
            visit(j + 1, used | masks[i], score + weights[i], chosen + (i,))

    visit(0, 0, 0., ())
    return best_score, best_set


def _pilot_layout():
    import numpy as np

    h = np.ones((1, 1))
    for _ in range(3):
        h = np.block([[h, h], [h, -h]])
    codes = h[[(e // 4 + 2 * (e % 4)) % 5 for e in range(16)]] / np.sqrt(8)
    edges = [(e, e + 1) for e in range(16) if e % 4 < 3]
    edges += [(e, e + 4) for e in range(12)]
    return codes, np.asarray(edges)


def _contact(pilot, good, sigma, field, codes, edges):
    import numpy as np

    # Each neighboring code is orthogonal to the electrode's own code.
    projection = pilot @ codes.T / 2.25
    own = np.diagonal(projection, axis1=-2, axis2=-1)
    left, right = edges.T
    first = projection[:, left, right]
    second = projection[:, right, left]
    pilot_sd = sigma / 2.25
    power = np.sum(pilot ** 2, axis=-1) / 2.25 ** 2
    residual = np.maximum(power - own ** 2, 0)
    best_neighbor = np.zeros_like(own)
    for a, b in edges:
        best_neighbor[:, a] = np.maximum(best_neighbor[:, a], projection[:, a, b])
        best_neighbor[:, b] = np.maximum(best_neighbor[:, b], projection[:, b, a])
    good = good & (own > 0.12)
    good &= residual - best_neighbor ** 2 < 27 * pilot_sd ** 2
    weight = good / pilot_sd ** 2
    aa = weight[:, left] * own[:, left] ** 2 + weight[:, right] * own[:, right] ** 2
    ab = weight[:, left] * own[:, left] * first + weight[:, right] * own[:, right] * second
    bb = weight[:, left] * first ** 2 + weight[:, right] * second ** 2
    sums = np.concatenate([np.zeros((1, len(edges), 3)),
                           np.cumsum(np.stack([aa, ab, bb], axis=-1), axis=0)])
    starts = np.r_[0, np.arange(4, 13), np.zeros(9, int)]
    ends = np.r_[16, np.full(9, 16), np.arange(4, 13)]
    a, b, c = np.moveaxis(sums[ends] - sums[starts], -1, 0)
    angle = 0.5 * np.arctan2(2 * b, a - c)
    ratio = np.clip(np.tan(angle), 0.13 / 0.87, 0.36 / 0.64)
    evidence = (2 * ratio * b + ratio ** 2 * (c - a)) / (1 + ratio ** 2)
    fits = [_matching(row - 8., edges) for row in evidence]
    scores = np.array([fit[0] for fit in fits])
    split = int(np.argmax(scores[1:10] + scores[10:]))
    change = split + 4
    segments = [(0, 16, 0)]
    if scores[split + 1] + scores[split + 10] > scores[0] + 8:
        segments = [(0, change, split + 10), (change, 16, split + 1)]
        for edge in set(fits[split + 1][1]).intersection(fits[split + 10][1]):
            separate = evidence[split + 1, edge] + evidence[split + 10, edge]
            if separate - evidence[0, edge] < 4:
                ratio[[split + 1, split + 10], edge] = ratio[0, edge]

    mixed = np.broadcast_to(field, (16, *field.shape)).copy()
    signature = np.broadcast_to(codes, (16, *codes.shape)).copy()
    for start, end, seg in segments:
        for edge in fits[seg][1]:
            a, b = edges[edge]
            h = ratio[seg, edge] / (1 + ratio[seg, edge])
            mixed[start:end, [a, b]] = (1 - h) * field[[a, b]] + h * field[[b, a]]
            signature[start:end, [a, b]] = (1 - h) * codes[[a, b]] + h * codes[[b, a]]
    signature *= 2.25
    norm = np.sum(signature ** 2, axis=-1)
    raw_gain = np.sum(signature * pilot, axis=-1) / norm
    err = np.sum((pilot - raw_gain[..., None] * signature) ** 2, axis=-1)
    good &= (err < 33 * sigma ** 2) & (raw_gain > 0.19) & (raw_gain < 3.12)
    gain, gain_sd = _smooth_contact(raw_gain, sigma / np.sqrt(norm), good, segments)
    return mixed, gain, gain_sd, good


def _smooth_contact(raw, sd, good, segments):
    import numpy as np

    log_gain = np.log(np.clip(raw, 0.23, 3.1))
    log_sd = sd / np.clip(raw, 0.35, 2.8)
    result = log_gain.copy()
    uncertainty = log_sd.copy()
    for start, end, _ in segments:
        sl = slice(start, end)
        values, errors, valid = log_gain[sl], log_sd[sl], good[sl]
        pairs = valid[1:] & valid[:-1]
        diff = values[1:] - values[:-1]
        diff_weight = pairs / (errors[1:] ** 2 + errors[:-1] ** 2 + 0.008)
        common = (diff * diff_weight).sum(axis=1) / np.maximum(diff_weight.sum(axis=1), 1)
        robust = np.minimum(1., 0.22 / np.maximum(np.abs(diff - common[:, None]), 1e-6))
        diff_weight *= robust
        common = (diff * diff_weight).sum(axis=1) / np.maximum(diff_weight.sum(axis=1), 1)
        common = np.r_[0, np.cumsum(common)][:len(values), None]
        for i in range(end - start):
            distance = np.abs(np.arange(end - start) - i)
            neighbors = valid & (distance[:, None] > 0) & (distance[:, None] <= 3)
            # Give the pilot more weight when the nearby contact is unstable.
            predict_var = errors ** 2 + 0.005 + 0.002 * distance[:, None] ** 2
            weight = neighbors / predict_var
            total = weight.sum(axis=0)
            local = ((values - common) * weight).sum(axis=0) / np.maximum(total, 1e-6)
            prediction = local + common[i]
            scatter = ((values - common - local) ** 2 * weight).sum(axis=0) / np.maximum(total, 1e-6)
            prediction_var = np.maximum(0.0035, scatter) + 1 / np.maximum(total, 1e-6)
            alpha = np.minimum(0.8, errors[i] ** 2 / (errors[i] ** 2 + prediction_var))
            result[start + i] += alpha * np.clip(prediction - values[i], -0.32, 0.32)
            uncertainty[start + i] *= np.sqrt(1 - alpha)
    gain = np.exp(result)
    return gain, np.maximum(0.028 * gain, uncertainty * gain)


def _measure_bands(eeg, maps):
    import numpy as np

    codes, edges = _pilot_layout()
    source_bins = np.r_[8:13, 18:23]
    pilot_bins = [31, 37, 43, 49]
    amplitudes, variances, floors = [], [], []
    for start in range(0, len(eeg), 32):
        data = eeg[start:start + 32]
        fft = np.fft.rfft(data) * (np.sqrt(2) / 200)
        keep = np.r_[source_bins, pilot_bins]
        off = np.ones(101, dtype=bool)
        off[np.r_[0, keep]] = False
        off_power = np.sum(np.abs(fft[..., off]) ** 2, axis=-1)
        off_power -= 0.5 * np.abs(fft[..., -1]) ** 2
        off_noise = np.sqrt(np.maximum(off_power, 0) / 0.855)
        nominal = np.clip(np.median(off_noise, axis=(1, 2)), 1.5, 2.1)
        good = (off_noise > 0.69 * nominal[:, None, None])
        good &= off_noise < 1.29 * nominal[:, None, None]
        sigma = np.maximum(nominal[:, None, None] * 0.1, off_noise * 0.1)
        pilot = np.stack([fft[..., pilot_bins].real, -fft[..., pilot_bins].imag], axis=-1)
        signal = np.stack([fft[..., source_bins].real, -fft[..., source_bins].imag], axis=-1)
        pilot = pilot.reshape(*pilot.shape[:-2], 8)
        signal = signal.reshape(*signal.shape[:-2], 20)
        mixed, gain, gain_sd, valid = map(np.stack, zip(*(
            _contact(pilot[i], good[i], sigma[i], field, codes, edges)
            for i, field in enumerate(maps[start:start + len(data)])
        )))
        amp, var, floor = _fit_sources(signal, mixed, gain, gain_sd, valid, sigma)
        amplitudes.append(amp)
        variances.append(var)
        floors.append(floor)
    return tuple(np.concatenate(item) for item in (amplitudes, variances, floors))


def _fit_sources(signal, mixed, gain, gain_sd, valid, sigma):
    import numpy as np

    # A sixth spatial column absorbs the arbitrary common reference waveform.
    design = np.concatenate([mixed * gain[..., None], np.ones_like(gain[..., None])], axis=-1)
    sigma = np.where(valid, sigma, 1.)
    signal = np.where(valid[..., None], signal, 0.)
    base = valid / sigma ** 2
    penalty = np.array([0.025, 0.025, 0.025, 0.013, 0.013, 0.0003])

    def solve(weight):
        transpose = design.swapaxes(-2, -1) * weight[..., None, :]
        gram = transpose @ design
        gram[..., np.arange(6), np.arange(6)] += penalty
        projector = np.linalg.solve(gram, transpose)
        return projector @ signal, projector

    inverse_gain_var = 1 / gain_sd ** 2
    current_gain = gain.copy()
    evidence = np.zeros_like(gain)
    for b, rms in enumerate((8., 5.)):
        source_var = np.array([rms, rms, rms, 14., 14., 8.]) ** 2 / 10
        gain_noise = (mixed ** 2 @ source_var[:5]) * gain_sd ** 2
        covariance = (design * source_var) @ design.swapaxes(-1, -2)
        covariance[..., np.arange(16), np.arange(16)] += np.where(valid, sigma ** 2 + gain_noise, 1e7)
        inverse = np.linalg.inv(covariance)
        diagonal = np.diagonal(inverse, axis1=-2, axis2=-1)
        whitened = inverse @ signal[..., b * 10:(b + 1) * 10]
        for_burst = np.sum(whitened ** 2, axis=-1) / (diagonal + 1 / 18.)
        evidence += 0.5 * (for_burst - 10 * np.log1p(18. * diagonal))
    evidence = np.where(valid, evidence, -1e6)
    chosen = np.argmax(evidence, axis=-1)
    strongest = np.take_along_axis(evidence, chosen[..., None], -1)
    rejected = (np.arange(16) == chosen[..., None]) & (strongest > 6.)
    weight = np.where(rejected, 0, base)
    for step in range(5):
        coefficients, projector = solve(weight)
        fitted = design @ coefficients
        local = mixed @ coefficients[..., :5, :]
        residual = signal - fitted
        hat = design @ projector
        residual_precision = -hat * weight[..., :, None]
        residual_precision[..., np.arange(16), np.arange(16)] += weight
        hessian = residual_precision * (local @ local.swapaxes(-1, -2))
        hessian = (hessian + hessian.swapaxes(-1, -2)) * 0.5
        hessian[..., np.arange(16), np.arange(16)] += inverse_gain_var
        if step == 4:
            break
        correlation = np.sum(local * residual, axis=-1)
        gradient = correlation * weight - (current_gain - gain) * inverse_gain_var
        correction = np.linalg.solve(hessian, gradient[..., None])[..., 0]
        current_gain = np.clip(current_gain + 0.8 * correction,
                               np.maximum(0.24, gain - 3 * gain_sd),
                               np.minimum(3.05, gain + 3 * gain_sd))
        design[..., :5] = current_gain[..., None] * mixed
    cortical = coefficients[..., :3, :].reshape(*gain.shape[:-1], 3, 2, 10)
    sensitivity = projector[..., :3, :]
    white = np.sum((sensitivity * sigma[..., None, :]) ** 2, axis=-1)
    local = local.reshape(*gain.shape, 2, 10)
    gain_cov = np.linalg.inv(hessian)
    gain_effect = sensitivity[..., :, :, None] * (gain_cov[..., None, :, :] * sensitivity[..., :, None, :])
    gain_power = np.einsum("...dij,...ibk,...jbk->...db", gain_effect, local, local, optimize=True)
    power = np.sum(cortical ** 2, axis=-1)
    noise_power = 10 * white[..., None] + gain_power
    corrected = np.maximum(power - noise_power, 0)
    # Delta-method uncertainty, including gain error correlated across Fourier bins.
    alignment = np.einsum("...dbk,...ebk->...dbe", cortical, local)
    radial = np.einsum("...dbi,...dij,...dbj->...db", alignment, gain_effect, alignment, optimize=True)
    mean_power = np.maximum(corrected, noise_power * 0.45)
    log_var = ((white[..., None] * mean_power + radial) /
               np.maximum(mean_power ** 2, 1e-9))
    log_var += 0.05 * (noise_power / np.maximum(mean_power, 1e-9)) ** 2
    log_var += 0.011 ** 2
    runner_up = np.max(np.where(rejected, -1e6, evidence), axis=-1)
    ambiguity = (strongest[..., 0] > 6) & (runner_up > strongest[..., 0] - 7)
    log_var = np.where(ambiguity[..., None, None], 2 * log_var + 0.006, log_var)
    floor = np.maximum(noise_power * 0.18, 0.015)
    # An empty patch must carry negligible evidence.
    log_var = np.where((weight > 0).sum(axis=-1)[..., None, None] >= 6, log_var, 4.)

    def band_order(value):
        return value.swapaxes(-1, -2).reshape(*gain.shape[:-1], 6)
    return band_order(np.sqrt(np.maximum(corrected, floor))), band_order(log_var), band_order(floor)


def _band_response(amp, variance, clean_c, clean_s):
    import itertools

    import numpy as np

    reference = np.array([8., 8., 8., 5., 5., 5.])
    truth = clean_s[:, None, :] + np.exp(0.5 * clean_s[:, None, :]) * clean_c
    delta = np.log(amp / reference) + np.minimum(variance, 0.035) - truth
    weight = 1 / (variance + 0.0025)
    # Reduce the influence of ill-conditioned reconstructions and missed transients.
    for _ in range(3):
        mean = (weight * delta).sum(axis=0) / np.maximum(weight.sum(axis=0), 1e-10)
        weight = np.minimum(1., 0.16 / np.maximum(np.abs(delta - mean), 1e-9)) / (variance + 0.0025)
    totals = weight.reshape(-1, 16, 2, 3).sum(axis=(0, 3))
    sums = (weight * delta).reshape(-1, 16, 2, 3).sum(axis=(0, 3))
    levels = np.array([-0.16, -0.07, 0.07, 0.16])
    orders = np.array(list(itertools.permutations(levels)))
    nominal = np.stack([orders, -orders], axis=-1)
    best_loss = np.inf
    response = np.zeros((16, 2))
    for cuts in itertools.product(range(3, 6), range(7, 10), range(11, 14)):
        boundaries = (0, *cuts, 16)
        intervals = [slice(a, b) for a, b in zip(boundaries, boundaries[1:])]
        count = np.stack([totals[sl].sum(axis=0) for sl in intervals])
        mean = np.stack([sums[sl].sum(axis=0) for sl in intervals]) / np.maximum(count, 1e-9)
        estimate = np.clip(mean, nominal - 0.03, nominal + 0.03)
        loss = (count * (estimate - mean) ** 2).sum(axis=(1, 2))
        loss += ((estimate - nominal) ** 2).sum(axis=(1, 2)) / 0.024 ** 2
        loss -= (count * mean ** 2).sum()
        order = np.argmin(loss)
        if loss[order] < best_loss:
            best_loss = loss[order]
            for i, sl in enumerate(intervals):
                response[sl] = estimate[order, i]
    return np.repeat(response, 3, axis=-1)


def _recover_profile(amp, variance, floor, response, clean_c, clean_s):
    import numpy as np

    reference = np.array([8., 8., 8., 5., 5., 5.])
    active = slice(3, 14)
    resting = [0, 1, 2, 14, 15]
    z = np.log(amp / reference) - response + np.minimum(variance, 0.12)
    weak = amp ** 2 < 1.01 * floor
    variance = np.clip(0.72 * variance, 0.00035, 5.)
    variance = np.where(weak, np.maximum(variance, 0.23), variance)
    base_weight = 1 / (variance[:, resting] + 0.00065)
    rest = z[:, resting]
    population = clean_s.mean(axis=0).clip(-1., 1.)
    population_precision = 1 / np.maximum(clean_s.var(axis=0), 0.045)
    order = np.argsort(rest, axis=1)
    ordered = np.take_along_axis(rest, order, axis=1)
    middle = np.take_along_axis(base_weight, order, axis=1).cumsum(axis=1)
    idx = (middle >= 0.5 * middle[:, -1:]).argmax(axis=1, keepdims=True)
    prior = np.take_along_axis(ordered, idx, axis=1)[:, 0]
    for _ in range(5):
        residual = rest - prior[:, None, :]
        scale = variance[:, resting] + 0.001
        robust = (1 + residual ** 2 / (5 * scale)) ** -1.5
        weight = base_weight * robust
        total = weight.sum(axis=1) + population_precision
        prior = ((rest * weight).sum(axis=1) + population * population_precision) / total
    prior = np.clip(prior, -1.7, 1.7)
    rest_var = 1 / total + 0.00023

    for step in range(2):
        scale = np.exp(0.5 * prior[:, None, :])
        measured = (z[:, active] - prior[:, None, :]) / scale
        noise = (variance[:, active] + rest_var[:, None, :] + 0.0006) / scale ** 2
        latent, template, template_var = _response_posterior(measured, noise, clean_c[:, active])
        if step == 1:
            break

        # Reliable active windows also inform the resting level. Use the
        # template distribution before coordinate-wise updates to avoid
        # counting the amplitude measurement twice.
        shift = scale * template
        deriv = np.maximum(1 + 0.5 * shift, 0.4)
        subject_measure = prior[:, None] + (z[:, active] - prior[:, None] - shift) / deriv
        subject_noise = (variance[:, active] + scale ** 2 * template_var + 0.0016) / deriv ** 2
        all_values = np.concatenate([rest, subject_measure], axis=1)
        all_noise = np.concatenate([variance[:, resting] + 0.00065, subject_noise], axis=1)
        active_weight = np.where(np.abs(template) < 0.20, 0.75, 0.28)
        weight_scale = np.concatenate([np.ones_like(rest), active_weight], axis=1)
        for _ in range(3):
            residual = all_values - prior[:, None]
            weights = weight_scale / all_noise * (1 + residual ** 2 / (5 * all_noise)) ** -1.5
            total = weights.sum(axis=1) + population_precision
            prior = ((weights * all_values).sum(axis=1) + population * population_precision) / total
        prior = np.clip(prior, -1.7, 1.7)
        rest_var = 1 / total + 0.00023
    changes = np.zeros_like(amp)
    changes[:, active] = np.clip(latent, -2.65, 2.65)
    return prior, changes, variance


def _response_posterior(measured, noise, clean):
    import numpy as np

    n, windows, channels = measured.shape
    original = clean.reshape(len(clean), -1).astype(float)
    padded = np.pad(clean, ((0, 0), (1, 1), (0, 0)))
    # Allow small duration differences on both sides of the main response.
    # Keep the empirical, unmodified trajectories as the most likely templates.
    amplitude = np.maximum(-clean, 0).sum(axis=-1)
    middle = np.rint((amplitude * np.arange(windows)).sum(axis=1) /
                     np.maximum(amplitude.sum(axis=1), 1e-8)).astype(int)
    time = np.arange(windows)[None, :]
    variants = [original]
    penalties = [0.]
    for before, after in ((-1, -1), (1, 1), (-1, 0), (0, 1), (1, 0), (0, -1)):
        index = 1 + time + np.where(time < middle[:, None], before, after)
        warped = padded[np.arange(len(clean))[:, None], index]
        variants.append(warped.reshape(len(clean), -1))
        penalties.append(-1.4 if before == after else -1.85)
    templates = np.concatenate(variants)
    shift_weight = np.repeat(penalties, len(clean))
    reversed_side = templates.reshape(-1, windows, channels)[..., [2, 1, 0, 5, 4, 3]]
    templates = np.concatenate([templates, reversed_side.reshape(templates.shape)])
    shift_weight = np.concatenate([shift_weight, shift_weight - 1.5])
    result = np.empty_like(measured)
    template_mean = np.empty_like(measured)
    template_var = np.empty_like(measured)
    # A common low-dimensional response pattern supplies context while each
    # coordinate retains independent residual variance around that pattern.
    typical = np.sqrt(np.mean(original ** 2, axis=0))
    if len(clean) > 2:
        distance = ((original[:, None] - original) ** 2).mean(axis=-1)
        np.fill_diagonal(distance, np.inf)
        near = np.argsort(distance, axis=1)[:, :min(5, len(clean) - 1)]
        within = np.mean((original[:, None] - original[near]) ** 2, axis=(0, 1))
    else:
        within = typical ** 2
    base_spread = np.clip(0.3 * within, 0.055 ** 2, 0.14 ** 2)
    spread = base_spread + (0.12 * templates) ** 2

    for start in range(0, n, 24):
        z = measured[start:start + 24].reshape(-1, 1, windows * channels)
        v = noise[start:start + 24].reshape(z.shape)
        combined = spread + v
        power = 1 / combined
        # Integrate over response strength with a robust local fit for each template.
        strength = 1.
        for _ in range(3):
            residual = z - strength * templates
            robust = 1 / (1 + residual ** 2 * power / 4)
            weighted = power * robust
            strength = ((weighted * templates * z).sum(axis=-1, keepdims=True) + 8.)
            strength /= (weighted * templates ** 2).sum(axis=-1, keepdims=True) + 8.
            strength = np.clip(strength, 0.35, 1.9)
        by_band = (weighted * templates * z).reshape(*weighted.shape[:-1], windows, 2, 3)
        band_precision = (weighted * templates ** 2).reshape(by_band.shape).sum(axis=(-3, -1))
        band_strength = (by_band.sum(axis=(-3, -1)) + 32 * strength) / (band_precision + 32)
        band_strength = np.clip(band_strength, 0.35, 1.9)
        template_bands = templates.reshape(-1, windows, 2, 3)
        prediction = (band_strength[..., None, :, None] * template_bands).reshape(z.shape[0], -1, windows * channels)
        residual = z - prediction
        likelihood = -2.5 * np.log1p(residual ** 2 * power / 4) - 0.5 * np.log(combined)
        score = likelihood.sum(axis=-1) - 4 * (strength[..., 0] - 1) ** 2
        score = score / 1.25 + shift_weight
        weight = np.exp(score - score.max(axis=-1, keepdims=True))
        weight /= weight.sum(axis=-1, keepdims=True)
        # An inconsistent measurement may be an undetected electrode burst.
        # Still permit a well-resolved excursion outside the calibration patterns.
        residual_weight = 1 / (1 + residual ** 2 * power / 6)
        update = spread * residual_weight / (v + spread * residual_weight)
        posterior = prediction + update * residual
        sl = slice(start, start + len(z))
        weight = weight[..., None]
        average = (weight * prediction).sum(axis=1, keepdims=True)
        dispersion = (weight * ((prediction - average) ** 2 + spread)).sum(axis=1)
        result[sl] = (weight * posterior).sum(axis=1).reshape(-1, windows, channels)
        template_mean[sl] = average.reshape(-1, windows, channels)
        template_var[sl] = dispersion.reshape(-1, windows, channels)
    return result, template_mean, template_var


def _deployment_observations(subject, changes, variance):
    import numpy as np

    # Compensate for the predictable shrinkage of the frozen recurrence. The
    # observation precision still varies with the uncertainty of the source fit.
    logp = np.log(np.clip(1 / (variance + 0.005), 33., 180.))
    p = np.exp(logp)
    gate = 1 / (1 + np.exp(-6.))
    lo = np.logaddexp(0., -2.6) + 0.001
    hi = np.logaddexp(0., -1.65) + 0.001
    target = changes * np.exp(0.5 * subject[:, None])
    target = np.clip(target + subject[:, None], -3.65, 3.65) - subject[:, None]

    def predict(mean, precision):
        long = 1 / (1 + np.exp(1. - 1.5 * np.abs(mean).sum(axis=-1, keepdims=True)))
        return mean * (0.90 + 0.10 * long), precision * (lo + (hi - lo) * long)

    def harmonic(x, y):
        y = gate * y
        return x * y / (x + y + 1e-6) + 1e-6

    def observe(initial):
        m1 = m3 = initial
        m2 = m4 = np.zeros_like(initial)
        p1 = p3 = np.full_like(initial, np.exp(8.))
        p2 = p4 = np.full_like(initial, np.exp(-4.))
        static_sum = np.zeros_like(initial)
        grid = np.empty_like(target)
        prior_gain = np.ones_like(initial)
        gain_sum = np.zeros_like(initial)
        for w in range(target.shape[1]):
            pw = p[:, w]
            m2, p2 = predict(m2, p2)
            m4, p4 = predict(m4, p4)
            o2 = harmonic(pw, p1)
            o3 = harmonic(pw, p2)
            o4 = harmonic(pw, p3)
            desired = target[:, w]
            obs = np.clip(gate * m3 + desired + (p4 / o4) * (desired - m4), -5., 5.)
            grid[:, w] = obs
            m4 = (o4 * (obs - gate * m3) + p4 * m4) / (o4 + p4)
            m3 = (o3 * (obs - gate * m2) + p3 * m3) / (o3 + p3)
            m2 = (o2 * (obs - gate * m1) + p2 * m2) / (o2 + p2)
            m1 = (pw * obs + p1 * m1) / (pw + p1)
            prior_gain *= p3 / (o3 + p3)
            gain_sum += prior_gain
            static_sum += m3
            p1, p2, p3, p4 = p1 + pw, p2 + o2, p3 + o3, p4 + o4
        return grid, static_sum / target.shape[1], gain_sum / target.shape[1]

    initial = subject.copy()
    for _ in range(4):
        _, actual, slope = observe(initial)
        initial = np.clip(initial + (subject - actual) / np.maximum(slope, 0.5), -2., 2.)
    grid, _, _ = observe(initial)
    return grid[:, None], initial, logp
