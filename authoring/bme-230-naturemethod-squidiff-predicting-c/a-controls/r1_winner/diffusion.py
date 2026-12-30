import enum
import math

import numpy as np
import torch as th

class ModelMeanType(enum.Enum):
    """
    Which type of output the model predicts.
    """

    PREVIOUS_X = enum.auto()  # the model predicts x_{t-1}
    START_X = enum.auto()  # the model predicts x_0
    EPSILON = enum.auto()  # the model predicts epsilon


class ModelVarType(enum.Enum):
    """
    What is used as the model's output variance.

    The LEARNED_RANGE option has been added to allow the model to predict
    values between FIXED_SMALL and FIXED_LARGE, making its job easier.
    """

    LEARNED = enum.auto()
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()

class GaussianDiffusion:
    """
    Utilities for training and sampling diffusion models.


    :param betas: a 1-D numpy array of betas for each diffusion timestep,
                  starting at T and going to 1.
    :param model_mean_type: a ModelMeanType determining what the model outputs.
    :param model_var_type: a ModelVarType determining how variance is output.
    :param loss_type: a LossType determining the loss function to use.
    :param rescale_timesteps: if True, pass floating point timesteps into the
                              model so that they are always scaled like in the
                              original paper (0 to 1000).
    """

    def __init__(
        self,
        *,
        betas,
        model_mean_type,
        model_var_type,
        loss_type,
        rescale_timesteps=False,
        use_encoder=False,
    ):
        self.use_encoder = use_encoder
        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type
        self.rescale_timesteps = rescale_timesteps

        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert len(betas.shape) == 1, "betas must be 1-D"
        assert (betas > 0).all() and (betas <= 1).all()

        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.alphas_cumprod_next = np.append(self.alphas_cumprod[1:], 0.0)
        assert self.alphas_cumprod_prev.shape == (self.num_timesteps,)

        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        )
        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev)
            * np.sqrt(alphas)
            / (1.0 - self.alphas_cumprod)
        )

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).

        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        )
        variance = _extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(
            self.log_one_minus_alphas_cumprod, t, x_start.shape
        )
        return mean, variance, log_variance

    def q_sample(self, x_start, t, noise=None):
        """
        Diffuse the data for a given number of diffusion steps.

        In other words, sample from q(x_t | x_0).

        :param x_start: the initial data batch.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :param noise: if specified, the split-out normal noise.
        :return: A noisy version of x_start.
        """
        if noise is None:
            noise = th.randn_like(x_start)
        assert noise.shape == x_start.shape
        return (
            _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
            * noise
        )

    def q_posterior_mean_variance(self, x_start, x_t, t):
        """
        Compute the mean and variance of the diffusion posterior:

            q(x_{t-1} | x_t, x_0)

        """
        assert x_start.shape == x_t.shape
        posterior_mean = (
            _extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
            + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(
            self.posterior_log_variance_clipped, t, x_t.shape
        )
        assert (
            posterior_mean.shape[0]
            == posterior_variance.shape[0]
            == posterior_log_variance_clipped.shape[0]
            == x_start.shape[0]
        )
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    def p_mean_variance(
        self, model, x, t, clip_denoised=False, denoised_fn=None, model_kwargs=None
    ):
        """
        Apply the model to get p(x_{t-1} | x_t), as well as a prediction of
        the initial x, x_0.

        :param model: the model, which takes a signal and a batch of timesteps
                      as input.
        :param x: the [N x C x ...] tensor at time t.
        :param t: a 1-D Tensor of timesteps.
        :param clip_denoised: if True, clip the denoised signal into [-1, 1].
        :param denoised_fn: if not None, a function which applies to the
            x_start prediction before it is used to sample. Applies before
            clip_denoised.
        :param model_kwargs: if not None, a dict of extra keyword arguments to
            pass to the model. This can be used for conditioning.
        :return: a dict with the following keys:
                 - 'mean': the model mean output.
                 - 'variance': the model variance output.
                 - 'log_variance': the log of 'variance'.
                 - 'pred_xstart': the prediction for x_0.
        """
        if model_kwargs is None:
            model_kwargs = {}

        B, C = x.shape[:2]
        assert t.shape == (B,)
        model_output = model(x, self._scale_timesteps(t), **model_kwargs)

        if self.model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
            assert model_output.shape == (B, C * 2, *x.shape[2:])
            model_output, model_var_values = th.split(model_output, C, dim=1)
            if self.model_var_type == ModelVarType.LEARNED:
                model_log_variance = model_var_values
                model_variance = th.exp(model_log_variance)
            else:
                min_log = _extract_into_tensor(
                    self.posterior_log_variance_clipped, t, x.shape
                )
                max_log = _extract_into_tensor(np.log(self.betas), t, x.shape)
                frac = (model_var_values + 1) / 2
                model_log_variance = frac * max_log + (1 - frac) * min_log
                model_variance = th.exp(model_log_variance)
        else:
            model_variance = np.append(self.posterior_variance[1], self.betas[1:])
            model_log_variance = np.log(np.append(self.posterior_variance[1], self.betas[1:]))


            model_variance = _extract_into_tensor(model_variance, t, x.shape)
            model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x.clamp(0,)

        pred_xstart = process_xstart(
            self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
        )
        model_mean, _, _ = self.q_posterior_mean_variance(
            x_start=pred_xstart, x_t=x, t=t
        )

        assert (
            model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        )
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
        }

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    def _predict_xstart_from_xprev(self, x_t, t, xprev):
        assert x_t.shape == xprev.shape
        return (  # (xprev - coef2*x_t) / coef1
            _extract_into_tensor(1.0 / self.posterior_mean_coef1, t, x_t.shape) * xprev
            - _extract_into_tensor(
                self.posterior_mean_coef2 / self.posterior_mean_coef1, t, x_t.shape
            )
            * x_t
        )

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - pred_xstart
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)

    def _scale_timesteps(self, t):
        return t

    def ddim_sample(
        self,
        model,
        x,
        t,
        clip_denoised=False,
        denoised_fn=None,
        cond_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        Sample x_{t-1} from the model using DDIM.

        Same usage as p_sample().
        """

        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        if cond_fn is not None:
            out = self.condition_score(cond_fn, out, x, t, model_kwargs=model_kwargs)

        eps = self._predict_eps_from_xstart(x, t, out["pred_xstart"])

        alpha_bar = _extract_into_tensor(self.alphas_cumprod, t, x.shape)
        alpha_bar_prev = _extract_into_tensor(self.alphas_cumprod_prev, t, x.shape)
        sigma = (
            eta
            * th.sqrt((1 - alpha_bar_prev) / (1 - alpha_bar))
            * th.sqrt(1 - alpha_bar / alpha_bar_prev)
        )
        noise = th.zeros_like(x) if eta == 0 else th.randn_like(x)
        mean_pred = (
            out["pred_xstart"] * th.sqrt(alpha_bar_prev)
            + th.sqrt(1 - alpha_bar_prev - sigma ** 2) * eps
        )
        nonzero_mask = (
            (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        )  # no noise when t == 0
        sample = mean_pred + nonzero_mask * sigma * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    def ddim_reverse_sample(
        self,
        model,
        x,
        t,
        clip_denoised=False,
        denoised_fn=None,
        model_kwargs=None,
        eta=0.0,
    ):
        """
        Sample x_{t+1} from the model using DDIM reverse ODE.
        """
        assert eta == 0.0, "Reverse ODE only for deterministic path"
        out = self.p_mean_variance(
            model,
            x,
            t,
            clip_denoised=clip_denoised,
            denoised_fn=denoised_fn,
            model_kwargs=model_kwargs,
        )
        eps = (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x.shape) * x
            - out["pred_xstart"]
        ) / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x.shape)
        alpha_bar_next = _extract_into_tensor(self.alphas_cumprod_next, t, x.shape)

        mean_pred = (
            out["pred_xstart"] * th.sqrt(alpha_bar_next)
            + th.sqrt(1 - alpha_bar_next) * eps
        )

        return {"sample": mean_pred, "pred_xstart": out["pred_xstart"]}


    def atlas(self, model, start, codes):
        """Reconstruct a nonnegative profile at every phase."""
        def original_clock(x, index, **kwargs):
            return model(x, 40 * index, **kwargs)

        detail = start
        for index in range(self.num_timesteps - 1):
            clock = th.full((len(detail),), index, dtype=th.int64)
            detail = self.ddim_reverse_sample(
                original_clock, detail, clock, model_kwargs={"z_mod": codes[:, 0]}
            )["sample"]

        rows, phases, _ = codes.shape
        sample = detail[:, None].expand(-1, phases, -1).reshape(rows * phases, -1)
        coordinates = codes.flatten(0, 1)
        for index in reversed(range(self.num_timesteps)):
            clock = th.full((len(sample),), index, dtype=th.int64)
            sample = self.ddim_sample(
                original_clock, sample, clock, model_kwargs={"z_mod": coordinates}
            )["sample"]
        return sample.reshape(rows, phases, -1)

    def resolve(self, profiles, batch):
        """Infer time-dependent cell and capture marginals."""
        wells, visits, _ = batch["y"].shape
        supply = batch["accept"].shape[1] - 1
        states = (22, 22, 22)
        activities = [
            ((pattern >> 2) & 1, (pattern >> 1) & 1, pattern & 1)
            for pattern in range(8)
        ]

        def logsum(values, axis=None):
            return np.logaddexp.reduce(values, axis=axis)

        with np.errstate(divide="ignore"):
            log_step = np.log(batch["step"])
            log_switch = np.log(batch["switch"])
            log_accept = np.log(batch["accept"])
            log_routing = np.log(batch["routing"])
            log_prior = np.log(batch["prior"])
            log_initial = np.log(batch["initial"])

        # Normalize uptake over destination activity patterns at each old triple.
        log_parity = np.stack(
            [logsum(log_step[:, :, :, h::2], axis=-1) for h in range(2)], axis=-1
        )
        log_normalizer = np.full((visits, supply + 1, 3, *states), -np.inf)
        for pattern, (a, b, c) in enumerate(activities):
            phase_mass = (log_parity[:, 0, :, a, None, None]
                          + log_parity[:, 1, None, :, b, None]
                          + log_parity[:, 2, None, None, :, c])
            allowed = slice(0, supply + 1 - a - b - c)
            if a + b + c <= supply:
                target = log_normalizer[:, allowed]
                np.logaddexp(
                    target, phase_mass[:, None, None]
                    + log_accept[:, allowed, :, pattern, None, None, None],
                    out=target,
                )

        signal = batch["signal"]
        log_signal = np.log(signal)
        signal_total = signal.sum(axis=-1)
        handover = batch["window"] == 1

        def contract(values, matrix, axis, logarithmic):
            """Apply one old-by-new matrix to a state axis."""
            rows = np.moveaxis(values, axis, -1)
            if logarithmic:
                shape = rows.shape[:-1] + (matrix.shape[1],)
                flat = rows.reshape(-1, rows.shape[-1])
                result = np.empty((len(flat), matrix.shape[1]))
                for start in range(0, len(flat), 512):
                    block = slice(start, start + 512)
                    result[block] = logsum(flat[block, :, None] + matrix, axis=1)
                result = result.reshape(shape)
            else:
                flat = rows.reshape(-1, rows.shape[-1])
                result = (flat @ matrix).reshape(*rows.shape[:-1], matrix.shape[1])
            return np.moveaxis(result, -1, axis)

        def well_data(well):
            # Each reading bounds spend before and after it by monotonicity and
            # the three-unit maximum increment per visit.
            bounds = [(0, 0)] + [(0, supply)] * visits
            readings = [(0, 0)] + [
                (t + 1, int(value)) for t, value in enumerate(batch["meter"][well])
                if value >= 0
            ]
            for u in range(1, visits + 1):
                lower, upper = bounds[u]
                for k, value in readings:
                    lower = max(lower, value - 3 * max(k - u, 0))
                    upper = min(upper, value + 3 * max(u - k, 0))
                bounds[u] = lower, upper

            stages = []
            abundance = np.expm1(profiles[well])
            for t, ((lo, hi), (next_lo, next_hi)) in enumerate(zip(bounds, bounds[1:])):
                genes = batch["panel"][t]
                expression = abundance[:, :, genes] * batch["gain"][t]
                transcript = np.empty((3, 11, 11, 11))
                for mode, fractions in enumerate(batch["mix"][t]):
                    first, second, third = fractions[:, None, None] * expression
                    mean = (batch["background"][t] + first[:, None, None]
                            + second[None, :, None] + third[None, None, :])
                    transcript[mode] = (batch["y"][well, t] * np.log(mean) - mean).sum(-1)
                transcript = transcript.repeat(2, 1).repeat(2, 2).repeat(2, 3)

                links = []
                for pattern, bits in enumerate(activities):
                    count = sum(bits)
                    start, stop = max(lo, next_lo - count), min(hi, next_hi - count) + 1
                    if start < stop:
                        old = slice(start - lo, stop - lo)
                        new = slice(start + count - next_lo, stop + count - next_lo)
                        parity = tuple(slice(bit, None, 2) for bit in bits)
                        links.append((pattern, old, (old, *parity), (new, *parity)))
                stages.append((slice(lo, hi + 1), next_hi - next_lo + 1, transcript, links))
            return stages

        def smooth(well, reader, stages, logarithmic):
            empty = -np.inf if logarithmic else 0.0
            unit = 0.0 if logarithmic else 1.0
            matrices = log_step if logarithmic else batch["step"]
            entry = (log_initial[:, None, None, None, None]
                     + log_prior[well, 0, None, None, :, None, None]
                     + log_prior[well, 1, None, None, None, :, None]
                     + log_prior[well, 2, None, None, None, None, :])
            forward = [entry if logarithmic else np.exp(entry)]
            evidence = 0.0
            kernels = []
            for t, (spend, width, transcript, links) in enumerate(stages):
                counts = batch["pulse"][reader if handover[t] else well, t]
                pulse = log_signal[t, spend] @ counts - signal_total[t, spend]
                pulse += log_switch[t, None, :, :, None, None]
                pulse += log_accept[t, spend, :, None, None, :]
                denominator = log_normalizer[t, spend].swapaxes(0, 1)
                if logarithmic:
                    weights = pulse
                    emission = transcript[:, None]
                    old = forward[-1] - denominator
                else:
                    # Center the ratio between uptake weights and their old-state
                    # normalizers before exponentiating the two factors.
                    center = denominator.max(axis=(2, 3, 4), keepdims=True)
                    pulse -= center[:, :, 0, 0, 0].T[:, :, None, None, None]
                    pulse_center = max(pulse[old_slice, :, :, :, pattern].max()
                                       for pattern, old_slice, _, _ in links)
                    transcript_center = transcript.max()
                    weights = np.exp(pulse - pulse_center)
                    emission = np.exp(transcript[:, None] - transcript_center)
                    inverse = np.exp(center - denominator)
                    old = forward[-1] * inverse
                    evidence += pulse_center + transcript_center
                kernels.append((weights, emission, denominator if logarithmic else inverse))
                current = np.full((3, width, *states), empty)
                for mode in range(3):
                    values = old[mode]
                    for lineage in range(3):
                        if lineage != mode:
                            values = contract(values, matrices[t, lineage],
                                              lineage + 1, logarithmic)
                    axis = mode + 1
                    for residue in range(2):
                        parity = [slice(None)] * 4
                        parity[axis] = slice(residue, None, 2)
                        transformed = contract(values[tuple(parity)],
                                               matrices[t, mode, residue::2],
                                               axis, logarithmic)
                        for pattern, old_slice, source, dest in links:
                            # Each row of the block is an old spend with this
                            # destination activity pattern and hence one new spend.
                            weight = weights[old_slice, mode, :, residue, pattern].T
                            weight = weight[:, :, None, None, None]
                            target = current[(slice(None), *dest)]
                            if logarithmic:
                                np.logaddexp(target, weight + transformed[source], out=target)
                            else:
                                target += weight * transformed[source]
                if logarithmic:
                    current += emission
                    scale = current.max()
                    if not np.isfinite(scale):
                        return -np.inf, None, None
                    current -= scale
                    correction = np.log(np.exp(current).sum())
                    current -= correction
                    evidence += scale + correction
                else:
                    current *= emission
                    scale = current.sum()
                    if not np.isfinite(scale) or scale < 1e-250:
                        return -np.inf, None, None
                    current /= scale
                    evidence += np.log(scale)
                forward.append(current)

            cell = np.empty((visits, 3, 22))
            capture = np.empty((visits, 3))
            backward = np.full_like(forward[-1], unit)
            for t in reversed(range(visits)):
                if logarithmic:
                    posterior = forward[t + 1] + backward
                    posterior = np.exp(posterior - posterior.max())
                else:
                    posterior = forward[t + 1] * backward
                joint = posterior.sum(axis=(0, 1))
                total = joint.sum()
                if not np.isfinite(total) or total < 1e-250:
                    return -np.inf, None, None
                cell[t, 0] = joint.sum(axis=(1, 2)) / total
                cell[t, 1] = joint.sum(axis=(0, 2)) / total
                cell[t, 2] = joint.sum(axis=(0, 1)) / total
                capture[t] = posterior.sum(axis=(1, 2, 3, 4)) / total
                if t == 0:
                    break

                weights, emission, denominator = kernels[t]
                links = stages[t][3]
                observed = backward + emission if logarithmic else backward * emission
                previous = np.full_like(forward[t], empty)
                for mode in range(3):
                    axis = mode + 1
                    for residue in range(2):
                        values = np.full_like(previous[mode], empty)
                        for pattern, old_slice, source, dest in links:
                            weight = weights[old_slice, mode, :, residue, pattern].T
                            weight = weight[:, :, None, None, None]
                            target = observed[(slice(None), *dest)]
                            if logarithmic:
                                values[source] = logsum(weight + target, axis=0)
                            else:
                                values[source] = (weight * target).sum(axis=0)
                        values = contract(values, matrices[t, mode, residue::2].T,
                                          axis, logarithmic)
                        parity = [slice(None)] * 4
                        parity[axis] = slice(residue, None, 2)
                        previous[mode][tuple(parity)] = values
                    for lineage in range(3):
                        if lineage != mode:
                            previous[mode] = contract(previous[mode], matrices[t, lineage].T,
                                                      lineage + 1, logarithmic)
                if logarithmic:
                    previous -= denominator
                    previous[~np.isfinite(forward[t])] = -np.inf
                    backward = previous - previous.max()
                else:
                    previous *= denominator
                    previous[forward[t] == 0] = 0
                    scale = previous.max()
                    if not np.isfinite(scale) or scale < 1e-250:
                        return -np.inf, None, None
                    backward = previous / scale
            return evidence, cell, capture

        scores = np.full((wells, wells), -np.inf)
        marginals = {}
        for well in range(wells):
            stages = well_data(well)
            readers = np.flatnonzero(batch["routing"][well]) if handover.any() else [well]
            for reader in readers:
                with np.errstate(over="ignore", invalid="ignore"):
                    score, cell, capture = smooth(well, reader, stages, False)
                if cell is not None:
                    spent = np.cumsum(cell[:, :, 1::2].sum(axis=(1, 2)))
                    meter = batch["meter"][well]
                    if np.any(np.abs(spent[meter >= 0] - meter[meter >= 0]) > 1e-7):
                        cell = None
                if cell is None:
                    score, cell, capture = smooth(well, reader, stages, True)
                if cell is not None:
                    scores[well, reader] = score
                    marginals[well, reader] = cell, capture

        if not handover.any():
            return (np.stack([marginals[n, n][0] for n in range(wells)])
                    .reshape(wells, visits, 3, 11, 2).clip(0, 1),
                    np.stack([marginals[n, n][1] for n in range(wells)]).clip(0, 1))

        # Subset dynamic programming sums over all bijections in log space.
        # The mask contains reader rows already assigned to earlier wells.
        scores += log_routing
        scores -= scores.max(axis=1, keepdims=True)
        size = 1 << wells
        prefix = np.full(size, -np.inf)
        suffix = np.full(size, -np.inf)
        prefix[0] = suffix[-1] = 0.0
        readers_by_well = [np.flatnonzero(np.isfinite(row)) for row in scores]
        for mask in range(size - 1):
            well = mask.bit_count()
            for reader in readers_by_well[well]:
                bit = 1 << int(reader)
                if not mask & bit:
                    dest = mask | bit
                    prefix[dest] = np.logaddexp(prefix[dest], prefix[mask] + scores[well, reader])
        log_assignment = np.full_like(scores, -np.inf)
        for mask in reversed(range(size - 1)):
            well = mask.bit_count()
            for reader in readers_by_well[well]:
                bit = 1 << int(reader)
                if not mask & bit:
                    tail = scores[well, reader] + suffix[mask | bit]
                    suffix[mask] = np.logaddexp(suffix[mask], tail)
                    log_assignment[well, reader] = np.logaddexp(
                        log_assignment[well, reader], prefix[mask] + tail)

        assignment = np.exp(log_assignment - log_assignment.max(axis=1, keepdims=True))
        assignment /= assignment.sum(axis=1, keepdims=True)
        cell = np.zeros((wells, visits, 3, 22))
        capture = np.zeros((wells, visits, 3))
        for (well, reader), (conditional_cell, conditional_capture) in marginals.items():
            weight = assignment[well, reader]
            cell[well] += weight * conditional_cell
            capture[well] += weight * conditional_capture
        return cell.reshape(wells, visits, 3, 11, 2).clip(0, 1), capture.clip(0, 1)


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.

    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
