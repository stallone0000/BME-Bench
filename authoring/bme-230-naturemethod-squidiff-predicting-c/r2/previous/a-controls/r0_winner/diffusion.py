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

        rows, levels, width = codes.shape
        detail = start
        source_condition = {"z_mod": codes[:, 0]}
        for index in range(self.num_timesteps - 1):
            time = th.full((rows,), index, dtype=th.long, device=start.device)
            detail = self.ddim_reverse_sample(
                original_clock, detail, time, model_kwargs=source_condition
            )["sample"]

        state = detail.repeat_interleave(levels, dim=0)
        phase_condition = {"z_mod": codes.reshape(rows * levels, width)}
        for index in reversed(range(self.num_timesteps)):
            time = th.full((len(state),), index, dtype=th.long, device=start.device)
            state = self.ddim_sample(
                original_clock, state, time, model_kwargs=phase_condition
            )["sample"]
        return state.reshape(rows, levels, start.shape[-1])

    def resolve(self, profiles, batch):
        """Infer time-dependent cell and capture marginals."""
        wells, visits, channels = batch["y"].shape
        cell = np.empty((wells, visits, 3, 11, 2))
        capture = np.empty((wells, visits, 3))
        abundance = th.from_numpy(np.expm1(profiles))
        matrices = list(zip(
            th.from_numpy(batch["switch"]),
            *th.from_numpy(batch["step"]).unbind(dim=1),
        ))
        prior = (th.from_numpy(batch["initial"]), *th.from_numpy(batch["prior"]).unbind(1))
        gain = th.from_numpy(batch["gain"])
        mix = th.from_numpy(batch["mix"])
        background = th.from_numpy(batch["background"])
        counts = th.from_numpy(batch["y"])
        state_shape = (3, 22, 22, 22)
        activity_shape = (3, 11, 2, 11, 2, 11, 2)
        phase_index = th.arange(22) // 2
        tiny = th.finfo(th.float64).tiny

        def outer(factors):
            mode, first, second, third = factors
            return (
                mode[:, :, None, None, None]
                * first[:, None, :, None, None]
                * second[:, None, None, :, None]
                * third[:, None, None, None, :]
            )

        def move(message, transitions, backward=False):
            # Apply the Kronecker factors as small matrix products along their axes.
            for axis, transition in enumerate(transitions, start=1):
                rows = message.movedim(axis, -1)
                width = rows.shape[-1]
                matrix = transition.T if backward else transition
                result = rows.reshape(-1, width) @ matrix
                message = result.reshape(rows.shape).movedim(-1, axis)
            return message

        def likelihood(block, obs, visit, supports):
            panel = batch["panel"][visit]
            measured = block[..., panel] * gain[visit]
            weighted = measured[:, None] * mix[visit][None, :, :, None, None]
            first, second, third = weighted.unbind(dim=2)
            rate = (
                first[:, :, :, None, None, :]
                + second[:, :, None, :, None, :]
                + third[:, :, None, None, :, :]
                + background[visit]
            )
            # The omitted sum of log-factorials is constant across states.
            log_weight = (rate.log().mul_(obs[:, None, None, None, None, :])
                          .sub_(rate).sum(dim=-1))
            mode, *lineages = supports
            phase_support = [s.reshape(-1, 11, 2).any(-1) for s in lineages]
            reachable = outer((mode, *phase_support))
            log_weight.masked_fill_(~reachable, -th.inf)
            return log_weight - log_weight.amax(dim=(1, 2, 3, 4), keepdim=True)

        def record(joint, indices, visit):
            for axis in range(1, 5):
                marginal = joint.sum(dim=tuple(d for d in range(1, 5) if d != axis))
                marginal /= marginal.sum(dim=1, keepdim=True).clamp_min(tiny)
                if axis == 1:
                    capture[indices, visit] = marginal.numpy()
                else:
                    cell[indices, visit, axis - 2] = marginal.reshape(-1, 11, 2).numpy()

        def move_log(message, transitions, backward=False):
            for axis, transition in enumerate(transitions, start=1):
                matrix = transition.T if backward else transition
                # Gather only as many incoming edges per state as the table needs.
                degree = int((matrix > 0).sum(dim=0).max())
                weights, sources = matrix.T.topk(degree, dim=1)
                rows = message.movedim(axis, -1)
                result = th.logsumexp(rows[..., sources] + weights.log(), dim=-1)
                message = result.movedim(-1, axis)
            return message

        def recover_in_log_space(indices, factors, emissions):
            # Keep the same model for wells whose total scaled evidence is too
            # small to bound roundoff from discarded probability-space terms.
            mode, first, second, third = [factor.log() for factor in factors]
            message = (mode[:, :, None, None, None] + first[:, None, :, None, None]
                       + second[:, None, None, :, None] + third[:, None, None, None, :])
            forward = []
            weights = []
            for transitions, emission in zip(matrices, emissions):
                weight = emission[:, :, phase_index][:, :, :, phase_index][
                    :, :, :, :, phase_index
                ]
                weights.append(weight)
                message = move_log(message, transitions) + weight
                message -= message.amax(dim=(1, 2, 3, 4), keepdim=True)
                forward.append(message)

            future = th.zeros_like(message)
            for visit in reversed(range(visits)):
                joint = forward[visit] + future
                joint -= joint.amax(dim=(1, 2, 3, 4), keepdim=True)
                record(joint.exp(), indices, visit)
                if visit:
                    future = move_log(future + weights[visit], matrices[visit], backward=True)
                    future -= future.amax(dim=(1, 2, 3, 4), keepdim=True)

        for begin in range(0, wells, 24):
            end = min(begin + 24, wells)
            indices = np.arange(begin, end)
            factors = (prior[0].expand(end - begin, -1), *(p[begin:end] for p in prior[1:]))
            supports = [p > 0 for p in factors]
            message = outer(factors)
            forward, emissions, weights = [], [], []
            log_evidence = th.zeros(end - begin, dtype=message.dtype)
            for visit, transitions in enumerate(matrices):
                supports = [
                    (support[:, :, None] & (matrix > 0)).any(dim=1)
                    for support, matrix in zip(supports, transitions)
                ]
                emission = likelihood(abundance[begin:end], counts[begin:end, visit],
                                      visit, supports)
                emissions.append(emission)
                weight = emission.exp()[:, :, :, None, :, None, :, None]
                weights.append(weight)

                predicted = move(message, transitions)
                message = (predicted.reshape(-1, *activity_shape) * weight).reshape(
                    -1, *state_shape
                )
                scale = message.sum(dim=(1, 2, 3, 4), keepdim=True)
                log_evidence += scale.flatten().log()
                message /= scale.clamp_min(tiny)
                forward.append(message)

            future = th.ones_like(message)
            for visit in reversed(range(visits)):
                record(forward[visit] * future, indices, visit)
                if visit:
                    weighted_future = future.reshape(-1, *activity_shape) * weights[visit]
                    future = move(weighted_future.reshape(-1, *state_shape),
                                  matrices[visit], backward=True)
                    future /= future.amax(dim=(1, 2, 3, 4), keepdim=True).clamp_min(tiny)

            difficult = th.where(log_evidence < -500)[0]
            for group in difficult.split(4):
                if group.numel():
                    recover_in_log_space(indices[group.numpy()], [p[group] for p in factors],
                                         [emission[group] for emission in emissions])
        return cell, capture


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
