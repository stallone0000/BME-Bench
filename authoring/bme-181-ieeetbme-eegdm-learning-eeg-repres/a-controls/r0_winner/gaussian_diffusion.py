import numpy as np
import torch as th
import enum


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    """
    Extract values from a 1-D numpy array for a batch of indices.
    :param arr: the 1-D numpy array.
    :param timesteps: a tensor of indices into the array to extract.
    :param broadcast_shape: a larger shape of K dimensions with the batch
                            dimension equal to the length of timesteps.
    :return: a tensor of shape [batch_size, 1, ...] where the shape has K dims.
    """
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].double()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res + th.zeros(broadcast_shape, device=timesteps.device)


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


class LossType(enum.Enum):
    MSE = enum.auto()  # use raw MSE loss (and KL when learning variances)
    RESCALED_MSE = (
        enum.auto()
    )  # use raw MSE loss (with RESCALED_KL when learning variances)
    KL = enum.auto()  # use the variational lower-bound
    RESCALED_KL = enum.auto()  # like KL, but rescale to estimate the full VLB

    def is_vb(self):
        return self == LossType.KL or self == LossType.RESCALED_KL

class GaussianDiffusion:
    def __init__(
        self,
        *,
        betas,
        model_mean_type,
        model_var_type,
        loss_type
    ):

        self.model_mean_type = model_mean_type
        self.model_var_type = model_var_type
        self.loss_type = loss_type

        # Use float64 for accuracy.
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

        # calculations for diffusion q(x_t | x_{t-1}) and others
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = np.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        self.posterior_variance = (
            betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain
        self.posterior_log_variance_clipped = np.log(
            np.append(self.posterior_variance[1], self.posterior_variance[1:])
        ) if len(self.posterior_variance) > 1 else np.array([])

        self.posterior_mean_coef1 = (
            betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        )

    def q_mean_variance(self, x_start, t):
        """
        Get the distribution q(x_t | x_0).
        :param x_start: the [N x C x ...] tensor of noiseless inputs.
        :param t: the number of diffusion steps (minus 1). Here, 0 means one step.
        :return: A tuple (mean, variance, log_variance), all of x_start's shape.
        """
        mean = _extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
        variance = _extract_into_tensor(1.0 - self.alphas_cumprod, t, x_start.shape)
        log_variance = _extract_into_tensor(self.log_one_minus_alphas_cumprod, t, x_start.shape)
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
            + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise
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

    def p_mean_variance(self, model, x, t, clip_denoised=True, denoised_fn=None, model_kwargs=None):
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
        model_output = model(x, t, **model_kwargs)
        if isinstance(model_output, tuple):
            model_output, extra = model_output
        else:
            extra = None

        if self.model_var_type in [ModelVarType.LEARNED, ModelVarType.LEARNED_RANGE]:
            assert model_output.shape == (B, C * 2, *x.shape[2:])
            model_output, model_var_values = th.split(model_output, C, dim=1)
            min_log = _extract_into_tensor(self.posterior_log_variance_clipped, t, x.shape)
            max_log = _extract_into_tensor(np.log(self.betas), t, x.shape)
            # The model_var_values is [-1, 1] for [min_var, max_var].
            frac = (model_var_values + 1) / 2
            model_log_variance = frac * max_log + (1 - frac) * min_log
            model_variance = th.exp(model_log_variance)
        else:
            model_variance, model_log_variance = {
                # for fixedlarge, we set the initial (log-)variance like so
                # to get a better decoder log likelihood.
                ModelVarType.FIXED_LARGE: (
                    np.append(self.posterior_variance[1], self.betas[1:]),
                    np.log(np.append(self.posterior_variance[1], self.betas[1:])),
                ),
                ModelVarType.FIXED_SMALL: (
                    self.posterior_variance,
                    self.posterior_log_variance_clipped,
                ),
            }[self.model_var_type]
            model_variance = _extract_into_tensor(model_variance, t, x.shape)
            model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        def process_xstart(x):
            if denoised_fn is not None:
                x = denoised_fn(x)
            if clip_denoised:
                return x.clamp(-1, 1)
            return x

        if self.model_mean_type == ModelMeanType.START_X:
            pred_xstart = process_xstart(model_output)
        else:
            pred_xstart = process_xstart(
                self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
            )
        model_mean, _, _ = self.q_posterior_mean_variance(x_start=pred_xstart, x_t=x, t=t)

        assert model_mean.shape == model_log_variance.shape == pred_xstart.shape == x.shape
        return {
            "mean": model_mean,
            "variance": model_variance,
            "log_variance": model_log_variance,
            "pred_xstart": pred_xstart,
            "extra": extra,
        }

    def _predict_xstart_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (
            _extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
            - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps
        )

    # BEGIN SUBMISSION
    def condition(self, spec, code, x, t):
        """Return epsilon and (within-patch covariance, lag-one covariance, clock probabilities)."""
        patches = len(code)
        dimensions = spec["B"].shape[-1]
        span = spec["B"].reshape(-1, dimensions)
        q = self.alphas_cumprod[t]
        signal_scale, noise_scale = np.sqrt(q), np.sqrt(1 - q)

        source_precision, source_natural, source_offset = _unpack_source_likelihood(
            code, len(spec["mix"]), dimensions
        )
        identity = np.eye(dimensions)
        prior_factor = np.linalg.cholesky(spec["prior"])
        inverse_prior_factor = np.linalg.solve(
            prior_factor, np.broadcast_to(identity, prior_factor.shape)
        )
        prior_precision = inverse_prior_factor.swapaxes(-1, -2) @ inverse_prior_factor

        # Integrate out s separately for every (neural regime, contact).
        # Orthogonal target components have the same likelihood in all states.
        target_natural = signal_scale / (1 - q) * (x.reshape(patches, -1) @ span)
        precision = (
            source_precision[:, None] + prior_precision[None, :, None]
            + q / (1 - q) * identity
        )
        natural = source_natural[:, None] + target_natural[:, None, None]
        factor = np.linalg.cholesky(precision)
        inverse_factor = np.linalg.solve(factor, np.broadcast_to(identity, factor.shape))
        whitened_natural = inverse_factor @ natural[..., None]
        means = (inverse_factor.swapaxes(-1, -2) @ whitened_natural)[..., 0]
        conditional_cov = inverse_factor.swapaxes(-1, -2) @ inverse_factor
        log_emission = (
            source_offset[:, None]
            - np.log(np.diagonal(prior_factor, axis1=-2, axis2=-1)).sum(-1)[None, :, None]
            - np.log(np.diagonal(factor, axis1=-2, axis2=-1)).sum(-1)
            + .5 * np.sum(whitened_natural[..., 0]**2, axis=-1)
        )

        state_prob, pair_prob = _smooth_clocks(spec, log_emission)
        label_prob = state_prob.sum(axis=(3, 4))
        clocks = state_prob.sum(axis=(1, 2))
        mean = np.einsum("pab,pabd->pd", label_prob, means)
        centered = means - mean[:, None, None]
        within = (
            np.einsum("pab,pabde->pde", label_prob, conditional_cov)
            + np.einsum("pab,pabd,pabe->pde", label_prob, centered, centered)
        )
        # Conditional on a path the source vectors are independent across
        # patches. Only the coupled posterior label means contribute here.
        centered = centered.reshape(patches, -1, dimensions)
        lag = centered[:-1].swapaxes(-1, -2) @ pair_prob @ centered[1:]
        clean = (mean @ span.T).reshape(x.shape)
        eps = (x - signal_scale * clean) / noise_scale
        return eps, (within, lag, clocks)


def _pack_source_likelihood(precision, natural, offset):
    """Serialize the symmetric information matrices and likelihood offsets."""
    patches, contacts, dimensions = natural.shape
    lower = np.tril_indices(dimensions)
    stats = np.concatenate((precision[..., lower[0], lower[1]], natural, offset[..., None]), axis=-1)
    code = np.zeros((patches, 512))
    code[:, :contacts * stats.shape[-1]] = stats.reshape(patches, -1)
    return code


def _unpack_source_likelihood(code, contacts, dimensions):
    lower = np.tril_indices(dimensions)
    triangle_size = len(lower[0])
    width = triangle_size + dimensions + 1
    stats = code[:, :contacts * width].reshape(len(code), contacts, width)
    precision = np.empty((len(code), contacts, dimensions, dimensions))
    precision[..., lower[0], lower[1]] = stats[..., :triangle_size]
    precision[..., lower[1], lower[0]] = stats[..., :triangle_size]
    return precision, stats[..., triangle_size:-1], stats[..., -1]


def _clock_transition(duration, jump):
    """Index by old label, old opposite label, old length, new label, new length."""
    labels, _, lengths = duration.shape
    transition = np.zeros((labels, labels, lengths, labels, lengths))
    transition[:, :, 0] = jump[..., None] * duration.transpose(1, 0, 2)[None]
    for label in range(labels):
        transition[label, :, 1:, label, :-1] = np.eye(lengths - 1)
    return transition


def _log_group_sum(values, groups, size):
    """Sparse log-sum-exp, including groups with no reachable states."""
    peaks = np.full(size, -np.inf)
    np.maximum.at(peaks, groups, values)
    offsets = np.where(np.isfinite(peaks), peaks, 0.)
    sums = np.bincount(groups, np.exp(values - offsets[groups]), minlength=size)
    np.log(sums, out=peaks, where=sums > 0)
    return peaks + offsets


def _smooth_clocks(spec, log_emission):
    from scipy.special import logsumexp

    patches, regimes, contacts = log_emission.shape
    durations = spec["duration"]
    lengths = durations.shape[-1]
    label_count = regimes * contacts
    state_count = label_count * lengths**2
    neural = _clock_transition(durations[0], spec["jump"][0])
    contact = _clock_transition(durations[1], spec["jump"][1]).swapaxes(0, 1)
    # Old axes are (a, b, i, j) and new axes are (A, B, I, J).
    # Both renewal tables are indexed by the old opposite label.
    transitions = (
        neural[:, :, :, None, :, None, :, None]
        * contact[:, :, None, :, None, :, None, :]
    ).reshape(state_count, state_count)
    old, new = np.nonzero(transitions)
    log_transition = np.log(transitions[old, new])
    state_label = np.arange(state_count) // lengths**2
    pair_group = state_label[old] * label_count + state_label[new]

    initial = (
        spec["start"][:, :, None, None] * durations[0, :, :, :, None]
        * durations[1].swapaxes(0, 1)[:, :, None, :]
    ).reshape(-1)
    emission = log_emission.reshape(patches, label_count)[:, state_label]
    emission -= np.max(emission, axis=1, keepdims=True)
    forward = np.empty((patches, state_count))
    log_initial = np.log(initial, out=np.full_like(initial, -np.inf), where=initial > 0)
    forward[0] = log_initial + emission[0]
    forward[0] -= logsumexp(forward[0])
    for patch in range(1, patches):
        forward[patch] = emission[patch] + _log_group_sum(
            forward[patch - 1, old] + log_transition, new, state_count
        )
        forward[patch] -= logsumexp(forward[patch])

    state_prob = np.empty_like(forward)
    state_prob[-1] = np.exp(forward[-1])
    pair_prob = np.empty((patches - 1, label_count, label_count))
    backward = np.zeros(state_count)
    for patch in range(patches - 2, -1, -1):
        incoming = log_transition + (emission[patch + 1] + backward)[new]
        edge = forward[patch, old] + incoming
        edge -= np.max(edge)
        pair = np.bincount(pair_group, np.exp(edge), minlength=label_count**2)
        pair_prob[patch] = pair.reshape(label_count, label_count) / pair.sum()
        backward = _log_group_sum(incoming, old, state_count)
        backward -= np.max(backward)
        marginal = forward[patch] + backward
        state_prob[patch] = np.exp(marginal - logsumexp(marginal))

    return state_prob.reshape(patches, regimes, contacts, lengths, lengths), pair_prob
