"""Fit a cyclic ventricular model and render the three output fields."""

import math

import torch

from operators import fft2c_mri


_HARMONICS = 6
_R = 2 * _HARMONICS + 1
_PHASE = 2 * _R
_GAIN = _PHASE + 6
_RATIO = _GAIN + 6
_WIDTH = _RATIO + 1
_PROFILE = _WIDTH + 2
_FLOW = _PROFILE + 1
_GHOST = _FLOW + 4
_COUNT = _GHOST + 2


def _smooth_cycle(values):
    return (0.5 * values + 0.23 * (values.roll(1, 2) + values.roll(-1, 2))
            + 0.02 * (values.roll(2, 2) + values.roll(-2, 2)))


def _calibrate(data, columns, y):
    """Estimate the polarity mismatch near DC, shared across slices."""
    center = data.shape[-2] // 2
    def column(k):
        return (data * (columns[..., None, :] == center + k)).sum(-1)

    # The even component of the adjacent pair roughly tracks the central
    # projection. Fit a circular regression, allowing an independent jump
    # on any frame and downweighting the background.
    product = ((column(-1) + column(1)) * column(0).conj()).sum(1, keepdim=True)
    u = y[:, 0] / 8
    weight = product.abs()
    mass = weight.sum(-1, keepdim=True).clamp_min(1.e-7)
    mean = (weight * u).sum(-1, keepdim=True) / mass
    centered = u - mean
    slope = ((product[..., 1:] * product[..., :-1].conj()).sum(-1, keepdim=True).angle() * 8)
    for _ in range(2):
        corrected = product * torch.exp(-1j * slope * centered)
        phase = corrected.sum(-1, keepdim=True).angle()
        error = (corrected * torch.exp(-1j * phase)).imag
        slope = slope + (error * centered).sum(-1, keepdim=True) / (
            weight * centered.square()).sum(-1, keepdim=True).clamp_min(.001)
    angle = (phase + slope * centered).unsqueeze(-1)
    return data * torch.exp(-1j * angle * columns[..., None, :].remainder(2))


def _initialize(data, columns, y, x):
    width = x.shape[-1]
    center = width // 2
    central = (columns[..., None] == center + columns.new_tensor([0, -1, 1]))
    middle, left, right = (data[..., None] * central.unsqueeze(-3)).sum(-2).unbind(-1)
    # The DC column gives the row projection. Its neighbors locate the
    # column center from the slope of Fourier phase near DC.
    yy = y[:, 0]
    window = (yy.abs() <= 13).float()
    yc_weight = middle.abs() * window
    total = yc_weight.sum(-1).clamp_min(1e-5)
    cy = (yc_weight * yy).sum(-1) / total
    variance = (yc_weight * (yy - cy[..., None]).square()).sum(-1) / total
    outer = (variance.sqrt() * 2.45).clamp(5.5, 12.0)
    lag = ((right * middle.conj() + middle * left.conj()) * window).sum(-1)
    cx = -lag.angle() * (width / (2 * math.pi))
    cy = _smooth_cycle(cy.clamp(-5, 5))
    cx = _smooth_cycle(cx.clamp(-5, 5))
    gy = ((middle[..., 1:] * middle[..., :-1].conj()) * window[1:]).sum(-1).angle()
    gy = gy.clamp(-0.4, 0.4)
    gx = ((right.abs() * window).sum(-1).clamp_min(1e-5).log()
          - (left.abs() * window).sum(-1).clamp_min(1e-5).log())
    gx = (gx / (2 * (2 * math.pi / width) * variance.clamp_min(4))).clamp(-0.4, 0.4)
    offset = (middle * torch.exp(-1j * gy[..., None] * (yy - cy[..., None])) * window).sum(-1)
    gain = total * math.sqrt(width) / (math.pi * outer.square() * (0.43 + 0.57 * 0.62**2))
    params = data.real.new_zeros(*columns.shape[:-1], _COUNT)
    params[..., 0] = outer * 0.62
    params[..., _R] = outer
    params[..., _PHASE] = offset.angle() - gy * cy - gx * cx
    params[..., _PHASE + 1] = gy * 8
    params[..., _PHASE + 2] = gx * 8
    params[..., _GAIN] = gain.clamp(0.12, 5).log()
    params[..., _RATIO] = 0.43
    params[..., _WIDTH:_PROFILE] = 0.61
    params[..., _PROFILE] = .055
    # Peripheral readout positions mainly contain acquisition noise.
    outside = data[..., :3, :].abs().square().sum(dim=(-2, -1))
    outside = outside + data[..., -3:, :].abs().square().sum(dim=(-2, -1))
    noise2 = (outside / (6 * data.size(-1))).mean(dim=(1, 2), keepdim=True)
    return params, cy, cx, noise2


def _basis(y, x, cy, cx):
    dy = y - cy[..., None, None]
    dx = x - cx[..., None, None]
    distance = (dy.square() + dx.square()).sqrt()
    angle = torch.atan2(dy, dx)
    radial = [torch.ones_like(angle)]
    for n in range(1, _HARMONICS + 1):
        radial.extend(((n * angle).cos(), (n * angle).sin()))
    dy, dx = y.expand_as(angle) / 8, x.expand_as(angle) / 8
    spatial = torch.stack((radial[0], dy, dx, dy.square(), dx * dy, dx.square()), -1)
    return distance, torch.stack(radial, -1), spatial


def _render(params, distance, radial, spatial, jacobian=False):
    count, height, width = distance.shape
    radii = torch.bmm(radial.reshape(count, -1, _R),
                      params[:, :_PHASE].reshape(count, 2, _R).transpose(1, 2))
    width_param = params[:, _WIDTH:_PROFILE].view(-1, 1, 1, 2)
    z = (radii.reshape(count, height, width, 2) - distance[..., None]) / width_param
    # Vary the edge tails while keeping the radial boundary at occupancy 1/2.
    profile = params[:, _PROFILE, None, None, None]
    limited = z.clamp(-8, 8)
    square = limited.square()
    z3 = limited * square
    tail = (-2 * profile).clamp_min(0) * square
    denominator = 1 + tail
    occupancies = (1.59577 * z + profile * z3 / denominator).sigmoid()
    p, q = occupancies.unbind(-1)
    fields = torch.bmm(spatial.reshape(count, -1, 6), torch.stack(
        (params[:, _PHASE:_GAIN],
         params[:, _GAIN:_RATIO]),
        dim=-1)).reshape(count, height, width, 2)
    phase, log_gain = fields.unbind(-1)
    gain = log_gain.clamp(-4, 3).exp()
    unit = torch.polar(gain, phase)
    ratio = params[:, _RATIO, None, None]
    # Muscle stays on the smooth background field. Blood has a distinct
    # inflow amplitude and a phase surface varying with the cardiac gate.
    flow_phase = (spatial[..., :3] * params[:, None, None, _FLOW+1:_GHOST]).sum(-1)
    blood = torch.polar(params[:, _FLOW, None, None].exp().expand_as(flow_phase), flow_phase)
    image = unit * ((blood - ratio) * p + ratio * q)
    if not jacobian:
        return p, q, image

    logistic_slope = occupancies * (1 - occupancies)
    tail_slope = profile * square * (3 + tail) / denominator.square()
    slope = logistic_slope * (1.59577 + tail_slope * (z.abs() < 8)) / width_param
    profile_slope = logistic_slope * z3 / denominator.square()
    inner = unit * (blood - ratio) * slope[..., 0]
    outer = unit * ratio * slope[..., 1]
    # Columns follow the parameter layout, and are transformed by the same
    # acquisition operator as the predicted complex image.
    varying_gain = image * ((log_gain > -4) & (log_gain < 3))
    jac = torch.cat((radial * inner[..., None], radial * outer[..., None],
                     spatial * (1j * image[..., None]), spatial * varying_gain[..., None],
                     (unit * (q - p))[..., None], (-inner * z[..., 0])[..., None],
                     (-outer * z[..., 1])[..., None],
                     (unit * ((blood - ratio) * profile_slope[..., 0]
                              + ratio * profile_slope[..., 1]))[..., None],
                     (unit * blood * p)[..., None],
                     (1j * unit * blood * p)[..., None] * spatial[..., :3]), dim=-1)
    return image, jac.permute(0, 3, 1, 2).contiguous()


def _hybrid(value):
    return fft2c_mri(value, axes=(-1,))


def _coupling(params, temporal, across_slices):
    cyclic = torch.einsum("bstp,btup->bsup", params, temporal)
    across = (params - params.mean(dim=1, keepdim=True)) * across_slices
    return cyclic + across


def _regularization(initial, noise2):
    # In each weight vector, the groups follow the parameter layout above.
    # Preserve low-frequency contour motion and pool the receive parameters
    # across frames, where the acquisition provides complementary columns.
    scales = initial.new_tensor(
        [0., .025, .025, .035, .035, .13, .13, .5, .5, 1.3, 1.3, 2., 2.] * 2
        + [0., .04, .04, 1.1, 1.1, 1.1]
        + [0., .65, .65, 2., 2.5, 2., 4., .45, .45, 1.7, 1., .06, .4, .4, .1, .1]
    )
    high = initial.new_tensor(
        [.36, .50, .50, .85, .85, 1.8, 1.8, 3.5, 3.5, 5., 5., 6., 6.] * 2
        + [0., .8, .8, 2., 2., 2.]
        + [1., 3., 3., 5., 5., 5., 6., 8., 8., 10., .35, .09, .12, .12, 0., 0.]
    )
    low = initial.new_tensor(
        [.01, .10, .10, .17, .17, .9, .9, 1.2, 1.2, 2., 2., 2., 2.] * 2
        + [0., 8., 8., 24., 24., 24.]
        + [36., 24., 24., 40., 40., 40., 120., 100., 100., 200., .25, .01, .15, .15, 0., 0.]
    )
    slice_scale = initial.new_tensor(
        [0., .02, .02, .10, .10, .32, .32, .75, .75, 1., 1., 1., 1.] * 2
        + [0., 0., 0., 0., 0., 0.]
        + [.45, 1.5, 1.5, 1.6, 1.6, 1.6, 18., 16., 16., 30., 9., .65, 3., 3., 140., 120.]
    )
    frames = initial.shape[2]
    freq = torch.fft.fftfreq(frames, device=initial.device).abs()
    profile = ((2 * freq).pow(6) * 24)[:, None] * high + (freq > 0)[:, None] * low
    gain2 = (2 * initial[..., _GAIN]).exp().mean((1, 2), keepdim=True)
    strength = ((noise2 / gain2.clamp_min(.005)) * 120).clamp(.042, 1.65) * gain2
    ridge = strength[..., None] * scales
    lag = torch.arange(frames, device=initial.device)
    kernel = (freq[:, None, None] * (lag[:, None] - lag)[None] * (2 * math.pi)).cos()
    temporal = strength[..., None] * torch.einsum("ftu,fp->tup", kernel, profile) / frames
    across_slices = strength[..., None] * slice_scale
    target = torch.zeros_like(initial)
    target[..., _RATIO] = .43
    target[..., _WIDTH:_PROFILE] = .61
    target[..., _PROFILE] = .055
    return ridge, temporal, across_slices, target


def _step(matrix, gradient, temporal, across_slices, dims):
    # Block-preconditioned conjugate gradients solve the coupled normal
    # equations independently for each subject.
    count, parameters = gradient.shape
    temporal_diag = temporal[:, :1, 0:1, :] + across_slices * (1 - 1 / dims[1])
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(temporal_diag.expand(*dims, parameters).reshape(count, parameters))
    chol, _ = torch.linalg.cholesky_ex(matrix)
    inverse = torch.cholesky_inverse(chol)

    def solve(value):
        return torch.bmm(inverse, value.unsqueeze(-1)).squeeze(-1)

    def product(value):
        cyclic = value.reshape(*dims, parameters)
        coupled = _coupling(cyclic, temporal, across_slices) - cyclic * temporal_diag
        return torch.bmm(matrix, value.unsqueeze(-1)).squeeze(-1) + coupled.reshape_as(value)

    def dot(a, b):
        return (a * b).reshape(dims[0], -1).sum(-1, keepdim=True)

    def spread(v):
        return v[:, None, None].expand(*dims, 1).reshape(count, 1)

    result = solve(gradient)
    residual = gradient - product(result)
    preconditioned = solve(residual)
    direction = preconditioned
    energy = dot(residual, preconditioned)
    for _ in range(14):
        action = product(direction)
        alpha = energy / dot(direction, action).clamp_min(1e-16)
        result = result + spread(alpha) * direction
        residual = residual - spread(alpha) * action
        preconditioned = solve(residual)
        next_energy = dot(residual, preconditioned)
        direction = preconditioned + spread(next_energy / energy.clamp_min(1e-16)) * direction
        energy = next_energy
    return result


def _fit(data, columns, y, x):
    data = _calibrate(data, columns, y)
    initial, cy, cx, noise2 = _initialize(data, columns, y, x)
    dims = initial.shape[:-1]
    n = math.prod(dims)
    h, m = data.shape[-2:]
    w = x.shape[-1]
    distance, radial, spatial = _basis(y, x, cy.reshape(n), cx.reshape(n))
    ridge, temporal, across_slices, target = _regularization(initial, noise2)
    params = initial.reshape(n, _COUNT).clone()
    data = data.reshape(n, h, m)
    columns = columns.reshape(n, m)
    idx = columns[:, None, :].expand(n, h, m)
    jac_idx = idx[:, None].expand(n, _GHOST, h, m)
    peripheral = (columns - w // 2).abs() > 1
    noise = noise2.sqrt().expand(*dims).reshape(n, 1).clamp_min(.002)
    odd = columns[:, None, :].remainder(2)
    polarity = torch.stack((odd.expand(n, h, m), odd * (y / 8)), 1)
    for it in range(36):
        image, jac = _render(params, distance, radial, spatial, jacobian=True)
        prediction = _hybrid(image).gather(-1, idx)
        # Refine the calibration against both tissues and both slices.
        drift = (params[:, _GHOST:, None, None] * polarity).sum(1)
        corrected = data * torch.exp(-1j * drift)
        cross = (corrected * prediction.conj()).sum(-2)
        power = prediction.abs().square().sum(-2)
        angle = cross.angle()
        # Small consistent offsets remain part of the image fit. Large
        # peripheral offsets are treated as acquisition phase faults.
        fault = torch.where(peripheral, angle * ((angle.abs() - .13) / .32).clamp(0., 1.), 0.)
        if it < 13:
            fault = fault * (it / 13) ** 2 * .35
        residual = corrected * torch.polar(torch.ones_like(fault), -fault)[:, None, :] - prediction
        error = residual.abs().square().mean(-2).sqrt()
        limit = noise * 2.0 + .04 * (power / h).sqrt()
        weight = torch.where(peripheral, (limit / error.clamp_min(1e-6)).clamp(.025, 1.), 1.)
        if it < 10:
            weight = weight.sqrt()
        else:
            # A mistimed line need not differ by a constant phase.
            weight = weight.square()
        jac_measured = _hybrid(jac).gather(-1, jac_idx)
        del jac
        jac_measured = torch.cat((jac_measured, polarity * (1j * prediction[:, None])), 1)
        # Project out the tangential part of a faulted line's Jacobian.
        tangent = 1j * prediction
        correlation = (jac_measured * tangent[:, None].conj()).real.sum(-2)
        suppress = ((fault.abs() / .18).clamp(0, .93) / power.clamp_min(1e-6))
        jac_measured = jac_measured - (correlation * suppress[:, None])[:, :, None] * tangent[:, None]
        sqrt_weight = weight.sqrt()
        jac_real = torch.view_as_real(jac_measured * sqrt_weight[:, None, None, :]).flatten(2)
        res_real = torch.view_as_real(residual * sqrt_weight[:, None, :]).reshape(n, -1, 1)
        half_jac = jac_real.to(torch.float16)
        matrix = torch.bmm(half_jac, half_jac.transpose(1, 2), out_dtype=torch.float32)
        gradient = torch.bmm(jac_real, res_real).squeeze(-1)
        del jac_measured, jac_real, half_jac
        matrix.diagonal(dim1=-2, dim2=-1).add_(
            ridge.expand(*dims, _COUNT).reshape(n, _COUNT)
            + matrix.diagonal(dim1=-2, dim2=-1) * (.10 if it < 4 else .018 if it < 12 else .0017)
            + .0008)
        centered = params.reshape_as(initial) - target
        penalty = _coupling(centered, temporal, across_slices) + centered * ridge
        gradient = gradient - penalty.reshape_as(params)
        delta = _step(matrix, gradient, temporal, across_slices, dims)
        delta = delta.nan_to_num(nan=0., posinf=0., neginf=0.)
        shape_scale = 1.5 / delta[:, :_PHASE].abs().amax(1, keepdim=True).clamp_min(1.5)
        receive_scale = .65 / delta[:, _PHASE:_RATIO].abs().amax(1, keepdim=True).clamp_min(.65)
        scale = torch.minimum(shape_scale, receive_scale)
        params.add_(delta * scale * (.80 if it < 8 else .87))
        params[:, :_PHASE].clamp_(-3., 14.)
        params[:, 0].clamp_(2., 10.)
        params[:, _R].clamp_(4.5, 14.)
        params[:, _GAIN].clamp_(-2.5, 1.8)
        params[:, _GAIN+1:_RATIO].clamp_(-.75, .75)
        params[:, _RATIO].clamp_(.22, .68)
        params[:, _WIDTH:_PROFILE].clamp_(.27, 1.25)
        params[:, _PROFILE].clamp_(-.12, .70)
        params[:, _FLOW].clamp_(-.5, .5)
        params[:, _FLOW+1:_GHOST].clamp_(-1.85, 1.85)
        params[:, _GHOST:].clamp_(-.65, .65)

    p, q, image = _render(params, distance, radial, spatial)
    return p.reshape(*dims, h, w), q.reshape(*dims, h, w), image.reshape(*dims, h, w), cy, cx


def _neighbors(mask):
    result = torch.zeros_like(mask)
    result[..., 1:, :] |= mask[..., :-1, :]
    result[..., :-1, :] |= mask[..., 1:, :]
    result[..., :, 1:] |= mask[..., :, :-1]
    result[..., :, :-1] |= mask[..., :, 1:]
    return result


def _anatomy(p, q, cy, cx, y, x):
    # Grow four-connected interiors from the common seed. Start the outer
    # region with the entire axial dilation of the retained cavity.
    seed = (y == cy.round()[..., None, None]) & (x == cx.round()[..., None, None])
    inner_allowed = (y > y.min() + 1) & (y < y.max() - 1) & (x > x.min() + 1) & (x < x.max() - 1)
    outer_allowed = (y > y.min()) & (y < y.max()) & (x > x.min()) & (x < x.max())
    inner = (p >= .5) & inner_allowed
    cavity = seed
    outer = (q >= .5) & outer_allowed
    for _ in range(p.shape[-2] + p.shape[-1]):
        cavity = cavity | (_neighbors(cavity) & inner)
    epicardium = cavity | _neighbors(cavity)
    outer = outer | epicardium
    for _ in range(p.shape[-2] + p.shape[-1]):
        epicardium = epicardium | (_neighbors(epicardium) & outer)
    below_half = 0.5 - torch.finfo(p.dtype).eps / 4
    p = torch.where(cavity, p.clamp_min(.5), p.clamp_max(below_half))
    q = torch.where(epicardium, q.clamp_min(.5), q.clamp_max(below_half))
    return p, torch.maximum(p, q)


@torch.no_grad()
def decode(latent):
    data, columns, shape = latent
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    y = (torch.arange(shape[-2], device=data.device, dtype=torch.float32) - shape[-2] // 2)[:, None]
    x = torch.arange(shape[-1], device=data.device, dtype=torch.float32) - shape[-1] // 2
    parts = []
    for lines, indices in zip(data.split(14), columns.split(14)):
        p, q, image, cy, cx = _fit(lines, indices, y, x)
        p, q = _anatomy(p, q, cy, cx, y, x)
        parts.append((p, q, fft2c_mri(image)))
    return tuple(torch.cat(outputs, dim=0) for outputs in zip(*parts))
