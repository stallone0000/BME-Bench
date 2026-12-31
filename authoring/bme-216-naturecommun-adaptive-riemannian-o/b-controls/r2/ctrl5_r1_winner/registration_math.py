"""Numerical routines for bead fitting and deformation maps."""

import math

import torch
from torch.nn import functional as F


def sample(volume, grid):
    return F.grid_sample(volume, grid, padding_mode="border", align_corners=True)


def map_grid(field):
    axes = [torch.linspace(-1, 1, n, device=field.device) for n in field.shape[:3]]
    z, y, x = torch.meshgrid(*axes, indexing="ij")
    grid = torch.stack((x, y, z), dim=-1)[None]
    gain = field.new_tensor([2 / (n - 1) for n in field.shape[:3][::-1]])
    mask = (grid[0].abs() < 1).all(dim=-1, keepdim=True)
    return grid, gain, mask


def volume_ok(field):
    dx = field[:, :, 1:] - field[:, :, :-1]
    dy = field[:, 1:] - field[:, :-1]
    dz = field[1:] - field[:-1]
    dx[..., 0] += 1
    dy[..., 1] += 1
    dz[..., 2] += 1
    ends = (slice(None, -1), slice(1, None))
    checks = []
    for z in ends:
        for y in ends:
            first = dx[z, y, :]
            for x in ends:
                second = dy[z, :, x]
                third = dz[:, y, x]
                determinant = (torch.linalg.cross(first, second) * third).sum(dim=-1)
                checks.append(((determinant >= .055) & (determinant <= 5.95)).all())
    return torch.stack(checks).all().item()


def safe_step(field, target):
    delta = target - field
    delta = delta * (.649 / delta.norm(dim=-1, keepdim=True).clamp_min(.649))
    candidate = field + delta
    for _ in range(9):
        if volume_ok(candidate):
            return candidate
        delta = delta * .5
        candidate = field + delta
    return field.clone()


def solve(design, response, weights, penalty, drift_penalty=None, drift_start=0):
    transpose = (design * weights[:, None]).T.contiguous()
    normal = transpose @ design
    normal.diagonal().add_(penalty)
    if drift_penalty is not None:
        normal[drift_start:, drift_start:] += drift_penalty
    lower, _ = torch.linalg.cholesky_ex(normal)
    rhs = transpose @ response
    return torch.cholesky_solve(rhs, lower)


def depth_design(z, depth, uncertainty=None):
    slices = torch.arange(depth, device=z.device)
    if uncertainty is None:
        return (1 - (z[:, None].clamp(0, depth - 1) - slices).abs()).clamp_min(0)
    return (
        (2 / 3) * depth_design(z, depth)
        + (1 / 6) * depth_design(z - math.sqrt(3) * uncertainty, depth)
        + (1 / 6) * depth_design(z + math.sqrt(3) * uncertainty, depth)
    )


def eye_differences(depth, ref):
    eye = torch.eye(depth, device=ref.device)
    first = eye[1:] - eye[:-1]
    return first[1:] - first[:-1]


class BeadFit:
    def __init__(self, tracks, shape):
        self.shape = shape
        self.depth = shape[0]

        points = tracks.flatten(0, 1)
        self.xyz = points[:, :3]
        self.shifts = points[:, 3:] - self.xyz
        self.limits = tracks.new_tensor(shape[::-1]) - 1
        mode = torch.arange(1, 12, device=tracks.device)
        candidates = torch.cartesian_prod(mode, mode, mode)
        self.modes = candidates[candidates.square().sum(dim=-1) <= 121]
        self.width = len(mode)
        frequency = self.modes.float().square().sum(dim=-1) / 20
        self.penalty = 9.1 * frequency.pow(3.65) + .035 * frequency + .015
        self.features = self._features(self.xyz)
        self.diff = eye_differences(self.depth, tracks)
        bins = torch.arange(self.depth, device=tracks.device)
        distance = (self.xyz[:, 2, None] - bins).abs()
        windows = (1 - distance / 4.5).clamp_min(0)
        self.windows = self._by_channel(windows)
        self.window_norm = self.windows.sum(0).clamp_min(1e-6)

        axial = self.shifts[:, 2:]
        weights = torch.ones_like(axial[:, 0])
        axial_penalty = self.penalty
        for iteration in range(7):
            axial_model = solve(self.features, axial, weights, axial_penalty)
            residual_z = (axial - self.features @ axial_model)[:, 0]
            sigma_z = self._noise(residual_z.abs(), .035)
            if iteration < 2:
                weights = (1 + (residual_z / (2 * sigma_z)).square()).rsqrt()
            else:
                weights = self._inliers((residual_z / sigma_z).square())
                axial_penalty = self.penalty * (sigma_z.median() / .14).square().clamp(.55, 2)
        self.axial_model = axial_model
        self.z_weights = weights
        predicted_z = self.xyz[:, 2] + (self.features @ axial_model)[:, 0]
        self.z_uncertainty = (.026 + .23 * sigma_z).clamp(.035, .16)
        # Independent localization in z is useful where the tissue fit is uncertain.
        measured_residual = residual_z.clamp(-2 * sigma_z, 2 * sigma_z)
        self.z = predicted_z + .06 * weights * measured_residual

        depths = self._depths(self.z)
        design = torch.cat((self.features, depths), dim=1)
        offsets = tracks.new_zeros(2, self.depth, 2)
        xy = self.shifts[:, :2]
        weights = self.z_weights
        drift_ridge = tracks.new_full((2 * self.depth,), .017)
        tissue_ridge = self.penalty
        slope_design = self._by_channel(
            (depth_design(self.z + .15, self.depth) -
             depth_design(self.z - .15, self.depth)) / .30
        )
        for iteration in range(10):
            regularizer = self._regularizer(offsets, iteration)
            ridge = torch.cat((tissue_ridge, drift_ridge))
            model = solve(design, xy, weights, ridge, regularizer, self.features.shape[1])
            offsets = model[-2 * self.depth:].reshape(2, self.depth, 2)
            error = (design @ model - xy).square().sum(-1)
            sigma_xy = self._noise((.5 * error).sqrt(), .045, radial=True)
            drift_slope = slope_design @ offsets.reshape(-1, 2)
            variance = sigma_xy.square() + .5 * drift_slope.square().sum(-1) * self.z_uncertainty.square()
            normalized = error / variance
            if iteration < 2:
                reliability = (1 + normalized / 5).rsqrt()
            else:
                reliability = self._inliers(normalized)
                tissue_ridge = self.penalty * (sigma_xy.median() / .16).square().clamp(.55, 2)
            local_precision = (sigma_xy.median().square() / variance).clamp(.28, 2.8)
            weights = self.z_weights * reliability * local_precision

        self.weights = weights
        self.xy_model = model[:-2 * self.depth]
        self.offsets = offsets.clamp(-3, 3)

    def _features(self, xyz):
        # Track predictions use the same trilinear extension as the dense map.
        low = xyz.floor()
        fraction = (xyz - low)[:, None, :]
        phase = math.pi * self.modes / self.limits
        left = torch.sin(low[:, None, :] * phase)
        right = torch.sin((low + 1)[:, None, :] * phase)
        return torch.lerp(left, right, fraction).prod(dim=-1)

    def _by_channel(self, values):
        channels = values.reshape(2, -1, self.depth)
        zeros = torch.zeros_like(channels[0])
        return torch.cat(
            (torch.cat((channels[0], zeros), dim=1),
             torch.cat((zeros, channels[1]), dim=1)),
            dim=0,
        )

    def _depths(self, z):
        return self._by_channel(depth_design(z, self.depth, self.z_uncertainty))

    @staticmethod
    def _inliers(error):
        # A Gaussian core and a broad contamination component give bounded influence.
        return torch.sigmoid(5.4 - .5 * error).clamp_min(.0005)

    def _noise(self, residual, floor, radial=False):
        median_factor = .83255 if radial else .67449
        global_sigma = (residual.median() / median_factor).clamp_min(floor)
        # Winsorize before pooling across neighboring slices so gross mismatches
        # do not inflate the local noise estimate.
        cap = 1.8 if radial else 2.2
        bounded = torch.minimum(residual.square(), (cap * global_sigma).square())
        mean_square = (bounded @ self.windows) / self.window_norm
        correction = 1.10 if radial else 1.06
        local = (self.windows @ (mean_square.sqrt() * correction))
        local = local / self.windows.sum(-1).clamp_min(1e-6)
        return (.22 * global_sigma + .78 * local).clamp_min(floor).clamp(
            .57 * global_sigma, 2.1 * global_sigma
        )

    def _regularizer(self, offsets, iteration):
        curvature = self.diff @ offsets
        magnitude = curvature.square().mean(dim=-1)
        if iteration == 0:
            strength = torch.full_like(magnitude, 3.0)
        else:
            # Large second differences can represent a real slip rather than noise.
            jitter = magnitude.sqrt().median(dim=1, keepdim=True).values
            knee = (.16 + .55 * jitter).clamp(max=.4)
            strength = .035 + 3.5 / (1 + magnitude / knee.square()).pow(1.3)
        block = self.diff.T @ (strength[..., None] * self.diff)
        return torch.block_diag(block[0], block[1])

    def tissue(self, field):
        coeff = torch.cat((self.xy_model, self.axial_model), dim=-1)
        cube = coeff.new_zeros((self.width, self.width, self.width, 3))
        x, y, z = (self.modes - 1).unbind(dim=-1)
        cube[z, y, x] = coeff
        bases = []
        modes = torch.arange(1, self.width + 1, device=field.device)
        for size in field.shape[:3]:
            position = torch.linspace(0, math.pi, size, device=field.device)
            bases.append(torch.sin(position[:, None] * modes))
        bz, by, bx = bases
        dense = torch.einsum("dk,kjic->djic", bz, cube)
        dense = torch.einsum("hj,djic->dhic", by, dense)
        return torch.einsum("wi,dhic->dhwc", bx, dense)

    def recalibrate(self, correction):
        # Update the detector fit only for motion changes supported by the image.
        z = self.z + correction[:, 2]
        depths = self._depths(z)
        fitted_xy = self.features @ self.xy_model + correction[:, :2]
        response = self.shifts[:, :2] - fitted_xy
        regularizer = self._regularizer(self.offsets, 1)
        prior = self.offsets.reshape(-1, 2)
        response = response - depths @ prior
        penalty = response.new_full((prior.shape[0],), 2.0)
        adjustment = solve(depths, response, self.weights, penalty, regularizer)
        return (prior + adjustment).reshape_as(self.offsets).clamp(-3, 3)


def smooth_force(gradient, scale):
    # Odd extension implements homogeneous displacement at all six faces.
    x = gradient.movedim(-1, 0)[None].contiguous()
    for axis in range(3):
        dim = axis + 2
        size = x.shape[dim]
        sigma = min(2.6, .65 + (size - 1) / 25) if scale == 1 else (.95 if scale == 4 else 1.3)
        width = min(math.ceil(2.5 * sigma), size - 1)
        positions = torch.arange(-width, width + 1, device=x.device)
        weights = torch.softmax(-.5 * (positions / sigma).square(), dim=0)
        lo = -x.narrow(dim, 1, width).flip((dim,))
        hi = -x.narrow(dim, x.shape[dim] - width - 1, width).flip((dim,))
        shape = [3, 1, 1, 1, 1]
        shape[dim] = 2 * width + 1
        kernel = weights.expand(3, -1).reshape(shape).contiguous()
        x = F.conv3d(torch.cat((lo, x, hi), dim=dim), kernel, groups=3)
    return x[0].movedim(0, -1).contiguous()


def inverse_map(field, spacing):
    base, gain, mask = map_grid(field)
    forward_grid = (base + field[None] * gain).contiguous()
    source = field.movedim(-1, 0)[None].contiguous()
    reverse = -field
    for _ in range(17):
        at_reverse = sample(source, base + reverse[None] * gain)[0].movedim(0, -1)
        reverse = (.2 * reverse - .8 * at_reverse) * mask
    initial = reverse

    # Solve the two composition residuals together. One residual is linear
    # in the inverse samples. The other has the Jacobian of the forward map.
    backward = torch.ops.aten.grid_sampler_3d_backward.default
    physical = field.new_tensor(spacing)
    dim_scale = physical / physical.mean()

    def adjoint(value, template):
        channels = value.movedim(-1, 0)[None].contiguous()
        result, _ = backward(channels, template, forward_grid, 0, 1, True, [True, False])
        return result[0].movedim(0, -1)

    for _ in range(2):
        template = reverse.movedim(-1, 0)[None].contiguous()
        reverse_grid = (base + reverse[None] * gain).contiguous()
        rows = []
        for component in range(3):
            selector = torch.zeros_like(source)
            selector[:, component].fill_(1)
            _, derivative = backward(selector, source, reverse_grid, 0, 1, True, [False, True])
            row = derivative[0] * gain * (dim_scale[component] / dim_scale)
            row[..., component] += 1
            rows.append(row)
        jac = torch.stack(rows, dim=-2)
        local_normal = jac.transpose(-1, -2) @ jac
        residual_forward = (field + sample(template, forward_grid)[0].movedim(0, -1)) * dim_scale
        residual_reverse = (reverse + sample(source, reverse_grid)[0].movedim(0, -1)) * dim_scale
        rhs = -(adjoint(residual_forward, template)
                + (jac.transpose(-1, -2) @ residual_reverse[..., None])[..., 0]) * mask

        delta = torch.zeros_like(reverse)
        error = rhs
        direction = error
        norm = error.square().sum()
        for _ in range(9):
            values = sample(direction.movedim(-1, 0)[None].contiguous(), forward_grid)
            product = adjoint(values[0].movedim(0, -1), template)
            product = (product + (local_normal @ direction[..., None])[..., 0]
                       + .005 * direction) * mask
            alpha = norm / (direction * product).sum().clamp_min(1e-24)
            delta = delta + alpha * direction
            error = error - alpha * product
            next_norm = error.square().sum()
            direction = error + (next_norm / norm.clamp_min(1e-24)) * direction
            norm = next_norm
        reverse = (reverse + delta / dim_scale) * mask

    for _ in range(6):
        if volume_ok(reverse):
            return reverse.contiguous()
        reverse = .5 * (reverse + initial)
    reverse = initial
    while not volume_ok(reverse):
        reverse = reverse * .8
    return reverse.contiguous()
