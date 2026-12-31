# 11
cat > _registration_geometry.py <<'PY'
"""Smooth displacement updates and inverse fitting on a clamped voxel lattice."""

import math

import torch
from torch.nn import functional as F


def _axis_product(value, matrix, axis):
    return (value.movedim(axis, -1) @ matrix).movedim(-1, axis)


class SmoothUpdate:
    def __init__(self, field, spacing, scale):
        self.bases = []
        frequencies = []
        for size, pitch in zip(field.shape[:3], reversed(spacing)):
            modes = torch.arange(1, min(size - 2, 13) + 1, device=field.device,
                                 dtype=field.dtype)
            points = torch.arange(1, size - 1, device=field.device, dtype=field.dtype)
            basis = (points[:, None] * modes * (math.pi / (size - 1))).sin()
            self.bases.append(basis * math.sqrt(2 / (size - 1)))
            cutoff = min(5.4, max(3.2, (size - 1) * pitch / 2.0))
            if scale == 4:
                cutoff *= 0.83
            frequencies.append((modes / cutoff).square())
        z, y, x = frequencies
        frequency = z[:, None, None] + y[None, :, None] + x[None, None, :]
        self.stiffness = frequency.square()[..., None]
        # The sensor multiplies its mean differential by the window divisor's reciprocal.
        window = 3 if scale == 4 else 5
        self.initial_curvature = 0.23 / window**3
        self.history = []
        self.previous = None

    def analyze(self, field):
        value = field[1:-1, 1:-1, 1:-1]
        for axis, basis in enumerate(self.bases):
            value = _axis_product(value, basis, axis)
        return value

    def synthesize(self, value):
        for axis, basis in enumerate(self.bases):
            value = _axis_product(value, basis.T, axis)
        return F.pad(value, (0, 0, 1, 1, 1, 1, 1, 1))

    def direction(self, position, gradient):
        gradient = gradient + (0.085 * self.initial_curvature) * self.stiffness * position
        metric = 1 + 0.65 * self.stiffness
        if self.previous is not None:
            old_position, old_gradient = self.previous
            displacement = position - old_position
            difference = gradient - old_gradient
            curvature = (displacement * difference).sum()
            length = (metric * displacement.square()).sum()
            reliable = curvature > 0.12 * self.initial_curvature * length
            if bool(reliable & (length > 1e-12)):
                self.history.append((displacement, difference, curvature.reciprocal()))
                self.history = self.history[-6:]
        self.previous = position, gradient
        residual = gradient
        coefficients = []
        for displacement, difference, rho in reversed(self.history):
            alpha = rho * (displacement * residual).sum()
            residual = residual - alpha * difference
            coefficients.append(alpha)
        curvature = self.initial_curvature
        if self.history:
            _, difference, rho = self.history[-1]
            estimate = rho * (difference.square() / metric).sum()
            curvature = estimate.clamp(0.25 * curvature, 5.0 * curvature)
        direction = residual / (curvature * metric)
        for (displacement, difference, rho), alpha in zip(self.history, reversed(coefficients)):
            beta = rho * (difference * direction).sum()
            direction = direction + (alpha - beta) * displacement
        return -direction


def _determinant(x, y, z):
    return (torch.cross(x, y, dim=-1) * z).sum(dim=-1)


def _valid_volume(field, lower, upper):
    x = field[:, :, 1:] - field[:, :, :-1]
    y = field[:, 1:] - field[:, :-1]
    z = field[1:] - field[:-1]
    x[..., 0].add_(1)
    y[..., 1].add_(1)
    z[..., 2].add_(1)

    def corners(a, axis):
        lo = a.narrow(axis, 0, a.shape[axis] - 1)
        hi = a.narrow(axis, 1, a.shape[axis] - 1)
        return torch.stack((lo, hi), dim=0)

    # Test the eight selections of incident edges, with corner axes ordered z,y,x.
    x = corners(corners(x, 0), 2).transpose(0, 1).unsqueeze(2)
    y = corners(corners(y, 0), 3).transpose(0, 1).unsqueeze(1)
    z = corners(corners(z, 1), 3).transpose(0, 1).unsqueeze(0)
    x, y, z = torch.broadcast_tensors(x, y, z)
    determinant = _determinant(x, y, z)
    return bool(((determinant >= lower) & (determinant <= upper)).all())


def advance(update, field, gradient, scale, index, count):
    position = update.analyze(field)
    direction = update.direction(position, update.analyze(gradient))
    # Smaller trust regions at fine sampling and near the end of each level
    # help with changes in the image differential at interpolation knots.
    limit = {4: 0.60, 2: 0.47, 1: 0.38}[scale]
    phase = index / max(1, count - 1)
    limit *= 1 - 0.56 * phase**2
    step = update.synthesize(position + direction * (0.88 - 0.30 * phase)) - field
    largest = step.square().sum(dim=-1).amax().sqrt()
    step *= (limit / largest.clamp_min(1e-12)).clamp_max(1)
    candidate = field + step
    for _ in range(7):
        if _valid_volume(candidate, 0.20, 4.7):
            return candidate
        step = step * 0.5
        candidate = field + step
    # An interpolated incoming field can already be close to the volume bound.
    if _valid_volume(field, 0.20, 4.7):
        return field.clone()
    largest = field.square().sum(dim=-1).amax().sqrt()
    return field * (1 - (0.16 / largest.clamp_min(1e-12)).clamp_max(1))


def _base_grid(field):
    axes = [torch.arange(size, dtype=field.dtype, device=field.device)
            for size in field.shape[:3]]
    return torch.stack(torch.meshgrid(*axes, indexing="ij")[::-1], dim=-1)


def _channels(value):
    return value.movedim(-1, 0).unsqueeze(0).contiguous()


def _sample(channels, points, normalization):
    grid = points * normalization - 1
    return F.grid_sample(channels, grid[None], align_corners=True,
                         padding_mode="border")[0].movedim(0, -1)


def _derivative(field, axis):
    value = field.movedim(axis, 0)
    difference = value[1:] - value[:-1]
    centered = (value[2:] - value[:-2]) * 0.5
    return torch.cat((difference[:1], centered, difference[-1:])).movedim(0, axis)


def _zero_faces(value):
    return F.pad(value[1:-1, 1:-1, 1:-1], (0, 0, 1, 1, 1, 1, 1, 1))


class SamplingAdjoint:
    """Transpose of trilinear sampling at a fixed set of points."""

    def __init__(self, points):
        depth, height, width = points.shape[:3]
        bounds = points.new_tensor((width - 1, height - 1, depth - 1))
        points = points.clamp_min(0).minimum(bounds)
        base = points.long()
        fraction = points - base
        x, y, z = base.unbind(-1)
        dx, dy, dz = fraction.unbind(-1)
        indices = []
        weights = []
        for oz, wz in enumerate((1 - dz, dz)):
            for oy, wy in enumerate((1 - dy, dy)):
                for ox, wx in enumerate((1 - dx, dx)):
                    index = (((z + oz).clamp_max(depth - 1) * height
                              + (y + oy).clamp_max(height - 1)) * width
                             + (x + ox).clamp_max(width - 1))
                    indices.append(index.flatten())
                    weights.append((wz * wy * wx).flatten())
        keys, order = torch.cat(indices).sort(stable=True)
        centers = depth * height * width
        self.source = order.remainder(centers)
        self.weights = torch.cat(weights)[order, None]
        offsets = torch.searchsorted(keys, torch.arange(centers + 1, device=keys.device))
        self.lengths = offsets.diff()

    def apply(self, field):
        values = field.reshape(-1, 3)[self.source] * self.weights
        return torch.segment_reduce(values, "sum", lengths=self.lengths, axis=0,
                                    unsafe=True).reshape(field.shape)


def _solve_columns(x, y, z, right):
    yz = torch.cross(y, z, dim=-1)
    zx = torch.cross(z, x, dim=-1)
    xy = torch.cross(x, y, dim=-1)
    det = (x * yz).sum(-1, keepdim=True).clamp_min(0.14)
    return torch.cat([(cross * right).sum(-1, keepdim=True)
                      for cross in (yz, zx, xy)], dim=-1) / det


def inverse(field, spacing):
    base = _base_grid(field)
    normalization = field.new_tensor([2 / (n - 1) for n in field.shape[:3][::-1]])
    identity = torch.eye(3, device=field.device, dtype=field.dtype)
    columns = [_derivative(field, axis) + identity[i]
               for i, axis in enumerate((2, 1, 0))]
    features = _channels(torch.cat((field, *columns), dim=-1))
    estimate = -field
    for _ in range(16):
        warped, x, y, z = _sample(features, base + estimate, normalization).split(3, dim=-1)
        increment = _solve_columns(x, y, z, estimate + warped)
        estimate = _zero_faces(estimate - increment.clamp(-1.0, 1.0))
    if not _valid_volume(estimate, 0.055, 5.95):
        # Stretch the safe interval for difficult inverse regions while keeping
        # the best available inverse as the target for the refinement below.
        for factor in (0.95, 0.85, 0.70, 0.50, 0.25, 0.0):
            safe = estimate * factor
            if _valid_volume(safe, 0.055, 5.95):
                break
    else:
        safe = estimate

    forward_points = base + field
    adjoint = SamplingAdjoint(forward_points)
    physical = field.new_tensor(spacing)
    weight = (physical / physical.mean()).square()
    forward_residual = field + _sample(_channels(estimate), forward_points, normalization)
    warped, x, y, z = _sample(features, base + estimate, normalization).split(3, dim=-1)

    def transpose(v):
        return torch.stack([(column * v).sum(dim=-1) for column in (x, y, z)], dim=-1)

    def normal(v):
        mapped = x * v[..., :1] + y * v[..., 1:2] + z * v[..., 2:3]
        sampled = _sample(_channels(v), forward_points, normalization)
        return _zero_faces(transpose(weight * mapped) + adjoint.apply(weight * sampled)
                           + 0.015 * v)

    residual = -_zero_faces(transpose(weight * (estimate + warped))
                            + adjoint.apply(weight * forward_residual))
    diagonal = torch.stack([(weight * column.square()).sum(dim=-1)
                            for column in (x, y, z)], dim=-1) + 0.45 * weight
    preconditioned = residual / diagonal
    direction = preconditioned
    product = (residual * preconditioned).sum()
    correction = torch.zeros_like(field)
    for _ in range(10):
        mapped = normal(direction)
        alpha = product / (direction * mapped).sum().clamp_min(1e-30)
        correction = correction + alpha * direction
        residual = residual - alpha * mapped
        preconditioned = residual / diagonal
        next_product = (residual * preconditioned).sum()
        direction = preconditioned + (next_product / product.clamp_min(1e-30)) * direction
        product = next_product

    target = estimate + correction
    for factor in (1.0, 0.75, 0.5, 0.25, 0.125):
        candidate = safe + factor * (target - safe)
        if _valid_volume(candidate, 0.0501, 5.999):
            return candidate
    return safe
PY
python3 - <<'PY'
from pathlib import Path
p = Path("registration.py")
head = p.read_bytes().split(b"    # Editable extension\n", 1)[0]
p.write_bytes(head + b"""    # Editable extension
    def advance(self, field, gradient, spacing, scale, index, count):
        from _registration_geometry import SmoothUpdate, advance

        if index == 0:
            self._smooth_update = SmoothUpdate(field, spacing, scale)
        return advance(self._smooth_update, field, gradient, scale, index, count)

    def inverse(self, field, spacing):
        from _registration_geometry import inverse

        return inverse(field, spacing)
""")
PY
# 25
python3 - <<'PY'
from pathlib import Path
p=Path("_registration_geometry.py")
s=p.read_text()
s=s.replace("def advance(update, field, gradient, scale, index, count):",'''def _sampling_bias(field, gradient):
    # The interpolation variance of independent voxel noise is a product of
    # quadratic functions of the fractional coordinates. Estimate the associated
    # force from neighbor differences, which attenuate the smooth motion signal.
    field = field[1:-1, 1:-1, 1:-1]
    gradient = gradient[1:-1, 1:-1, 1:-1]
    fraction = field - field.floor() - 0.5
    variance = 0.5 + 2 * fraction.square()
    template = fraction * variance.prod(dim=-1, keepdim=True) / variance
    covariance = 0
    power = 0
    for axis in range(3):
        template_difference = template.diff(dim=axis)
        gradient_difference = gradient.diff(dim=axis)
        covariance = covariance + (template_difference * gradient_difference).sum((0, 1, 2))
        power = power + template_difference.square().sum((0, 1, 2))
    strength = covariance / (power + 0.002 * field[..., 0].numel())
    return _zero_faces(F.pad(0.85 * template * strength, (0, 0, 1, 1, 1, 1, 1, 1)))


def advance(update, field, gradient, scale, index, count):''')
s=s.replace("    position = update.analyze(field)\n", "    position = update.analyze(field)\n    if scale == 1:\n        gradient = gradient - _sampling_bias(field, gradient)\n")
s=s.replace("return _zero_faces(F.pad(0.85 * template * strength, (0, 0, 1, 1, 1, 1, 1, 1)))","return F.pad(0.85 * template * strength, (0, 0, 1, 1, 1, 1, 1, 1))")
p.write_text(s)
PY
# 29
python3 - <<'PY'
from pathlib import Path
p=Path("_registration_geometry.py")
s=p.read_text()
s=s.replace("        frequencies = []","        frequencies = []\n        confidence = []")
s=s.replace("            cutoff = ","            distance = points.minimum(size - 1 - points)\n            confidence.append((distance / (3.0 if scale == 4 else 5.0)).clamp_max(1))\n            cutoff = ",1)
s=s.replace("        z, y, x = frequencies","        cz, cy, cx = confidence\n        self.confidence = (cz[:, None, None] * cy[None, :, None] * cx[None, None, :])[..., None]\n        self.confidence = 0.20 + 0.80 * self.confidence\n        z, y, x = frequencies")
s=s.replace("    def analyze(self, field):\n        value = field[1:-1, 1:-1, 1:-1]","    def analyze(self, field, weighted=False):\n        value = field[1:-1, 1:-1, 1:-1]\n        if weighted:\n            value = value * self.confidence")
s=s.replace("update.analyze(gradient))","update.analyze(gradient, weighted=True))")
p.write_text(s)
PY
# 37
sed -i 's/0.85 \* template/2.15 * template/' _registration_geometry.py
# 39
python3 - <<'PY'
from pathlib import Path
p=Path("_registration_geometry.py")
s=p.read_text()
needle="def inverse(field, spacing):"
insert="""def _interpolated_columns(field, points, normalization):
    columns = []
    for component, axis in enumerate((2, 1, 0)):
        # The derivative along an axis is constant inside the cell along that
        # axis, and bilinear in the other two coordinates.
        edges = field.diff(dim=axis)
        edge_normalization = normalization.clone()
        edge_normalization[component] = 2 / (edges.shape[axis] - 1)
        edge_points = points.clone()
        edge_points[..., component].floor_().clamp_(0, edges.shape[axis] - 1)
        column = _sample(_channels(edges), edge_points, edge_normalization)
        column[..., component].add_(1)
        columns.append(column)
    return columns


"""
s=s.replace(needle,insert+needle)
s=s.replace("        # Stretch the safe interval for difficult inverse regions while keeping\n        # the best available inverse as the target for the refinement below.","        # Find a feasible starting map if the inverse's sampled edges are\n        # too steep. Keep the original estimate for fitting the round trips.")
s=s.replace("    warped, x, y, z = _sample(features, base + estimate, normalization).split(3, dim=-1)\n\n    def transpose", "    points = base + estimate\n    warped = _sample(_channels(field), points, normalization)\n    x, y, z = _interpolated_columns(field, points, normalization)\n\n    def transpose")
p.write_text(s)
PY
# 43
sed -i 's/2.15 \* template/0.85 * template/' _registration_geometry.py
python3 - <<'PY'
from pathlib import Path
p=Path("_registration_geometry.py")
s=p.read_text().replace("        self.previous = None","        self.previous = None\n        self.anchor = self.analyze(field) if scale == 1 else None")
s=s.replace("        metric = 1 +", """        if self.anchor is not None:
            # Preserve support from the smoother acquisition level where the
            # native differential provides weak evidence for a correction.
            anchor_weight = 0.22 * self.initial_curvature / (1 + self.stiffness)
            gradient = gradient + anchor_weight * (position - self.anchor)
        metric = 1 +""")
p.write_text(s)
PY
# 49
python3 - <<'PY'
from pathlib import Path
p=Path("_registration_geometry.py")
s=p.read_text().replace("anchor_weight = 0.22","anchor_weight = 0.08")
st=s.index("    covariance = 0\n",s.index("def _sampling_bias"))
en=s.index("\n\n\ndef advance",st)
s=s[:st]+"""    covariance = torch.zeros_like(template)
    power = torch.zeros_like(template)
    for axis in range(3):
        template_difference = template.diff(dim=axis)
        gradient_difference = gradient.diff(dim=axis)
        covariance.narrow(axis, 1, field.shape[axis] - 1).add_(
            template_difference * gradient_difference)
        power.narrow(axis, 1, field.shape[axis] - 1).add_(template_difference.square())
    pooled_shape = tuple(max(2, length // 9) for length in field.shape[:3])
    moments = F.adaptive_avg_pool3d(_channels(torch.cat((covariance, power), dim=-1)),
                                    pooled_shape)
    covariance, power = moments.chunk(2, dim=1)
    average_covariance = covariance.mean(dim=(2, 3, 4), keepdim=True)
    average_power = power.mean(dim=(2, 3, 4), keepdim=True)
    strength = (covariance + 0.75 * average_covariance) / (power + 0.75 * average_power + 0.004)
    strength = F.interpolate(strength, size=field.shape[:3], mode="trilinear",
                             align_corners=False)[0].movedim(0, -1)
    return F.pad(0.85 * template * strength, (0, 0, 1, 1, 1, 1, 1, 1))
""".rstrip()+s[en:]
p.write_text(s)
PY
# 54
python3 - <<'PY'
from pathlib import Path
p=Path("_registration_geometry.py")
s=p.read_text()
start=s.index("    candidate = field + step\n")
end=s.index("\n\n\ndef _base_grid",start)
s=s[:start]+"""    candidate = field + step
    if _valid_volume(candidate, 0.20, 4.7):
        return candidate
    # A single tight cell can block an otherwise useful update. Try a small
    # contraction with the update before reducing the step further.
    largest = field.square().sum(dim=-1).amax().sqrt()
    contraction = (0.04 / largest.clamp_min(1e-12)).clamp_max(0.035)
    for fraction in (0.5, 0.25, 0.125, 0.0625):
        candidate = field + fraction * step
        if _valid_volume(candidate, 0.20, 4.7):
            return candidate
        candidate = candidate - contraction * field
        if _valid_volume(candidate, 0.20, 4.7):
            return candidate
    if _valid_volume(field, 0.20, 4.7):
        return field.clone()
    return field * (1 - (0.16 / largest.clamp_min(1e-12)).clamp_max(1))
""".rstrip()+s[end:]
p.write_text(s)
PY
# 57
python3 - <<'PY'
from pathlib import Path
p=Path('registration.py')
s=p.read_text().replace('        if index == 0:\n            self._smooth_update', '        if index == 0:\n            if scale == 4 and torch.get_num_threads() > 2:\n                torch.set_num_threads(2)\n            self._smooth_update')
p.write_text(s)
p=Path('_registration_geometry.py')
s=p.read_text()
s=s.replace("        # The sensor multiplies its mean differential by the window divisor's reciprocal.", "        # The observed per-center curvature scales with the reciprocal window volume.")
s=s.replace("    estimate = -field\n", "    field_channels = _channels(field)\n    estimate = -field\n")
s=s.replace("    forward_points = base + field\n", "    forward_points = base + field\n")
s=s.replace("    warped = _sample(_channels(field), points, normalization)", "    warped = _sample(field_channels, points, normalization)")
s=s.replace("""    target = estimate + correction
    for factor in (1.0, 0.75, 0.5, 0.25, 0.125):
        candidate = safe + factor * (target - safe)
        if _valid_volume(candidate, 0.0501, 5.999):
            return candidate
    return safe
""","""    def round_trip_cost(v):
        forward = field + _sample(_channels(v), forward_points, normalization)
        reverse = v + _sample(field_channels, base + v, normalization)
        return (weight * (forward.square() + reverse.square())).sum()

    baseline = round_trip_cost(safe)
    target = estimate + correction
    for factor in (1.0, 0.75, 0.5, 0.25, 0.125):
        candidate = safe + factor * (target - safe)
        if _valid_volume(candidate, 0.0501, 5.999) and bool(round_trip_cost(candidate) < baseline):
            return candidate
    return safe
""")
p.write_text(s)
PY
# 68
python3 - <<'PY'
from pathlib import Path
p=Path('_registration_geometry.py')
s=p.read_text()
s=s.replace('    normalization = field.new_tensor([2 / (n - 1) for n in field.shape[:3][::-1]])\n    identity', '    bound = field.new_tensor([n - 1 for n in field.shape[:3][::-1]])\n    normalization = 2 / bound\n    identity')
s=s.replace('    estimate = -field\n    for _ in range(16):', '    estimate = (base - field).clamp_min(0).minimum(bound) - base\n    for _ in range(16):')
s=s.replace('        estimate = _zero_faces(estimate - increment.clamp(-1.0, 1.0))', '        points = base + estimate - increment.clamp(-1.0, 1.0)\n        estimate = _zero_faces(points.clamp_min(0).minimum(bound) - base)')
s=s.replace('        for factor in (0.95, 0.85, 0.70, 0.50, 0.25, 0.0):\n            safe = estimate * factor\n            if _valid_volume(safe, 0.055, 5.95):\n                break', '        safe = torch.zeros_like(field)\n        for factor in (0.95, 0.85, 0.70, 0.50, 0.25):\n            candidate = estimate * factor\n            if _valid_volume(candidate, 0.055, 5.95):\n                safe = candidate\n                break')
p.write_text(s)
PY
# 69
python3 - <<'PY'
from pathlib import Path
p=Path('_registration_geometry.py')
s=p.read_text()
s=s.replace('    normalization = field.new_tensor([2 / (n - 1) for n in field.shape[:3][::-1]])\n    identity', '    bound = field.new_tensor([n - 1 for n in field.shape[:3][::-1]])\n    normalization = 2 / bound\n    identity')
s=s.replace('    estimate = -field\n    for _ in range(16):', '    estimate = (base - field).clamp_min(0).minimum(bound) - base\n    for _ in range(16):')
s=s.replace('        estimate = _zero_faces(estimate - increment.clamp(-1.0, 1.0))', '        points = base + estimate - increment.clamp(-1.0, 1.0)\n        estimate = _zero_faces(points.clamp_min(0).minimum(bound) - base)')
s=s.replace('        for factor in (0.95, 0.85, 0.70, 0.50, 0.25, 0.0):\n            safe = estimate * factor\n            if _valid_volume(safe, 0.055, 5.95):\n                break', '        safe = torch.zeros_like(field)\n        for factor in (0.95, 0.85, 0.70, 0.50, 0.25):\n            candidate = estimate * factor\n            if _valid_volume(candidate, 0.055, 5.95):\n                safe = candidate\n                break')
p.write_text(s)
cache=Path('__pycache__')
for name in ('_registration_geometry.cpython-312.pyc','registration.cpython-312.pyc'):
    (cache/name).unlink(missing_ok=True)
if cache.is_dir() and not any(cache.iterdir()):
    cache.rmdir()
PY
