cat > cbct4d/panel.py <<'PY'
"""Causal flat-panel calibration in detector pixel coordinates."""

import numpy as np
from scipy.ndimage import convolve1d, distance_transform_edt, gaussian_filter, uniform_filter


_angles = np.arange(8) * (np.pi / 8)
_GAUGE_AXES = np.column_stack((np.cos(_angles), np.sin(_angles)))
_SCATTER_KERNEL = np.exp(-np.arange(-4, 5, dtype=np.float64) ** 2 / 8)
_SCATTER_KERNEL /= _SCATTER_KERNEL.sum()


def _leave_one_out(design):
    return np.stack([
        np.linalg.pinv(np.delete(design, i, axis=0)) for i in range(len(design))
    ])


_MONITOR_AXES = np.ones((7, 1))
_GAUGE_FITS = _leave_one_out(_GAUGE_AXES)
_MONITOR_FITS = _leave_one_out(_MONITOR_AXES)


def _instrument(readings, design, fits, sigma):
    """Marginalize over the identity of the contaminated channel."""
    readings = np.asarray(readings, dtype=np.float64)
    indices = np.arange(len(readings))
    keep = indices[:, None] != indices[None, :]
    candidates = (fits @ readings[np.nonzero(keep)[1]].reshape(len(readings), -1, 1))[..., 0]
    residual = (candidates @ design.T - readings) / sigma
    costs = np.sum(np.where(keep, residual ** 2, 0), axis=1)
    weights = np.exp(-0.5 * (costs - costs.min()))
    return (weights @ candidates) / weights.sum()


def _scatter_blur(image):
    return convolve1d(
        convolve1d(image, _SCATTER_KERNEL, axis=0, mode="mirror"),
        _SCATTER_KERNEL, axis=1, mode="mirror",
    )


def _fill(image, missing, fallback):
    """Interpolate across defects using the most locally consistent direction."""
    if not missing.any():
        return image
    if missing.all():
        return fallback.copy()
    v, u = np.nonzero(missing)
    height, width = image.shape
    value = np.zeros(len(v))
    weight = np.zeros(len(v))
    for dv, du in ((0, 1), (1, 0), (1, 1), (1, -1)):
        sides = []
        for sign in (-1, 1):
            sample = np.zeros(len(v))
            distance = np.zeros(len(v))
            for radius in (1, 2, 3, 4):
                y, x = v + sign * dv * radius, u + sign * du * radius
                cy, cx = y.clip(0, height - 1), x.clip(0, width - 1)
                found = ((distance == 0) & (y == cy) & (x == cx) & ~missing[cy, cx])
                sample[found] = image[cy[found], cx[found]]
                distance[found] = radius
            sides.append((sample, distance))
        (a, left), (b, right) = sides
        span = (left + right).clip(1)
        confidence = ((left > 0) & (right > 0)) / (span * (0.015 + abs(a - b)) ** 2)
        value += confidence * (right * a + left * b) / span
        weight += confidence
    result = image.copy()
    found = weight > 0
    result[v[found], u[found]] = value[found] / weight[found]
    if not found.all():
        y, x = distance_transform_edt(missing, return_distances=False, return_indices=True)
        result[v[~found], u[~found]] = image[y[v[~found], u[~found]], x[v[~found], u[~found]]]
    return result


def _invert_spectrum(transmission, soft):
    transmission = np.clip(transmission, 1e-6, 1.0)
    optical_depth = -np.log(transmission)
    line = optical_depth / (0.79 + 0.52 * soft)
    if soft == 0 or soft == 1:
        return line
    for _ in range(5):
        fraction = soft * np.exp(-0.52 * line)
        mix = 1 - soft + fraction
        error = 0.79 * line - np.log(mix) - optical_depth
        line -= error / (0.79 + 0.52 * fraction / mix)
    return np.maximum(line, 0)


class PanelStream:
    def __init__(self, mix):
        """Start an independent scan with two initially empty lag reservoirs."""
        self._mix = np.array(mix, dtype=np.float64, copy=True).reshape(2, 1, 1)
        self._history = None
        self._noise = None

    def step(self, projections, invalid, gauge, monitor, soft, scatter, retain):
        """Commit the calibrated line integrals and signed (u, v) shift for one view."""
        shift = _instrument(gauge, _GAUGE_AXES, _GAUGE_FITS, 0.22).clip(-16, 16)
        gain = max(_instrument(monitor, _MONITOR_AXES, _MONITOR_FITS, 0.003)[0], 1e-4)
        raw = np.asarray(projections, dtype=np.float64)
        missing = np.asarray(invalid, dtype=bool) | ~np.isfinite(raw)
        if self._history is None:
            self._history = np.zeros((2, *raw.shape))
        retention = np.asarray(retain, dtype=np.float64).reshape(2, 1, 1)
        carried = retention * self._history
        current_weight = 1 - np.sum(self._mix * retention)
        readout = np.exp(-np.where(missing, 0.0, raw).clip(-30, 30))
        signal = (readout - (self._mix * carried).sum(axis=0)) / current_weight / gain

        # Estimate fluctuation amplitude from mixed differences, which cancel
        # linear trends along both detector axes. The scale follows shot noise.
        if min(signal.shape) > 1:
            difference = np.diff(np.diff(signal, axis=0), axis=1)
            local = uniform_filter(np.maximum(signal, 0.025), size=2)[1:, 1:]
            valid = ~(missing[1:, 1:] | missing[:-1, 1:] | missing[1:, :-1] | missing[:-1, :-1])
            samples = np.abs(difference[valid]) / (2 * np.sqrt(local[valid]))
            if samples.size:
                estimate = np.quantile(samples, 0.4) / 0.5244
                if self._noise is None:
                    self._noise = estimate
                else:
                    self._noise = 0.65 * self._noise + 0.35 * estimate
        noise = float(np.clip(self._noise or 0.0, 0.0, 0.04))

        # Invert F/g = T + s G(1-T) by fixed-point iteration in transmission.
        signal = _fill(signal, missing, np.ones_like(signal))
        transmission = signal
        if scatter:
            for _ in range(24):
                update = signal - float(scatter) * _scatter_blur(1 - transmission)
                change = np.max(abs(update - transmission))
                transmission = update
                if change <= 1e-8:
                    break
        mono = _invert_spectrum(transmission, float(soft))

        if noise > 0.001:
            # Estimate the local log-domain noise after the spectral inversion.
            # Shrink fine detail where it is consistent with read/shot noise,
            # reducing the amount of smoothing near resolved edges.
            slope = (1.31 * soft * np.exp(-1.31 * mono)
                     + 0.79 * (1 - soft) * np.exp(-0.79 * mono))
            sigma = noise * np.sqrt(np.maximum(signal, 0.025)) / np.maximum(slope, 0.012)
            smooth = gaussian_filter(mono, 0.95, mode="mirror")
            detail = mono - smooth
            energy = uniform_filter(detail ** 2, size=3, mode="mirror")
            shrink = np.clip(1 - 0.86 * sigma ** 2 / np.maximum(energy, 1e-12), 0, 1)
            mono = np.maximum(smooth + shrink * detail, 0)

        if missing.any():
            mono = _fill(mono, missing, np.zeros_like(mono))
        fitted = soft * np.exp(-1.31 * mono) + (1 - soft) * np.exp(-0.79 * mono)
        if scatter:
            fitted += float(scatter) * _scatter_blur(1 - fitted)
        # Keep a low-noise estimate of the physical pixel signal in the
        # reservoirs. Preserve data fidelity at valid pixels in clean scans.
        memory_input = np.where(missing | (noise > 0.001), fitted, signal) * gain
        self._history = carried + (1 - retention) * np.maximum(memory_input, 0)
        return mono.astype(np.float32), shift.astype(np.float32)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('cbct4d/ffd.py')
s=p.read_text().replace('"""Differentiable 3D Cubic B-Spline Free-Form Deformation (FFD) Module.\n\nStarter skeleton — implement according to CONTRACT.md.\n"""', '"""Differentiable 3D cubic B-spline free-form deformation."""')
s=s.replace('        # Control lattice spans', '''        self.origin_min = tuple(
            center - nv * dv / 2
            for center, nv, dv in zip(self.off_origin, self.n_voxel, self.d_voxel)
        )
        self.knot_spacing = tuple(sp * dv for sp, dv in zip(self.grid_spacing, self.d_voxel))

        # Control lattice spans''')
s=s.replace('        raise NotImplementedError("Implement differentiable 3D cubic B-spline FFD in cbct4d/ffd.py.")', '''        origin = points.new_tensor(self.origin_min)
        spacing = points.new_tensor(self.knot_spacing)
        upper = points.new_tensor(self.grid_dim) - 2 - 1e-5
        coordinate = (points - origin) / spacing + 1
        coordinate_bounded = torch.minimum(coordinate.clamp_min(1), upper)
        cell = coordinate_bounded.floor()
        u = coordinate_bounded - cell
        v = 1 - u
        square = u.square()
        weights = torch.stack(
            (v.pow(3), 4 + square * (3 * u - 6), 1 + 3 * u * (1 + u - square), square * u),
            dim=-1,
        ) / 6
        x, y, z = (cell.to(torch.long) - 1).unbind(dim=1)
        support = torch.arange(4, device=points.device)
        gy, gz = self.grid_dim[1:]
        ix = (x[:, None] + support) * (gy * gz)
        iy = (y[:, None] + support) * gz
        iz = z[:, None] + support
        index = (ix[:, :, None, None] + iy[:, None, :, None] + iz[:, None, None, :])
        controls = ctrl_grid.reshape(-1, self.n_channels)[index.flatten(1)]
        bx, by, bz = weights.unbind(dim=1)
        wx = bx[:, :, None, None]
        wy = by[:, None, :, None]
        wz = bz[:, None, None, :]
        basis = (wx * wy * wz).flatten(1)
        if not self.return_jacobian or self.n_channels != 3:
            return (basis[:, None, :] @ controls).squeeze(1)

        inside = (coordinate >= 1) & (coordinate <= upper)
        derivatives = torch.stack(
            (-0.5 * v.square(), 1.5 * square - 2 * u,
             0.5 + u - 1.5 * square, 0.5 * square),
            dim=-1,
        ) * (inside / spacing).unsqueeze(-1)
        dx, dy, dz = derivatives.unbind(dim=1)
        operators = torch.stack((
            basis,
            (dx[:, :, None, None] * wy * wz).flatten(1),
            (wx * dy[:, None, :, None] * wz).flatten(1),
            (wx * wy * dz[:, None, None, :]).flatten(1),
        ), dim=-1)
        values = controls.transpose(1, 2) @ operators
        identity = torch.eye(3, device=points.device, dtype=points.dtype)
        return values[:, :, 0], values[:, :, 1:] + identity''')
p.write_text(s)
PY
cat > cbct4d/reconstruct.py <<'PY'
"""Unbinned cone-beam reconstruction with a continuous Gaussian deformation model."""

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from cbct4d.dataset.dataset_readers import readNPZScanInfo
from cbct4d.ffd import FFD
from cbct4d.gaussian import GaussianModel, TemporalBSpline, render
from cbct4d.panel import PanelStream
from cbct4d.utils.camera_utils import loadCam


def _calibrate(path, output):
    with np.load(path, allow_pickle=False) as data:
        stream = PanelStream(data["mix"])
        exposures = [data[key] for key in
                     ("projections", "invalid", "gauge", "monitor", "soft", "scatter", "retain")]
        mono = np.empty_like(exposures[0])
        shifts = np.empty((len(mono), 2), dtype=np.float32)
        for i, args in enumerate(zip(*exposures)):
            mono[i], shifts[i] = stream.step(*args)
    np.savez(output / "panel.npz", mono=mono, shift=shifts)
    return mono, shifts


def _cameras(path, mono, shifts):
    scene = readNPZScanInfo(path)
    config = scene.scanner_cfg
    offsets = np.asarray(config["offDetector"]) + scene.scene_scale * shifts.T
    config["offDetector"] = offsets.tolist()
    args = argparse.Namespace(data_device="cuda")
    cameras = [
        loadCam(args, info.uid, info._replace(image=mono[i] * scene.scene_scale))
        for i, info in enumerate(scene.train_cameras)
    ]
    return cameras, config, scene.timestamps


@torch.no_grad()
def _backproject(cameras, config):
    """Cone-weighted ramp backprojection on a bounded initialization grid."""
    size = np.asarray(config["sVoxel"])
    center = np.asarray(config["offOrigin"])
    shape = np.maximum(8, np.minimum(config["nVoxel"], np.rint(64 * size / size.max()))).astype(int)
    spacing = size / shape
    axes = [
        lo + (torch.arange(n, device="cuda") + 0.5) * step
        for n, step, lo in zip(shape, spacing, center - size / 2)
    ]
    points = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    points_h = F.pad(points, (0, 1), value=1)
    views = torch.stack([cam.original_image[0] for cam in cameras])
    _, height, width = views.shape
    offset = torch.tensor(config["offDetector"], device="cuda")
    du, dv = config["dDetector"]
    dso, dsd = config["DSO"], config["DSD"]
    u = (torch.arange(width, device="cuda") + 0.5 - width / 2) * du + offset[0, :, None]
    v = (torch.arange(height, device="cuda") + 0.5 - height / 2) * dv - offset[1, :, None]
    cone = dsd * torch.rsqrt(dsd ** 2 + u[:, None, :].square() + v[:, :, None].square())
    angular = np.abs(np.diff(np.unwrap([cam.angle for cam in cameras])))
    if len(cameras) == 1:
        angular = np.array([np.pi])
    else:
        full_scan = angular.sum() + np.median(angular) >= 2 * np.pi - 0.1
        edge = max(0.0, 2 * np.pi - angular.sum()) if full_scan else np.median(angular)
        angular = (np.r_[edge, angular] + np.r_[angular, edge]) / 2

    # Extend the measured edges smoothly before the ramp to reduce truncation ringing.
    pad = max(8, width // 2)
    taper = torch.cos(torch.linspace(0, np.pi / 2, pad + 1, device="cuda")[1:]).square()
    weighted = cone * views
    extended = torch.cat((weighted[..., :1] * taper.flip(0), weighted,
                          weighted[..., -1:] * taper), dim=-1)
    nfft = 1 << (extended.shape[-1] - 1).bit_length()
    frequency = torch.fft.rfftfreq(nfft, d=du, device="cuda")
    ramp = frequency * torch.cos(0.5 * np.pi * frequency * du).square()
    filtered = torch.fft.irfft(torch.fft.rfft(extended, n=nfft) * ramp, n=nfft)
    filtered = filtered[..., pad:pad + width]
    values = torch.zeros(len(points), device="cuda")
    coverage = torch.zeros_like(values)
    edge_fade = (torch.minimum(torch.arange(width, device="cuda") + 1,
                               width - torch.arange(width, device="cuda")) / 4).clamp_max(1)
    for i, (camera, angle_weight) in enumerate(zip(cameras, angular)):
        screen = points_h @ camera.full_proj_transform
        depth = screen[:, 3].clamp_min(0.01)
        grid = (screen[:, :2] / depth[:, None]).reshape(1, -1, int(shape[2]), 2)
        samples = F.grid_sample(
            torch.stack((filtered[i] * edge_fade, edge_fade.expand(height, -1)))[None],
            grid, align_corners=False,
        ).reshape(2, -1)
        values += (angle_weight * dsd / dso) * (dso / depth).square() * samples[0]
        coverage += angle_weight * samples[1]
    values *= np.pi / coverage.clamp_min(np.pi * 0.48)
    return values.reshape(tuple(shape)).cpu().numpy(), spacing, center


def _initial_gaussians(cameras, config, rng):
    volume, spacing, center = _backproject(cameras, config)
    size = spacing * np.asarray(volume.shape)
    lower = center - size / 2

    def sample(image, points):
        return ndimage.map_coordinates(image, ((points - lower) / spacing - 0.5).T,
                                       order=1, mode="nearest", prefilter=False)

    estimate = ndimage.gaussian_filter(volume, 0.65)
    support = ndimage.gaussian_filter(np.maximum(estimate, 0), 1.4)
    strength = max(np.quantile(support, 0.95), 1e-4)
    step = size.max() / 22
    count = np.maximum(2, np.rint(size / step).astype(int))
    axes = [lo + (np.arange(n) + 0.5) * length / n
            for lo, length, n in zip(lower, size, count)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    scores = sample(support, points)
    order = np.argsort(-scores, kind="stable")
    base = min(5200, max(240, int(np.count_nonzero(scores > strength * 0.075))))
    points = points[order[:base]]

    # Add finer splats preferentially around resolved attenuation transitions.
    detail = np.abs(estimate - ndimage.gaussian_filter(estimate, 1.6))
    importance = (detail + 0.13 * support) * np.minimum(support / (0.28 * strength), 1)
    importance = importance.ravel().astype(np.float64)
    extra = min(2300, max(600, base // 2))
    total = importance.sum()
    if total > 0:
        chosen = rng.choice(len(importance), size=extra, replace=False, p=importance / total)
        indices = np.stack(np.unravel_index(chosen, volume.shape), axis=-1)
        fine = lower + (indices + rng.uniform(0.18, 0.82, indices.shape)) * spacing
        points = np.concatenate((points, fine))
    widths = np.full(len(points), step * 0.63)
    widths[base:] = step * 0.44
    dist, idx = cKDTree(points).query(points, k=min(64, len(points)))
    partition = np.exp(-0.5 * (dist / widths[idx]) ** 2).sum(axis=1)
    density = np.maximum(sample(estimate, points), strength * 0.07) / partition
    model = GaussianModel(scale_bound=(0.014, 0.26))
    model.create_from_pcd(points, density)
    with torch.no_grad():
        model._scaling.copy_(model.scaling_inverse_activation(
            torch.as_tensor(widths[:, None], dtype=torch.float32, device="cuda")
        ).expand(-1, 3))
    return model


def _time_basis(spline, timestamps):
    return spline(timestamps, torch.eye(spline.nc, device=timestamps.device))


@torch.no_grad()
def _initialize_modes(model, cameras, basis, norm):
    """Seed the temporal factors using residual detector motion of the static fit."""
    features = []
    for camera in cameras:
        pred = render(camera, model, stage="coarse")["render"][None] / norm
        target = camera.original_image[None] / norm
        pred = F.avg_pool2d(pred, 3, stride=1, padding=1, count_include_pad=False)
        target = F.avg_pool2d(target, 3, stride=1, padding=1, count_include_pad=False)
        err = (target - pred)[0, 0, 2:-2, 2:-2]
        grad_x = (pred[0, 0, 2:-2, 3:-1] - pred[0, 0, 2:-2, 1:-3]) / 2
        grad_y = (pred[0, 0, 3:-1, 2:-2] - pred[0, 0, 1:-3, 2:-2]) / 2
        weight = (1 + (err / 0.12).square()).rsqrt()
        height, width = err.shape
        u = torch.linspace(-1, 1, width, device=err.device)[None, :]
        v = torch.linspace(-1, 1, height, device=err.device)[:, None]
        derivatives = torch.stack((grad_y, grad_x, grad_y * v, grad_y * u,
                                   grad_y * (1 - v.square()), grad_x * u)).flatten(1).T
        design = derivatives * weight.reshape(-1, 1)
        gram = derivatives.T @ design
        ridge = 0.04 * gram.diagonal().mean().clamp_min(1e-5)
        value = torch.linalg.solve(gram + ridge * torch.eye(6, device=err.device),
                                   design.T @ err.flatten())
        features.append(value)
    signal = torch.stack(features)
    times = model._train_timestamps
    trends = torch.stack((torch.ones_like(times), times, times.square()), dim=1)
    signal = signal - trends @ torch.linalg.lstsq(trends, signal).solution
    bend = torch.eye(basis.shape[1], device=basis.device).diff(n=2, dim=0)
    controls = torch.linalg.solve(basis.T @ basis + 0.55 * (bend.T @ bend),
                                  basis.T @ signal)
    modes, _, _ = torch.linalg.svd(controls, full_matrices=False)
    modes = modes[:, :model._t_grid.shape[1]]
    scales = (basis @ modes).std(dim=0, unbiased=False).clamp_min(0.05)
    model._t_grid.copy_(modes / scales)


def _render_loss(pred, target, norm):
    residual = (pred - target) / norm
    # The coarse term stabilizes registration. The Huber-like fine term limits
    # leverage from noisy rays, filled stripes and discretization at sharp edges.
    robust = (residual.square() + 0.012 ** 2).sqrt().mean() - 0.012
    coarse = F.avg_pool2d(residual[None], 3, stride=2, padding=1, count_include_pad=False)
    return 0.023 * robust + 0.65 * coarse.square().mean()


def _motion_penalty(model, centered_basis):
    spatial = model._v_grid
    temporal = model._t_grid - (centered_basis @ model._t_grid).mean(dim=0)
    weights = temporal.flatten(1)
    lattice = (spatial.flatten(0, -2) @ weights.T).T.reshape(-1, *spatial.shape[:-1])
    bending = sum(lattice.diff(n=2, dim=axis).square().mean() for axis in (1, 2, 3))
    acceleration = lattice.diff(n=2, dim=0).square().mean()
    # Discourage implausible high-frequency control motion while allowing local shear.
    return 0.035 * bending + 0.075 * acceleration + 0.002 * lattice.square().mean()


@torch.no_grad()
def _limit_deformation(model, basis):
    """Bound the continuous determinant using cell-wise derivative intervals."""
    temporal = model._t_grid - (basis @ model._t_grid).mean(dim=0)
    grids = (model._v_grid.flatten(0, -2) @ temporal.T).T.reshape(
        -1, *model.DeformNetwork.grid_dim, 3
    )
    # Derivatives along each axis are convex combinations of neighboring
    # first differences. Pool their component ranges over each spline cell.
    bounds = []
    for axis, spacing in enumerate(model.DeformNetwork.knot_spacing):
        derivative = grids.diff(dim=axis + 1).movedim(-1, 1) / spacing
        support = [4, 4, 4]
        support[axis] = 3
        lower = -F.max_pool3d(-derivative, support, stride=1)
        upper = F.max_pool3d(derivative, support, stride=1)
        # A temporal cell involves four adjacent spatial grids. Bounds are
        # pooled again in time so they hold between all acquired timestamps.
        lower = lower.unfold(0, 4, 1).amin(dim=-1)
        upper = upper.unfold(0, 4, 1).amax(dim=-1)
        bounds.append((lower, upper))
    low = torch.stack([v[0] for v in bounds], dim=-1).movedim(1, -2)
    high = torch.stack([v[1] for v in bounds], dim=-1).movedim(1, -2)
    eye = torch.eye(3, device=grids.device)

    def multiply(a, b, c, d):
        products = torch.stack((a * c, a * d, b * c, b * d))
        return products.amin(dim=0), products.amax(dim=0)

    def safe(scale):
        a, b = low * scale + eye, high * scale + eye
        minimum, maximum = 0, 0
        for i, j, k, sign in ((0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1),
                              (2, 1, 0, -1), (1, 0, 2, -1), (0, 2, 1, -1)):
            left, right = multiply(a[..., 0, i], b[..., 0, i],
                                   a[..., 1, j], b[..., 1, j])
            left, right = multiply(left, right, a[..., 2, k], b[..., 2, k])
            minimum = minimum + (left if sign == 1 else -right)
            maximum = maximum + (right if sign == 1 else -left)
        return bool((minimum.amin() >= 0.305) & (maximum.amax() <= 2.49))

    if not safe(1.0):
        low_scale, high_scale = 0.0, 1.0
        for _ in range(12):
            middle = (low_scale + high_scale) / 2
            if safe(middle):
                low_scale = middle
            else:
                high_scale = middle
        model._v_grid.mul_(low_scale)


def _fit(cameras, config, timestamps, rng):
    model = _initial_gaussians(cameras, config, rng)
    nt = len(cameras)
    spatial_spacing = np.asarray(config["nVoxel"]) / 4
    time_spacing = max(float(nt - 1), 1) / max(4, round((nt - 1) / 2.4))
    model.setup_v_grid(config, spatial_spacing, num_rank=3, unified=True, bspline=True)
    model.setup_t_grid(nt, time_spacing, num_rank=3, train_timestamps=timestamps)
    basis = _time_basis(model.timeNet, model._train_timestamps)
    peaks = torch.stack([camera.original_image.max() for camera in cameras])
    norm = peaks.median().clamp_min(1e-4)
    half_size = torch.tensor(config["sVoxel"], device="cuda") / 2
    center = torch.tensor(config["offOrigin"], device="cuda")
    groups = [
        {"params": [model._xyz], "lr": 0.0018},
        {"params": [model._density], "lr": 0.0019},
        {"params": [model._scaling], "lr": 0.018},
        {"params": [model._rotation], "lr": 0.013},
        {"params": [model._v_grid], "lr": 0.0024},
        {"params": [model._t_grid], "lr": 0.028},
    ]
    optimizer = torch.optim.Adam(groups, foreach=True)
    initial_rates = [group["lr"] for group in groups]
    warmup = 20
    epochs = 96
    batch_size = 3
    for epoch in range(epochs):
        dynamic = epoch >= warmup
        if epoch == warmup:
            _initialize_modes(model, cameras, basis, norm)
        for lr, group in zip(initial_rates, optimizer.param_groups):
            group["lr"] = lr * (0.16 + 0.84 * (1 - epoch / epochs) ** 0.8)
        if warmup <= epoch < warmup + 7:
            for group in optimizer.param_groups[:4]:
                group["lr"] *= 0.25
        if epoch >= epochs - 10:
            for group in optimizer.param_groups[4:]:
                group["lr"] *= 0.2

        view_order = rng.permutation(nt)
        for batch in range(0, nt, batch_size):
            optimizer.zero_grad(set_to_none=True)
            indices = view_order[batch:batch + batch_size]
            for index in indices:
                camera = cameras[index]
                prediction = render(camera, model, stage="fine" if dynamic else "coarse")["render"]
                (_render_loss(prediction, camera.original_image, norm) / len(indices)).backward()
            if dynamic:
                _motion_penalty(model, basis).backward()
            optimizer.step()
            with torch.no_grad():
                model._xyz.clamp_(center - half_size, center + half_size)
                model._density.clamp_(min=-0.64, max=0.1)
        if dynamic and (epoch % 8 == 7 or epoch == epochs - 1):
            _limit_deformation(model, basis)
    return model


def reconstruct_scan(input_npz: str, output_dir: str, seed: int = 0) -> None:
    """Calibrate the chronological scan and fit a canonical Gaussian scene and FFD."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    mono, shifts = _calibrate(input_npz, output)
    cameras, config, timestamps = _cameras(input_npz, mono, shifts)
    del mono, shifts
    model = _fit(cameras, config, timestamps, np.random.default_rng(seed))
    with torch.no_grad():
        np.savez(output / "model.npz", xyz=model.get_xyz.cpu().numpy(),
                 density=model.get_density.cpu().numpy(), scaling=model.get_scaling.cpu().numpy(),
                 rotation=model.get_rotation.cpu().numpy())
        ffd = model.DeformNetwork
        np.savez(output / "deform.npz", spatial=model._v_grid.cpu().numpy(),
                 temporal=model._t_grid.cpu().numpy(), train_timestamps=timestamps,
                 time_spacing=model.timeNet.dt * max(model.nt - 1, 1),
                 n_voxel=ffd.n_voxel, d_voxel=ffd.d_voxel,
                 grid_spacing=ffd.grid_spacing, off_origin=ffd.off_origin)


@torch.no_grad()
def evaluate_deformation(model_dir: str, points_world: np.ndarray, timestamps: np.ndarray):
    """Evaluate the fitted continuous displacement and Jacobian on CUDA."""
    with np.load(Path(model_dir) / "deform.npz", allow_pickle=False) as state:
        ffd = FFD(state["n_voxel"], state["d_voxel"], state["grid_spacing"],
                  off_origin=state["off_origin"]).cuda()
        spatial = torch.as_tensor(state["spatial"], device="cuda")
        temporal = torch.as_tensor(state["temporal"], device="cuda")
        train = torch.as_tensor(state["train_timestamps"], device="cuda")
        spline = TemporalBSpline(len(train), float(state["time_spacing"])).cuda()

    points = torch.as_tensor(points_world, dtype=torch.float32, device="cuda")
    times = torch.as_tensor(timestamps, dtype=torch.float32, device="cuda")
    weights = spline(times, temporal) - spline(train, temporal).mean(dim=0, keepdim=True)
    disp = np.empty((len(times), len(points), 3), dtype=np.float32)
    jac = np.empty((len(times), len(points), 3, 3), dtype=np.float32)
    for i, weight in enumerate(weights):
        control = (spatial @ weight).contiguous()
        for start in range(0, len(points), 16384):
            chunk = slice(start, start + 16384)
            displacement, jacobian = ffd(points[chunk], control)
            disp[i, chunk] = displacement.cpu().numpy()
            jac[i, chunk] = jacobian.cpu().numpy()
    return disp, jac


def main():
    parser = argparse.ArgumentParser(description="Dynamic 4D Cone-Beam CT Reconstruction")
    parser.add_argument("--input", required=True, help="Path to input CBCT scan .npz")
    parser.add_argument("--output", required=True, help="Path to output model directory")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic RNG seed")
    args = parser.parse_args()
    reconstruct_scan(args.input, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
PY
cp cbct4d/panel.py ./panel_original.py
python3 - <<'PY'
from pathlib import Path
p=Path('./panel_original.py')
s=p.read_text()
start=s.index('            slope =')
stop=s.index('\n        if missing.any():',start)
a='''            sigma_t = noise * np.sqrt(np.maximum(signal, 0.025))
            base_t = gaussian_filter(transmission, 1.25, mode="mirror")
            mono = _invert_spectrum(np.maximum(transmission, 0.23 * base_t), float(soft))
            slope = (1.31 * soft * np.exp(-1.31 * mono)
                     + 0.79 * (1 - soft) * np.exp(-0.79 * mono))
            slope_base = gaussian_filter(slope, 0.95, mode="mirror")
            sigma = sigma_t / np.maximum(slope_base, 0.012)
            mono = np.maximum(mono - 0.48 * sigma ** 2, 0)
            fine = gaussian_filter(mono, 0.72, mode="mirror")
            middle = gaussian_filter(mono, 1.40, mode="mirror")
            coarse = gaussian_filter(mono, 2.35, mode="mirror")
            fine_detail = mono - fine
            middle_detail = fine - middle
            coarse_detail = middle - coarse
            fine_energy = uniform_filter(fine_detail ** 2, size=3, mode="mirror")
            mid_energy = uniform_filter(middle_detail ** 2, size=5, mode="mirror")
            coarse_energy = uniform_filter(coarse_detail ** 2, size=5, mode="mirror")
            variance = sigma ** 2
            shrink = lambda energy, noise: np.clip(1 - noise / np.maximum(energy, 1e-12), 0, 1)
            mono = (coarse + shrink(coarse_energy, 0.018 * variance) * coarse_detail
                     + shrink(mid_energy, 0.072 * variance) * middle_detail
                     + shrink(fine_energy, 0.67 * variance) * fine_detail)
'''
Path('./panel_variant.py').write_text(s[:start]+a+s[stop:])
PY
python3 - <<'PY'
from pathlib import Path
p=Path('cbct4d/ffd.py')
s=p.read_text().replace('''        )

    def forward''','''        )
        self.register_buffer("_origin", torch.tensor(self.origin_min, dtype=torch.float64),
                             persistent=False)
        self.register_buffer("_spacing", torch.tensor(self.knot_spacing, dtype=torch.float64),
                             persistent=False)
        self.register_buffer("_upper", torch.tensor(self.grid_dim, dtype=torch.float64) - 2 - 1e-5,
                             persistent=False)

    def forward''',1)
s=s.replace('''        origin = points.new_tensor(self.origin_min)
        spacing = points.new_tensor(self.knot_spacing)
        upper = points.new_tensor(self.grid_dim) - 2 - 1e-5''','''        origin = self._origin.to(points)
        spacing = self._spacing.to(points)
        upper = self._upper.to(points)''')
s=s.replace('torch.minimum(coordinate.clamp_min(1), upper)','torch.where(coordinate <= upper, coordinate.clamp_min(1), upper)')
p.write_text(s)
p=Path('cbct4d/panel.py')
s=Path('./panel_variant.py').read_text()
s=s.replace('from scipy.ndimage import', 'from scipy.fft import dctn, idctn\nfrom scipy.ndimage import')
pos=s.index('\ndef _fill')
s=s[:pos]+'''
def _invert_scatter(signal, scatter):
    # Whole-sample reflection diagonalizes the symmetric detector kernel
    # in the type-I cosine basis, including the first and last samples.
    eigenvalues = 1.0
    axes = []
    for axis, size in enumerate(signal.shape):
        if size > 1:
            angles = np.pi * np.arange(size) / (size - 1)
            eigenvalue = np.cos(angles[:, None] * np.arange(-4, 5)) @ _SCATTER_KERNEL
            eigenvalues = eigenvalues * (eigenvalue[:, None] if axis == 0 else eigenvalue)
            axes.append(axis)
    denominator = np.maximum(1 - scatter * eigenvalues, 1e-6)
    if not axes:
        return 1 + (signal - 1) / denominator
    coefficients = dctn(signal - 1, type=1, axes=axes)
    return 1 + idctn(coefficients / denominator, type=1, axes=axes)

''' +s[pos:]
start=s.index('        # Invert F/g')
stop=s.index('        mono = _invert_spectrum',start)
s=s[:start]+'''        signal = _fill(signal, missing, np.ones_like(signal))
        transmission = _invert_scatter(signal, float(scatter)) if scatter else signal
'''+s[stop:]
s=s.replace('''            shrink = lambda energy, noise: np.clip(1 - noise / np.maximum(energy, 1e-12), 0, 1)
            mono = (coarse + shrink(coarse_energy, 0.018 * variance) * coarse_detail
                     + shrink(mid_energy, 0.072 * variance) * middle_detail
                     + shrink(fine_energy, 0.67 * variance) * fine_detail)''','''            coarse_gain = np.clip(1 - 0.018 * variance / np.maximum(coarse_energy, 1e-12), 0, 1)
            mid_gain = np.clip(1 - 0.072 * variance / np.maximum(mid_energy, 1e-12), 0, 1)
            fine_gain = np.clip(1 - 0.67 * variance / np.maximum(fine_energy, 1e-12), 0, 1)
            mono = coarse + coarse_gain * coarse_detail + mid_gain * middle_detail
            mono = np.maximum(mono + fine_gain * fine_detail, 0)''')
p.write_text(s)
p=Path('cbct4d/reconstruct.py')
s=p.read_text()
start=s.index('    # Derivatives along each axis')
stop=s.index('    eye = torch.eye',start)
s=s[:start]+'''    # Re-express each piece in the Bernstein basis. The extrema of its
    # coefficients bound the derivative throughout the spatial and temporal cell.
    cubic = grids.new_tensor(((1, 4, 1, 0), (0, 4, 2, 0),
                              (0, 2, 4, 0), (0, 1, 4, 1))) / 6
    quadratic = grids.new_tensor(((0.5, 0.5, 0), (0, 1, 0), (0, 0.5, 0.5)))
    bounds = []
    for axis, spacing in enumerate(model.DeformNetwork.knot_spacing):
        # Differentiate the spline along this spatial axis by taking
        # adjacent control differences, leaving a quadratic basis on that axis.
        coefficients = grids.diff(dim=axis + 1) / spacing
        for dim in range(4):
            matrix = quadratic if dim == axis + 1 else cubic
            coefficients = coefficients.unfold(dim, matrix.shape[1], 1) @ matrix.T
        lower = coefficients.amin(dim=(5, 6, 7, 8))
        upper = coefficients.amax(dim=(5, 6, 7, 8))
        # Beyond the spatial clamp the affected derivative column is zero.
        for edge in (0, -1):
            section_low = lower.select(axis + 1, edge)
            section_high = upper.select(axis + 1, edge)
            section_low.clamp_(max=0)
            section_high.clamp_(min=0)
        bounds.append((lower, upper))
    low = torch.stack([v[0] for v in bounds], dim=-1)
    high = torch.stack([v[1] for v in bounds], dim=-1)
''' +s[stop:]
s=s.replace('''    time_spacing = max(float(nt - 1), 1) / max(4, round((nt - 1) / 2.4))''','''    time_cells = max(4, round((nt - 1) / 2.4))
    time_spacing = max(float(nt - 1), 1) / (time_cells + 1e-6)''')
s=s.replace('''                 time_spacing=model.timeNet.dt * max(model.nt - 1, 1),
''','')
s=s.replace('''        spline = TemporalBSpline(len(train), float(state["time_spacing"])).cuda()''',
'''        spline = TemporalBSpline(temporal.shape[0] - 2, 1.0).cuda()''')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('cbct4d/reconstruct.py')
s=p.read_text()
s=s.replace('''    extra = min(2300, max(600, base // 2))
    total = importance.sum()
    if total > 0:
        chosen = rng.choice(len(importance), size=extra, replace=False, p=importance / total)''','''    extra = min(2300, max(600, base // 2), np.count_nonzero(importance))
    if extra:
        chosen = rng.choice(len(importance), size=extra, replace=False,
                            p=importance / importance.sum())''')
s=s.replace('''    features = []
    for camera in cameras:''','''    if min(cameras[0].image_height, cameras[0].image_width) < 5 or len(cameras) < 4:
        phase = torch.linspace(0, 2 * np.pi, len(model._t_grid), device=basis.device)
        model._t_grid.copy_(torch.stack((phase.sin(), phase.cos(), (2 * phase).sin()), dim=-1))
        return
    features = []
    for camera in cameras:''')
s=s.replace('def _motion_penalty(model, centered_basis):','def _motion_penalty(model, basis):').replace('(centered_basis @ model._t_grid)','(basis @ model._t_grid)')
p.write_text(s)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('cbct4d/ffd.py')
s=p.read_text().replace('''        origin = self._origin.to(points)''','''        dtype = torch.promote_types(torch.promote_types(points.dtype, ctrl_grid.dtype), torch.float32)
        points = points.to(dtype=dtype)
        ctrl_grid = ctrl_grid.to(dtype=dtype)
        origin = self._origin.to(points)''')
p.write_text(s)
PY
sed -i 's/TemporalBSpline(temporal.shape\[0\] - 2, 1.0)/TemporalBSpline(temporal.shape[0] - 3, 1.0)/' cbct4d/reconstruct.py
